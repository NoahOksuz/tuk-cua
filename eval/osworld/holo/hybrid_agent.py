"""HoloShellAgent: HoloAgent plus the opt-in `shell` tool (cua22 hybrid probe, protocol P with the
action space as the only change). Used only by mm_agents/holo/run_multienv_holo_shell.py with
--enable_shell true; HoloAgent itself (agent.py) is not modified, so GUI-only runs are unaffected.

Differences from HoloAgent, all inside this subclass:
  * tools: `shell{command, timeout_ms?}` inserted before `answer` (H's native name and arguments);
  * system prompt: the holo_gui prompt with the hybrid sections from shell.py;
  * dispatch: a `shell` call runs synchronously on the VM while the step is dispatched, and its text
    result becomes the tool message. Calls keep H's in-order semantics: GUI actions queued earlier in
    the same step are executed first (through env.step, exactly as the runner would), so
    [click, shell, click] runs click -> shell -> click. A failed call (harness error) skips the rest.
    A non-zero exit code or a timeout is an ordinary result, not a failure;
  * at the last step under the evocua_fail / alert_then_fail policies a shell call is not executed
    (those policies discard the step's actions); protocol P uses final_step_policy=none;
  * agent_steps.jsonl: each shell call's `executed` item carries `tool_result` (the exact text the
    model saw) and a `shell` dict (command, timeout, exit code, state, byte counts, truncation,
    duration, log dir on the VM). Each step record gains
        "shell":          [the same dicts, in call order]            (empty list when no shell call)
        "actions":        everything the step executed, in order: pyautogui code, "shell: <command>"
                          entries, and DONE/FAIL
        "runner_actions": the subset returned to the runner for env.step (GUI-only records have only
                          `actions`, which equals this).
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from . import prompts as P
from .agent import HoloAgent
from .shell import (DEFAULT_CWD, DEFAULT_MAX_CHARS, DEFAULT_TIMEOUT_S, SHELL_TOOL, ShellExecutor,
                    ShellTransportError, add_shell_tool, format_result, hybrid_system_prompt, parse_shell_args)
from .tools import ToolError

logger = logging.getLogger("desktopenv.holo")

SHELL_ACTION_PREFIX = "shell: "


class _HoldLog:
    """Stands in for StepLog while the base class runs, so its writes can be amended before they land."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []
        self.json: List[Tuple[str, Any]] = []

    def write(self, record: Dict[str, Any]) -> None:
        self.records.append(record)

    def write_json(self, name: str, obj: Any) -> None:
        self.json.append((name, obj))


class HoloShellAgent(HoloAgent):
    def __init__(self, *args: Any, enable_shell: bool = True, shell_timeout_s: float = DEFAULT_TIMEOUT_S,
                 shell_max_chars: int = DEFAULT_MAX_CHARS, shell_allow_sudo: bool = False,
                 shell_cwd: str = DEFAULT_CWD, shell_flush_pause: float = 5.0,
                 shell_executor: Optional[ShellExecutor] = None, **kwargs: Any):
        self.enable_shell = enable_shell
        self.shell_timeout_s = float(shell_timeout_s)
        self.shell_max_chars = int(shell_max_chars)
        self.shell_allow_sudo = bool(shell_allow_sudo)
        self.shell_cwd = shell_cwd
        self.shell_flush_pause = float(shell_flush_pause)
        self._shell_executor = shell_executor
        self._env: Any = None
        super().__init__(*args, **kwargs)
        if self.enable_shell:
            if self.system_prompt_variant != "holo_gui":
                raise ValueError("the shell tool needs system_prompt_variant='holo_gui'")
            self.tools = add_shell_tool(self.tools, self.shell_timeout_s)
            self.tool_names = [t["function"]["name"] for t in self.tools]

    # ----------------------------------------------------------- env
    def attach_env(self, env: Any) -> None:
        """Called by the hybrid runner before each task (the runner owns the DesktopEnv)."""
        self._env = env
        if env is not None and self._shell_executor is None and self.enable_shell:
            self._executor_for_env = ShellExecutor.for_env(env, cwd=self.shell_cwd, max_chars=self.shell_max_chars)

    def _executor(self) -> ShellExecutor:
        if self._shell_executor is not None:
            return self._shell_executor
        ex = getattr(self, "_executor_for_env", None)
        if ex is None:
            raise RuntimeError("HoloShellAgent: no environment attached (attach_env was not called)")
        return ex

    # ----------------------------------------------------------- config / prompt
    def config(self) -> Dict[str, Any]:
        cfg = super().config()
        cfg.update(enable_shell=self.enable_shell, shell_timeout_s=self.shell_timeout_s,
                   shell_max_chars=self.shell_max_chars, shell_allow_sudo=self.shell_allow_sudo,
                   shell_cwd=self.shell_cwd, shell_flush_pause=self.shell_flush_pause)
        return cfg

    def _start(self, instruction: str, width: int, height: int) -> None:
        real, hold = self.log, _HoldLog()
        self.log = hold
        try:
            super()._start(instruction, width, height)
        finally:
            self.log = real
        if self.enable_shell:
            self.system_prompt = hybrid_system_prompt(self.system_prompt, self.shell_timeout_s,
                                                      self.shell_max_chars, self.shell_allow_sudo)
            self.messages[0]["content"] = self.system_prompt
        for name, obj in hold.json:
            if name == "agent_request_static.json" and isinstance(obj, dict):
                obj["system_prompt"] = self.system_prompt
                obj["hybrid"] = {"shell": self.enable_shell, "tool": SHELL_TOOL if self.enable_shell else None}
            real.write_json(name, obj)

    # ----------------------------------------------------------- step
    def reset(self, *args: Any, **kwargs: Any) -> None:
        super().reset(*args, **kwargs)
        self._step_ran: List[str] = []
        self._step_shell: List[Dict[str, Any]] = []
        self._cur_is_last = False

    def predict(self, instruction: str, obs: Dict[str, Any], is_last_step: bool = False):
        self._step_ran, self._step_shell, self._cur_is_last = [], [], is_last_step
        real, hold = self.log, _HoldLog()
        self.log = hold
        try:
            record, actions = super().predict(instruction, obs, is_last_step=is_last_step)
        finally:
            self.log = real
            for name, obj in hold.json:  # static request file even if the model call failed
                real.write_json(name, obj)
        record["runner_actions"] = list(actions)
        record["actions"] = list(self._step_ran) + list(actions)
        record["shell"] = list(self._step_shell)
        for rec in hold.records:
            real.write(rec)
        return record, actions

    # ----------------------------------------------------------- dispatch
    def _dispatch(self, calls: List[Dict[str, Any]], png: bytes, width: int, height: int):
        if not self.enable_shell or not any(c["function"]["name"] == SHELL_TOOL for c in calls):
            return super()._dispatch(calls, png, width, height)
        executed: List[Dict[str, Any]] = []
        pending: List[str] = []           # GUI actions queued for the runner, not yet executed
        pending_items: List[Dict[str, Any]] = []
        terminal: Optional[str] = None
        failed = False
        i = 0
        while i < len(calls):
            if calls[i]["function"]["name"] != SHELL_TOOL:
                j = i
                while j < len(calls) and calls[j]["function"]["name"] != SHELL_TOOL:
                    j += 1
                seg = calls[i:j]
                if terminal is None and not failed:
                    seg_exec, seg_actions, seg_term = super()._dispatch(seg, png, width, height)
                    executed += seg_exec
                    pending += seg_actions
                    pending_items += [it for it in seg_exec if "pyautogui" in it]
                    terminal = seg_term
                    failed = any(it.get("status") in ("error", "skipped") for it in seg_exec)
                else:
                    for c in seg:
                        executed.append(self._skip(c, terminal))
                i = j
                continue
            call = calls[i]
            i += 1
            if terminal is not None or failed:
                executed.append(self._skip(call, terminal))
                continue
            item: Dict[str, Any] = {"tool_call_id": call["id"], "name": SHELL_TOOL,
                                    "raw_arguments": call["function"]["arguments"]}
            executed.append(item)
            try:
                raw = call["function"]["arguments"]
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
                if not isinstance(args, dict):
                    raise ToolError("Arguments must be a JSON object.")
                item["args"] = args
                spec = parse_shell_args(args, self.shell_timeout_s, self.shell_allow_sudo)
                if self._cur_is_last and self.final_step_policy in ("evocua_fail", "alert_then_fail"):
                    raise ToolError("Not executed: the step limit was reached.")
                # in-order semantics: GUI actions queued earlier in this step run first
                if pending:
                    self._flush(pending, pending_items)
                    pending, pending_items = [], []
                res = self._executor().run(spec["command"], spec["timeout_s"])
                text = format_result(res)
                shell_rec = {"tool_call_id": call["id"], **res.record(), "ignored_args": spec["ignored"]}
                self._tool_msg(call["id"], text)
                item.update(status="ok", tool_result=text, shell=shell_rec)
                self._step_ran.append(SHELL_ACTION_PREFIX + spec["command"])
                self._step_shell.append(shell_rec)
                continue
            except json.JSONDecodeError as e:
                err = P.tool_error_text(SHELL_TOOL, f"Arguments are not valid JSON: {e}")
            except ToolError as e:
                err = P.tool_error_text(SHELL_TOOL, str(e))
            except ShellTransportError as e:
                logger.error("shell transport error: %s", e)
                err = P.tool_error_text(SHELL_TOOL, f"The command could not be run or its result was lost: {e}",
                                        "harness")
            self._tool_msg(call["id"], err)
            item.update(status="error", tool_result=err)
            self._step_shell.append({"tool_call_id": call["id"], "command": (item.get("args") or {}).get("command"),
                                     "state": "error", "error": err})
            failed = True
        return executed, pending, terminal

    def _skip(self, call: Dict[str, Any], terminal: Optional[str]) -> Dict[str, Any]:
        """Same skip semantics as HoloAgent._dispatch."""
        name, cid = call["function"]["name"], call["id"]
        item: Dict[str, Any] = {"tool_call_id": cid, "name": name, "raw_arguments": call["function"]["arguments"]}
        if terminal is not None:
            item["status"] = "not_run_after_answer"
            return item
        err = P.tool_error_text(name, "Skipped because an earlier call in this step failed.", "harness")
        self._tool_msg(cid, err)
        item.update(status="skipped", tool_result=err)
        return item

    def _flush(self, codes: List[str], items: List[Dict[str, Any]]) -> None:
        """Execute queued GUI actions before a shell call, the way the runner does (env.step + pause)."""
        if self._env is None:
            raise RuntimeError("HoloShellAgent: no environment attached to flush GUI actions")
        for it in items:
            it["flushed_before_shell"] = True
        for code in codes:
            self._env.step(code, self.shell_flush_pause)
            self._step_ran.append(code)
