"""HandoffAgent: one Holo function-calling loop driven by two models (P3 mixed-policy rollouts, 2026-12-07).

The STUDENT model acts for the first k model steps, then the TEACHER model continues in the same loop, on the same VM
and with the same message history (system prompt, instruction, observations with the last 3 screenshots, every
assistant tool call and tool result so far) until it answers or the step cap is reached. Nothing about the loop
changes at the switch: only the endpoint, the served model name and (optionally) the sampling settings of the next
request. So the teacher sees exactly what the student would have seen at that step.

Every agent_steps.jsonl record gets `actor` ("student"|"teacher"), `actor_model`, `actor_base_url`, `handoff_k`.
agent_request_static.json carries the TEACHER's model/sampling (the trainable actor; SFT converters read
chat_template_kwargs and the teacher name from it) plus a `handoff` block with both actors.

Student answer before step k (`student_answer`):
  * "handoff" (default): the student's terminal `answer` is NOT executed; the step is rolled back (messages, step
    counter; the record goes to handoff_discarded.jsonl, never to agent_steps.jsonl, so the trajectory stays exactly
    replayable) and the teacher takes the same step on the same screenshot. The episode always gets teacher steps.
  * "accept": the student's answer ends the episode (no teacher step).

Round-2 options (P3 round 2, 2026-12-09; all OFF by default, so the defaults behave exactly as the round-1 file):
  * live_loop=True: while the student acts, every buffered student step d is checked with kpick.first_loop_step (the
    single P3 loop rule) over the student's logged records + this step. If the loop starts at d, step d is rolled back
    like a student answer (record -> handoff_discarded.jsonl with discarded="student_loop_live") and the teacher
    takes step d on the same screenshot. Trigger "live_loop".
  * rollback_nudge / teacher_nudge = {"text", "path", "sha256"}: a TRANSIENT user message appended at the end of the
    teacher's request only (after the observation, like the budget alert). It is never appended to self.messages, so
    it never enters the shared history, the logged request (attempts[].request_messages is logged before the call),
    agent_steps.jsonl, traj.jsonl or any SFT context rebuilt from them. The rollback nudge is active on every teacher
    request after a handoff triggered by a rolled-back student ANSWER; the teacher nudge on every teacher request.
    Both: rollback first. Step records carry only a marker `teacher_nudge: {"kinds", "sha256"}` (no text).
  * prompt_max_steps=N: the system prompt says "Max budget: N steps." while the loop cap (max_steps) may be larger
    (round-2 takeovers: prompt 50, cap 80).
Summary / handoff.json add: trigger (k0 | k | answer | live_loop | None = no handoff), live_loop {step, kind},
prompt_max_steps, nudges {kind: {path, sha256}}, n_nudged_teacher_steps.

Subclass of mm_agents.holo.agent.HoloAgent (unchanged file). Needs the OSWorld dir on sys.path (and, with
live_loop, kpick.py of the same lib/handoff dir).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

from mm_agents.holo.agent import HoloAgent
from mm_agents.holo.trace import StepLog

SAMPLING_KEYS = ("temperature", "top_p", "top_k", "max_tokens", "enable_thinking", "reasoning_effort")
ACTORS = ("student", "teacher")
NUDGE_KINDS = ("rollback", "teacher")      # order of the messages when both are active


class _BufferLog:
    """Stands in for StepLog during one step so the record can be annotated (or discarded) before it is written."""

    def __init__(self, real: StepLog):
        self.real = real
        self.records: List[Dict[str, Any]] = []

    def write(self, record: Dict[str, Any]) -> None:
        self.records.append(record)

    def write_json(self, name: str, obj: Any) -> None:
        self.real.write_json(name, obj)


def _check_nudge(kind: str, nd: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if nd is None:
        return None
    if not isinstance(nd, dict) or not str(nd.get("text") or "").strip():
        raise ValueError(f"{kind} nudge: needs a non-empty 'text'")
    return {"text": str(nd["text"]), "path": nd.get("path"), "sha256": nd.get("sha256")}


class HandoffAgent(HoloAgent):
    def __init__(self, k: int, student: Dict[str, Any], teacher: Dict[str, Any], student_answer: str = "handoff",
                 student_client: Any = None, teacher_client: Any = None, live_loop: bool = False,
                 rollback_nudge: Optional[Dict[str, Any]] = None, teacher_nudge: Optional[Dict[str, Any]] = None,
                 prompt_max_steps: Optional[int] = None, **common: Any):
        """k: student steps before the switch (0 = teacher from the first step). student/teacher: {"model",
        "base_url", optional "api_key" and sampling overrides}. common: HoloAgent kwargs shared by both actors
        (system prompt variant, max_images, max_steps, password, infeasible_rule, final_step_policy, ...).
        live_loop / rollback_nudge / teacher_nudge / prompt_max_steps: round-2 options (module doc), default off."""
        if student_answer not in ("handoff", "accept"):
            raise ValueError("student_answer must be handoff|accept")
        if k is None or int(k) < 0:
            raise ValueError("k must be an integer >= 0")
        if prompt_max_steps is not None and int(prompt_max_steps) < 1:
            raise ValueError("prompt_max_steps must be >= 1")
        self.k = int(k)
        self.student_answer = student_answer
        self.live_loop = bool(live_loop)
        self.nudges = {"rollback": _check_nudge("rollback", rollback_nudge),
                       "teacher": _check_nudge("teacher", teacher_nudge)}
        self.prompt_max_steps = None if prompt_max_steps is None else int(prompt_max_steps)
        self.actor_cfg = {"student": dict(student or {}), "teacher": dict(teacher or {})}
        for a in ACTORS:
            if not self.actor_cfg[a].get("model"):
                raise ValueError(f"{a}: model required")
        common.pop("model", None)
        common.pop("base_url", None)
        common.pop("client", None)
        super().__init__(model=self.actor_cfg["teacher"]["model"], base_url=self.actor_cfg["teacher"].get("base_url"),
                         **common)
        self._defaults = {k_: getattr(self, k_) for k_ in SAMPLING_KEYS}
        self._clients: Dict[str, Any] = {"student": student_client, "teacher": teacher_client}
        self._apply("student" if self.k > 0 else "teacher")

    # ----------------------------------------------------------- actor switching
    def _apply(self, actor: str) -> None:
        if getattr(self, "actor", None) is not None and self.actor != actor:
            self._clients[self.actor] = self._client          # keep the lazily created client of the old actor
        cfg = self.actor_cfg[actor]
        self.actor = actor
        self.model = cfg["model"]
        self.base_url = cfg.get("base_url") or self.base_url
        if cfg.get("api_key"):
            self.api_key = cfg["api_key"]
        for key in SAMPLING_KEYS:
            setattr(self, key, cfg[key] if key in cfg else self._defaults[key])
        self._client = self._clients.get(actor)

    def reset(self, _logger=None, result_dir: Optional[str] = None, image_store=None, **kw: Any) -> None:
        super().reset(_logger, result_dir=result_dir, image_store=image_store, **kw)
        self.discard_log = StepLog(result_dir, "handoff_discarded.jsonl")
        self.actors: List[str] = []            # actor of each LOGGED step (index = step - 1)
        self.handoff_step: Optional[int] = 1 if self.k == 0 else None   # first teacher step
        self.discarded: List[Dict[str, Any]] = []
        self.trigger: Optional[str] = "k0" if self.k == 0 else None
        self.live_loop_hit: Optional[Dict[str, Any]] = None
        self._rollback_nudge_on = False
        self._student_records: List[Dict[str, Any]] = []   # logged student records (live-loop check)
        self.n_nudged_teacher_steps = 0
        if hasattr(self, "_defaults"):          # (HoloAgent.__init__ calls reset() before our fields exist)
            if getattr(self, "actor", None) is not None:
                self._clients[self.actor] = self._client
            self.actor = None
            self._apply("student" if self.k > 0 else "teacher")

    def _start(self, instruction: str, width: int, height: int) -> None:
        # static request info describes the TEACHER (the trainable actor); both actors are listed under `handoff`
        cur = self.actor
        cap = self.max_steps
        self._apply("teacher")
        try:
            if self.prompt_max_steps is not None:   # system prompt budget line only; the loop cap stays max_steps
                self.max_steps = self.prompt_max_steps
            super()._start(instruction, width, height)
        finally:
            self.max_steps = cap
            self._apply(cur)
        # super()._start wrote the plain static file; rewrite it with the handoff block
        static = {"agent": "holo", "model": self.actor_cfg["teacher"]["model"],
                  "base_url": self.actor_cfg["teacher"].get("base_url"), "tools": self.tools, "tool_choice": "required",
                  "system_prompt": self.system_prompt, "sampling": self._teacher_sampling(),
                  "config": self._teacher_config(), "handoff": self.handoff_info()}
        self.log.write_json("agent_request_static.json", static)

    def _teacher_sampling(self) -> Dict[str, Any]:
        cur = self.actor
        self._apply("teacher")
        try:
            return self._sampling()
        finally:
            self._apply(cur)

    def _teacher_config(self) -> Dict[str, Any]:
        cur = self.actor
        self._apply("teacher")
        try:
            return self.config()
        finally:
            self._apply(cur)

    def handoff_info(self) -> Dict[str, Any]:
        def pub(c):
            return {k_: v for k_, v in c.items() if k_ != "api_key"}
        info = {"k": self.k, "student": pub(self.actor_cfg["student"]), "teacher": pub(self.actor_cfg["teacher"]),
                "student_answer": self.student_answer}
        # round-2 keys only when an option is on, so default-off output is identical to round 1
        if self.live_loop:
            info["live_loop_enabled"] = True
        if self.prompt_max_steps is not None:
            info["prompt_max_steps"] = self.prompt_max_steps
        nd = {kd: {"path": v["path"], "sha256": v["sha256"]} for kd, v in self.nudges.items() if v}
        if nd:
            info["nudges"] = nd           # file + hash only, never the text
        return info

    # ----------------------------------------------------------- teacher-only transient nudges
    def _active_nudges(self) -> List[Tuple[str, Dict[str, Any]]]:
        if self.actor != "teacher":
            return []
        out = []
        if self._rollback_nudge_on and self.nudges["rollback"]:
            out.append(("rollback", self.nudges["rollback"]))
        if self.nudges["teacher"]:
            out.append(("teacher", self.nudges["teacher"]))
        return out

    def _call(self):
        """HoloAgent._call, with the active nudges appended to THIS request only. HoloAgent.predict has already
        logged the request (messages_for_log) before calling us, and appends the assistant turn after we return, so
        self.messages (the shared history) is untouched: the extra list exists only for the duration of the call."""
        act = self._active_nudges()
        if not act:
            return super()._call()
        shared = self.messages
        self.messages = shared + [{"role": "user", "content": nd["text"]} for _, nd in act]
        try:
            return super()._call()
        finally:
            self.messages = shared

    # ----------------------------------------------------------- one step
    def _one(self, instruction: str, obs: Dict[str, Any], is_last_step: bool) -> Tuple[Dict[str, Any], List[str], _BufferLog]:
        real = self.log
        buf = _BufferLog(real)
        self.log = buf
        try:
            record, actions = super().predict(instruction, obs, is_last_step=is_last_step)
        finally:
            self.log = real
        return record, actions, buf

    def _annotate(self, record: Dict[str, Any]) -> None:
        record["actor"] = self.actor
        record["actor_model"] = self.model
        record["actor_base_url"] = self.base_url
        record["handoff_k"] = self.k
        act = self._active_nudges()
        if act:
            record["teacher_nudge"] = {"kinds": [kd for kd, _ in act], "sha256": [nd["sha256"] for _, nd in act]}

    def _live_loop_at(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The loop of kpick.first_loop_step if it starts exactly at this (buffered, not yet executed) student step."""
        if not self.live_loop or not self.result_dir or record.get("terminal") is not None:
            return None
        import kpick                                       # lib/handoff/kpick.py (same dir; on sys.path)
        lp = kpick.first_loop_step(self.result_dir, records=self._student_records + [record])
        if lp and int(lp["step"]) == int(record.get("step") or -1):
            return lp
        return None

    def _rollback(self, buf: _BufferLog, record: Dict[str, Any], why: str, snap) -> None:
        for r in buf.records:
            self._annotate(r)
            r["discarded"] = why
            self.discard_log.write(r)
        self.discarded.append({"step": record.get("step"), "terminal": record.get("terminal"),
                               "tool_calls": record.get("tool_calls"), "why": why})
        self.messages, self.step_idx, self.system_prompt = snap
        self.done = False
        self._apply("teacher")
        self.handoff_step = self.step_idx + 1

    def predict(self, instruction: str, obs: Dict[str, Any], is_last_step: bool = False):
        if self.actor == "student" and self.step_idx >= self.k:
            self._apply("teacher")
            self.handoff_step = self.step_idx + 1
            self.trigger = self.trigger or "k"
        if self.actor == "student" and self.student_answer == "handoff":
            snap = (copy.deepcopy(self.messages), self.step_idx, self.system_prompt)
            record, actions, buf = self._one(instruction, obs, is_last_step)
            if record.get("terminal") is not None:
                # roll the step back and let the teacher take it on the same screenshot
                self._rollback(buf, record, "student_answer_before_k", snap)
                self.trigger = "answer"
                self._rollback_nudge_on = True
            else:
                lp = self._live_loop_at(record)
                if lp is not None:
                    # the loop starts at this step: roll it back, the teacher takes the same step (k = d - 1)
                    self._rollback(buf, record, "student_loop_live", snap)
                    self.trigger = "live_loop"
                    self.live_loop_hit = {"step": int(lp["step"]), "kind": lp.get("kind")}
                else:
                    for r in buf.records:
                        self._annotate(r)
                        self.log.write(r)
                    self.actors.append("student")
                    if self.live_loop:
                        self._student_records.append(record)
                    return record, actions
        record, actions, buf = self._one(instruction, obs, is_last_step)
        nudged = bool(self._active_nudges())
        for r in buf.records:
            self._annotate(r)
            self.log.write(r)
        if nudged:
            self.n_nudged_teacher_steps += 1
        self.actors.append(self.actor)
        return record, actions

    def summary(self) -> Dict[str, Any]:
        n_s = sum(1 for a in self.actors if a == "student")
        out = {**self.handoff_info(), "handoff_step": self.handoff_step, "n_student_steps": n_s,
               "n_teacher_steps": len(self.actors) - n_s, "actors": list(self.actors),
               # same entries as round 1 (p3_samples counts them); live-loop rollbacks are listed apart
               "discarded_student_answers": [{x: d[x] for x in ("step", "terminal", "tool_calls")}
                                             for d in self.discarded if d["why"] == "student_answer_before_k"],
               "trigger": self.trigger}
        if self.live_loop:
            out["live_loop"] = self.live_loop_hit
            out["discarded_live_loop"] = [{x: d[x] for x in ("step", "tool_calls")}
                                          for d in self.discarded if d["why"] == "student_loop_live"]
        if any(self.nudges.values()):
            out["n_nudged_teacher_steps"] = self.n_nudged_teacher_steps
        return out
