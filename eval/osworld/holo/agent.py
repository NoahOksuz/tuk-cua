"""HoloAgent: H Company's documented function-calling agent loop for Holo4 / Holo3.1 on OSWorld.

Documented loop (hub.hcompany.ai/models-api/build-an-agent/function-calling.md and
core-concepts.md), implemented as written:
  messages = [system(SYSTEM_PROMPT), user(task)]
  each step:
    append user observation  [text "<observation>\\n", image_url, text "\\n</observation>"]
    trim_to_last_n_images(messages, n=3)       # older images -> "[screenshot evicted]"
    resp = chat.completions.create(tools=..., tool_choice="required", temperature=0.8,
                                   extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    append {"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls}
                                               # parsed output only: message.reasoning is never fed back
    no tool call -> keep looping (not a stop)
    for each call: "answer" -> stop; else execute and append {"role": "tool", "tool_call_id", "content"}
Coordinates are integers in [0, 1000] over the screenshot; abs = int(x/1000 * width).

OSWorld glue (not specified by H; see the cua22 report for each guess):
  * `answer` -> DONE, or FAIL when its last line is `[TASK=INFEASIBLE]` (H's OSWorld harness rule).
  * GUI tool results are empty strings; failures use H's `<error tool=...>` text and skip the rest of the chain.
  * Step-budget policy defaults to EvoCUA parity (FAIL if the last allowed step does not answer).
"""
from __future__ import annotations

import datetime as _dt
import io
import json
import logging
import os
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from . import prompts as P
from .tools import (GUI_TOOLS, ToolError, action_to_pyautogui, answer_to_terminal, build_tools, render_plan,
                    to_pixels, _as_number)
from .trace import ImageStore, StepLog, messages_for_log, png_data_url, response_to_dict

logger = logging.getLogger("desktopenv.holo")

FINAL_STEP_POLICIES = ("evocua_fail", "alert_then_fail", "alert_only", "none")


class ModelCallError(RuntimeError):
    pass


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    val = getattr(obj, name, None)
    if val is None:
        extra = getattr(obj, "model_extra", None) or {}
        val = extra.get(name, default)
    return default if val is None else val


# --------------------------------------------------------------- qwen3_coder fallback

_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _coerce(value: str, schema: Optional[Dict[str, Any]]) -> Any:
    typ = (schema or {}).get("type")
    types = typ if isinstance(typ, list) else [typ]
    if "string" in types and len(types) == 1:
        return value
    try:
        return json.loads(value)
    except Exception:
        return value


def parse_qwen3_coder_text(text: str, tools: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Fallback parser for qwen3_coder-format calls left in `content` (server parser failure).

    Returns (content_before_first_call, tool_calls in OpenAI shape with JSON-string arguments).
    """
    if not text or "<tool_call>" not in text:
        return text, []
    schemas = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools}
    calls = []
    for m in _TC_RE.finditer(text):
        name, body = m.group(1).strip(), m.group(2)
        props = schemas.get(name, {})
        args = {k.strip(): _coerce(v, props.get(k.strip())) for k, v in _PARAM_RE.findall(body)}
        calls.append({"id": f"fallback-{uuid.uuid4().hex}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return text.split("<tool_call>", 1)[0].rstrip(), calls


# --------------------------------------------------------------- agent


class HoloAgent:
    def __init__(
        self,
        model: str = "holo4-27b",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.8,
        top_p: Optional[float] = 0.95,
        top_k: Optional[int] = 20,
        max_tokens: int = 8192,
        enable_thinking: bool = True,
        reasoning_effort: Optional[str] = None,
        max_images: int = 3,
        max_images_high: Optional[int] = None,
        max_steps: int = 50,
        system_prompt_variant: str = "holo_gui",
        password: str = "password",
        enable_zoom: bool = True,
        enable_plan: bool = True,
        infeasible_rule: str = "h_marker",
        final_step_policy: str = "evocua_fail",
        gui_tool_result: str = "",
        malformed_retries: int = 0,
        api_retries: int = 8,
        request_timeout: float = 600.0,
        client: Any = None,
        date: Optional[str] = None,
        **_ignored: Any,
    ):
        if final_step_policy not in FINAL_STEP_POLICIES:
            raise ValueError(f"final_step_policy must be one of {FINAL_STEP_POLICIES}")
        if max_images_high is not None and max_images_high < max_images:
            raise ValueError(f"max_images_high ({max_images_high}) must be >= max_images ({max_images})")
        self.model = model
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "local")
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.max_images = max_images
        self.max_images_high = max_images_high
        self.max_steps = max_steps
        self.system_prompt_variant = system_prompt_variant
        self.password = password
        self.enable_zoom = enable_zoom
        self.enable_plan = enable_plan
        self.infeasible_rule = infeasible_rule
        self.final_step_policy = final_step_policy
        self.gui_tool_result = gui_tool_result
        self.malformed_retries = malformed_retries
        self.api_retries = api_retries
        self.request_timeout = request_timeout
        self._client = client
        self._date = date
        self.tools = build_tools(enable_zoom=enable_zoom, enable_plan=enable_plan)
        self.tool_names = [t["function"]["name"] for t in self.tools]
        self.reset()

    # ----------------------------------------------------------- lifecycle
    def reset(self, _logger: Optional[logging.Logger] = None, result_dir: Optional[str] = None,
              image_store: Optional[ImageStore] = None, **_ignored: Any) -> None:
        global logger
        if _logger is not None:
            logger = _logger
        self.result_dir = result_dir
        self.store = image_store or ImageStore(result_dir)
        self.log = StepLog(result_dir, "agent_steps.jsonl")
        self.messages: List[Dict[str, Any]] = []
        self.step_idx = 0
        self.system_prompt: Optional[str] = None
        self.done = False

    @property
    def client(self):
        if self._client is None:
            import openai
            self._client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key,
                                         timeout=self.request_timeout, max_retries=0)
        return self._client

    def _budget_alert(self) -> bool:
        return self.final_step_policy in ("alert_then_fail", "alert_only")

    def _start(self, instruction: str, width: int, height: int) -> None:
        self.system_prompt = P.build_system_prompt(
            self.system_prompt_variant, width=width, height=height, password=self.password,
            max_steps=self.max_steps, enable_zoom=self.enable_zoom, enable_plan=self.enable_plan,
            budget_alert=self._budget_alert(), date=self._date)
        self.messages = [{"role": "system", "content": self.system_prompt},
                         {"role": "user", "content": instruction}]
        self.log.write_json("agent_request_static.json", {
            "agent": "holo", "model": self.model, "base_url": self.base_url,
            "tools": self.tools, "tool_choice": "required", "system_prompt": self.system_prompt,
            "sampling": self._sampling(), "config": self.config()})

    def config(self) -> Dict[str, Any]:
        keys = ["model", "temperature", "top_p", "top_k", "max_tokens", "enable_thinking", "reasoning_effort",
                "max_images", "max_steps", "system_prompt_variant", "enable_zoom", "enable_plan",
                "infeasible_rule", "final_step_policy", "gui_tool_result", "malformed_retries"]
        cfg = {k: getattr(self, k) for k in keys}
        if self.max_images_high is not None:
            cfg["max_images_high"] = self.max_images_high
        return cfg

    def _sampling(self) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.top_p is not None:
            kw["top_p"] = self.top_p
        ctk: Dict[str, Any] = {"enable_thinking": self.enable_thinking}
        if self.reasoning_effort:
            ctk["reasoning_effort"] = self.reasoning_effort
        extra: Dict[str, Any] = {"chat_template_kwargs": ctk}
        if self.top_k is not None:
            extra["top_k"] = self.top_k
        kw["extra_body"] = extra
        return kw

    # ----------------------------------------------------------- model call
    def _call(self) -> Tuple[Any, float, int]:
        import openai
        retryable = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError,
                     openai.RateLimitError)
        last: Optional[Exception] = None
        for attempt in range(1, self.api_retries + 1):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=self.messages, tools=self.tools, tool_choice="required",
                    **self._sampling())
                return resp, time.time() - t0, attempt
            except retryable as e:  # transport/server errors: same request again, not a step
                last = e
                logger.warning("Holo call failed (attempt %d/%d): %s", attempt, self.api_retries, e)
                time.sleep(min(10.0 * attempt, 60.0))
        raise ModelCallError(f"model call failed after {self.api_retries} attempts: {last}")

    # ----------------------------------------------------------- one step
    def predict(self, instruction: str, obs: Dict[str, Any], is_last_step: bool = False) -> Tuple[Dict[str, Any], List[str]]:
        """Run one model step. Returns (step_record, actions) where actions are pyautogui
        scripts and/or one terminal action ("DONE"/"FAIL") for DesktopEnv.step."""
        png = obs["screenshot"]
        width, height = Image.open(io.BytesIO(png)).size
        if self.step_idx == 0:
            self._start(instruction, width, height)
        self.step_idx += 1
        self.messages.append(P.observation_message(png_data_url(png)))
        alert = is_last_step and self._budget_alert()
        if alert:
            self.messages.append({"role": "user", "content": P.ALERT_TEXT})
        evicted = P.trim_to_last_n_images(self.messages, self.max_images, max_images_high=self.max_images_high)

        attempts: List[Dict[str, Any]] = []
        parsed = None
        for sample in range(self.malformed_retries + 1):
            logged_request = messages_for_log(self.messages, self.store, "img")
            resp, latency, api_attempts = self._call()
            parsed = self._parse(resp)
            attempts.append({"request_messages": logged_request, "response": response_to_dict(resp),
                             "latency_s": round(latency, 3), "api_attempts": api_attempts, "parsed": parsed})
            if parsed["tool_calls"]:
                break
            logger.warning("Step %d: no tool call (finish_reason=%s), sample %d", self.step_idx,
                           parsed["finish_reason"], sample + 1)

        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": parsed["content"]}
        if parsed["tool_calls"]:
            assistant_msg["tool_calls"] = parsed["tool_calls"]
        elif assistant_msg["content"] is None:
            assistant_msg["content"] = ""
        self.messages.append(assistant_msg)

        executed, actions, terminal = self._dispatch(parsed["tool_calls"], png, width, height)

        override = None
        if terminal is None and is_last_step and self.final_step_policy in ("evocua_fail", "alert_then_fail"):
            # EvoCUA parity: at the step limit a non-answer becomes FAIL and the step's own
            # actions are not executed (mm_agents/evocua/evocua_agent.py, _predict_s2).
            override = {"policy": self.final_step_policy, "replaced_actions": actions}
            actions, terminal = ["FAIL"], "FAIL"
        if terminal is not None:
            self.done = True

        record = {
            "step": self.step_idx,
            "time": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "screen_size": [width, height],
            "is_last_step": is_last_step,
            "budget_alert_sent": alert,
            "images_evicted_this_step": evicted,
            "request": {"model": self.model, "tool_choice": "required", "tools_ref": "agent_request_static.json",
                        **{k: v for k, v in self._sampling().items()}},
            "attempts": attempts,
            "reasoning": parsed["reasoning"],
            "content": parsed["content"],
            "tool_calls": parsed["tool_calls"],
            "finish_reason": parsed["finish_reason"],
            "usage": parsed["usage"],
            "parse_notes": parsed["notes"],
            "executed": executed,
            "actions": actions,
            "terminal": terminal,
            "final_step_override": override,
        }
        self.log.write(record)
        return record, actions

    # ----------------------------------------------------------- parsing
    def _parse(self, resp: Any) -> Dict[str, Any]:
        notes: List[str] = []
        choices = _get(resp, "choices") or []
        if not choices:
            return {"content": None, "reasoning": None, "tool_calls": [], "finish_reason": None,
                    "usage": response_to_dict(_get(resp, "usage")), "notes": ["no choices"]}
        ch = choices[0]
        msg = _get(ch, "message")
        content = _get(msg, "content")
        reasoning = _get(msg, "reasoning") or _get(msg, "reasoning_content")
        if reasoning is None and isinstance(content, str) and "</think>" in content:
            reasoning, content = content.split("</think>", 1)
            reasoning = reasoning.replace("<think>", "").strip()
            content = content.lstrip("\n")
            notes.append("reasoning split from content (no server reasoning parser?)")
        calls = []
        for tc in _get(msg, "tool_calls") or []:
            fn = _get(tc, "function")
            calls.append({"id": _get(tc, "id") or f"call-{uuid.uuid4().hex}", "type": "function",
                          "function": {"name": _get(fn, "name"), "arguments": _get(fn, "arguments") or "{}"}})
        if not calls and isinstance(content, str) and "<tool_call>" in content:
            content, calls = parse_qwen3_coder_text(content, self.tools)
            if calls:
                notes.append("tool calls recovered from content by fallback qwen3_coder parser")
        if isinstance(content, str) and calls and not content.strip():
            content = None
        return {"content": content, "reasoning": reasoning, "tool_calls": calls,
                "finish_reason": _get(ch, "finish_reason"), "usage": response_to_dict(_get(resp, "usage")),
                "notes": notes}

    # ----------------------------------------------------------- dispatch
    def _tool_msg(self, call_id: str, content: Any) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def _dispatch(self, calls: List[Dict[str, Any]], png: bytes, width: int, height: int):
        executed: List[Dict[str, Any]] = []
        actions: List[str] = []
        terminal: Optional[str] = None
        failed = False
        for call in calls:
            name = call["function"]["name"]
            cid = call["id"]
            item: Dict[str, Any] = {"tool_call_id": cid, "name": name, "raw_arguments": call["function"]["arguments"]}
            executed.append(item)
            if terminal is not None:
                item["status"] = "not_run_after_answer"
                continue
            if failed:
                err = P.tool_error_text(name, "Skipped because an earlier call in this step failed.", "harness")
                self._tool_msg(cid, err)
                item.update(status="skipped", tool_result=err)
                continue
            try:
                raw = call["function"]["arguments"]
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
                if not isinstance(args, dict):
                    raise ToolError("Arguments must be a JSON object.")
                item["args"] = args
                if name not in self.tool_names:
                    raise ToolError(f"Tool {name} not found. Available tools: {', '.join(self.tool_names)}.")
                if name == "answer":
                    if "content" not in args:
                        raise ToolError("Missing required parameter(s): content.")
                    terminal = answer_to_terminal(args["content"], self.infeasible_rule)
                    actions.append(terminal)
                    item.update(status="terminal", terminal=terminal)
                    continue
                if name == "update_plan":
                    result = render_plan(args.get("goals"))
                    self._tool_msg(cid, result)
                    item.update(status="ok", tool_result=result)
                    continue
                if name == "zoom_desktop":
                    content, zoom_png, box = self._zoom(args, png, width, height)
                    self._tool_msg(cid, content)
                    ref = self.store.ref(zoom_png, "zoom")
                    item.update(status="ok", tool_result=[content[0], ref], zoom_box=box)
                    continue
                if name in GUI_TOOLS:
                    code = action_to_pyautogui(name, args, width, height)
                    actions.append(code)
                    self._tool_msg(cid, self.gui_tool_result)
                    item.update(status="ok", pyautogui=code, tool_result=self.gui_tool_result)
                    continue
                raise ToolError(f"Tool {name} not found. Available tools: {', '.join(self.tool_names)}.")
            except json.JSONDecodeError as e:
                err = P.tool_error_text(name, f"Arguments are not valid JSON: {e}")
            except ToolError as e:
                err = P.tool_error_text(name, str(e))
            self._tool_msg(cid, err)
            item.update(status="error", tool_result=err)
            failed = True
        return executed, actions, terminal

    def _zoom(self, args: Dict[str, Any], png: bytes, width: int, height: int):
        for k in ("x", "y", "zoom_factor"):
            if k not in args:
                raise ToolError(f"Missing required parameter(s): {k}.")
        zf = _as_number(args["zoom_factor"], "zoom_factor")
        if not (1.0 < zf <= 10.0):
            raise ToolError("`zoom_factor` must be > 1 and <= 10.")
        cx, cy = to_pixels(args["x"], args["y"], width, height)
        w, h = max(1, int(round(width / zf))), max(1, int(round(height / zf)))
        left = min(max(cx - w // 2, 0), width - w)
        top = min(max(cy - h // 2, 0), height - h)
        img = Image.open(io.BytesIO(png)).convert("RGB")
        crop = img.crop((left, top, left + w, top + h)).resize((width, height), Image.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        zoom_png = buf.getvalue()
        text = (f"Zoomed x{zf:g} on the region around ({args['x']}, {args['y']}) of the latest screenshot. "
                "This image is read-only: pointer coordinates still refer to the full screen.")
        content = [{"type": "text", "text": text},
                   {"type": "image_url", "image_url": {"url": png_data_url(zoom_png)}}]
        return content, zoom_png, [left, top, left + w, top + h]
