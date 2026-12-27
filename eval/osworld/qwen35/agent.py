"""Qwen35Agent: the Qwen3.5 native computer-use control, built on OSWorld's own Qwen agent.

OSWorld already ships the Qwen team's scaffold (`mm_agents/qwen`, QwenAgent, from the
Qwen-CUA paper). It renders the `computer_use` function in the exact qwen3_coder XML
tool format that the Qwen3.5 chat template uses (`<tool_call><function=computer_use>
<parameter=action>...`), with coordinates on a 0-1000 relative grid, screenshots
resized with smart_resize(factor=32), up to 20 screenshots in history (older ones
folded to text) and `terminate(status=success|failure)` for DONE/FAIL. So it fits
Qwen3.5 and is reused unchanged (subclassed, not edited). This wrapper only adds
what our vLLM setup and the cua22 runs need:

  * thinking control through `chat_template_kwargs.enable_thinking` (QwenAgent only
    sends it to DashScope; the Qwen3.5-4B and -0.8B templates default to opposite
    thinking modes, so it must be explicit);
  * vLLM >= 0.11 returns reasoning in `message.reasoning` (QwenAgent reads only the
    deprecated `reasoning_content`); reasoning is logged, and by default dropped from
    history ("No Thinking Content in History", Qwen3.5 model card);
  * top_k / presence_penalty passthrough;
  * the same per-step replay log as the Holo agent;
  * the EvoCUA step-limit parity rule (FAIL if the last allowed step is not terminal).
"""
from __future__ import annotations

import base64
import datetime as _dt
import io
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from mm_agents.qwen.client import extract_content_text, extract_message_field
from mm_agents.qwen.images import process_image
from mm_agents.qwen.main import QwenAgent
from mm_agents.holo.trace import ImageStore, StepLog, messages_for_log, response_to_dict, sha256_bytes

_log = logging.getLogger("desktopenv.qwen35")


class Qwen35Agent(QwenAgent):
    QWEN_IMAGE_TRANSFORM = "mm_agents.qwen.images.process_image(png) -> base64 PNG (smart_resize factor=32)"

    def __init__(
        self,
        *args: Any,
        enable_thinking: bool = True,
        top_k: Optional[int] = 20,
        presence_penalty: Optional[float] = None,
        history_reasoning: str = "drop",
        final_step_policy: str = "evocua_fail",
        api_retries: int = 8,
        request_timeout: float = 600.0,
        client: Any = None,
        **kwargs: Any,
    ):
        super().__init__(*args, enable_thinking=enable_thinking, **kwargs)
        if history_reasoning not in ("drop", "keep"):
            raise ValueError("history_reasoning must be drop or keep")
        if final_step_policy not in ("evocua_fail", "none"):
            raise ValueError("final_step_policy must be evocua_fail or none")
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.history_reasoning = history_reasoning
        self.final_step_policy = final_step_policy
        self.api_retries = api_retries
        self.request_timeout = request_timeout
        self._client = client
        self._init_trace(None, None)

    def _init_trace(self, result_dir: Optional[str], store: Optional[ImageStore]) -> None:
        self.result_dir = result_dir
        self.store = store or ImageStore(result_dir)
        self.trace = StepLog(result_dir, "agent_steps.jsonl")
        self._calls: List[Dict[str, Any]] = []
        self._static_written = False
        self.step_idx = 0

    def reset(self, _logger=None, result_dir: Optional[str] = None, image_store: Optional[ImageStore] = None,
              *args: Any, **kwargs: Any):
        super().reset(_logger, *args, **kwargs)
        self._init_trace(result_dir, image_store)

    @property
    def client(self):
        if self._client is None:
            import openai
            self._client = openai.OpenAI(base_url=self.base_url or os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"),
                                         api_key=self.api_key or os.environ.get("OPENAI_API_KEY", "local"),
                                         timeout=self.request_timeout, max_retries=0)
        return self._client

    def _request_kwargs(self, payload: Dict[str, Any], model: str) -> Dict[str, Any]:
        extra: Dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": bool(self.enable_thinking)}}
        if self.top_k is not None:
            extra["top_k"] = self.top_k
        kw: Dict[str, Any] = {"model": model, "messages": payload["messages"],
                              "max_tokens": payload.get("max_tokens", self.max_tokens),
                              "temperature": payload.get("temperature", self.temperature),
                              "top_p": payload.get("top_p", self.top_p), "extra_body": extra}
        if self.presence_penalty is not None:
            kw["presence_penalty"] = self.presence_penalty
        return kw

    # QwenAgent.predict -> self.call_llm(payload, model); we replace the transport only.
    def call_llm(self, payload: Dict, model: str) -> str:
        import openai
        retryable = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError,
                     openai.RateLimitError)
        kw = self._request_kwargs(payload, model)
        if not self._static_written:
            self.trace.write_json("agent_request_static.json", {
                "agent": "qwen35", "model": model, "system_prompt": payload["messages"][0],
                "sampling": {k: v for k, v in kw.items() if k not in ("messages",)},
                "config": self.config()})
            self._static_written = True
        last = None
        for attempt in range(1, self.api_retries + 1):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(**kw)
                break
            except retryable as e:
                last = e
                _log.warning("Qwen35 call failed (attempt %d/%d): %s", attempt, self.api_retries, e)
                time.sleep(min(10.0 * attempt, 60.0))
        else:
            raise RuntimeError(f"model call failed after {self.api_retries} attempts: {last}")
        latency = time.time() - t0
        choice = resp.choices[0] if resp.choices else None
        msg = choice.message if choice is not None else None
        content = extract_content_text(extract_message_field(msg, "content")) if msg is not None else ""
        reasoning = (extract_message_field(msg, "reasoning") or extract_message_field(msg, "reasoning_content")
                     if msg is not None else None)
        reasoning = extract_content_text(reasoning) if reasoning else None
        if self.history_reasoning == "keep" and reasoning and reasoning.strip():
            text = f"<think>\n{reasoning.strip()}\n</think>\n\n{content.lstrip()}"
        else:
            text = content
        self._calls.append({
            "request_messages": messages_for_log(payload["messages"], self.store, "qwenimg"),
            "response": response_to_dict(resp), "latency_s": round(latency, 3), "api_attempts": attempt,
            "reasoning": reasoning, "content": content, "returned_to_agent": text,
            "finish_reason": getattr(choice, "finish_reason", None),
            "usage": response_to_dict(getattr(resp, "usage", None)),
        })
        return text

    def config(self) -> Dict[str, Any]:
        keys = ["model", "max_tokens", "top_p", "temperature", "top_k", "presence_penalty", "enable_thinking",
                "history_reasoning", "history_n", "image_max", "fold_size", "coordinate_type", "final_step_policy"]
        return {k: getattr(self, k, None) for k in keys}

    def predict(self, instruction: str, obs: Dict, is_last_step: bool = False) -> Tuple[Dict[str, Any], List[str]]:
        raw = obs["screenshot"]
        # Register the deterministic resize so the log can point at the raw screenshot file.
        processed = base64.b64decode(process_image(raw))
        src = self.store.by_sha.get(sha256_bytes(raw))
        if src is not None:
            self.store.register_derived(processed, src, self.QWEN_IMAGE_TRANSFORM)
        self._calls = []
        self.step_idx += 1
        response, codes = super().predict(instruction, obs)
        codes = list(codes or [])
        override = None
        first = str(codes[0]).upper() if codes else ""
        if is_last_step and self.final_step_policy == "evocua_fail" and first not in ("DONE", "FAIL"):
            override = {"policy": self.final_step_policy, "replaced_actions": codes}
            codes = ["FAIL"]
        terminal = codes[0] if codes and codes[0] in ("DONE", "FAIL") else None
        record = {
            "step": self.step_idx, "time": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "is_last_step": is_last_step, "attempts": self._calls,
            "low_level_instruction": self.actions[-1] if self.actions else None,
            "actions": codes, "terminal": terminal, "final_step_override": override,
        }
        self.trace.write(record)
        return record, codes
