"""Offline fixtures for the cua22 agent tests: no GPU, no VM, no network.

Mock responses are shaped exactly like vLLM 0.34's OpenAI-compatible chat completion
with `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`. The message/tool-call
shapes were produced by running vLLM 0.34's own qwen3 reasoning parser and qwen3_coder
tool parser (CPU only) on synthetic Holo outputs: reasoning in `message.reasoning`
(trailing newline kept), `content` = the text before the first <tool_call> stripped,
or null; tool call ids `chatcmpl-tool-<16 hex>`; `arguments` a JSON string with
schema-typed values; finish_reason "tool_calls" / "length".
"""
from __future__ import annotations

import copy
import io
import json
import os
import sys
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PIL import Image, ImageDraw  # noqa: E402


def make_png(i: int, size=(1920, 1080)) -> bytes:
    img = Image.new("RGB", size, ((37 * i) % 256, (91 * i) % 256, (53 * i + 7) % 256))
    d = ImageDraw.Draw(img)
    d.rectangle([10 + i, 10, 200 + i, 120], fill=(255, 255, 255))
    d.text((20 + i, 40), f"screen {i}", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def vllm_completion(content: Optional[str] = None, reasoning: Optional[str] = None,
                    tool_calls: Sequence[Tuple[str, Any]] = (), finish_reason: Optional[str] = None,
                    model: str = "holo4-27b", prompt_tokens: int = 9000, completion_tokens: int = 120,
                    cached_tokens: Optional[int] = None) -> Dict[str, Any]:
    tcs = []
    for name, args in tool_calls:
        arguments = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        tcs.append({"id": f"chatcmpl-tool-{uuid.uuid4().hex[:16]}", "type": "function",
                    "function": {"name": name, "arguments": arguments}})
    if finish_reason is None:
        finish_reason = "tool_calls" if tcs else "stop"
    msg = {"role": "assistant", "content": content, "refusal": None, "annotations": None, "audio": None,
           "function_call": None, "tool_calls": tcs, "reasoning": reasoning}
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": 1796000000, "model": model,
        "choices": [{"index": 0, "message": msg, "logprobs": None, "finish_reason": finish_reason,
                     "stop_reason": None, "token_ids": None}],
        "service_tier": None, "system_fingerprint": None,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens + completion_tokens,
                  "completion_tokens": completion_tokens,
                  "prompt_tokens_details": None if cached_tokens is None else {"cached_tokens": cached_tokens}},
        "prompt_logprobs": None, "prompt_token_ids": None, "kv_transfer_params": None,
    }


def as_sdk(resp: Dict[str, Any]):
    from openai.types.chat import ChatCompletion
    return ChatCompletion.model_validate(resp)


class _Completions:
    def __init__(self, outer):
        self.outer = outer

    def create(self, **kw):
        self.outer.requests.append(copy.deepcopy(kw))
        if not self.outer.script:
            raise AssertionError("FakeClient: no scripted response left")
        nxt = self.outer.script.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return as_sdk(nxt) if isinstance(nxt, dict) else nxt


class FakeClient:
    """Stands in for openai.OpenAI; records every request's kwargs."""

    def __init__(self, script: List[Any]):
        self.script = list(script)
        self.requests: List[Dict[str, Any]] = []
        self.chat = type("Chat", (), {})()
        self.chat.completions = _Completions(self)


class _Controller:
    def start_recording(self):
        pass

    def end_recording(self, path):
        pass


class FakeEnv:
    """Minimal DesktopEnv stand-in with OSWorld's FAIL/DONE/infeasible evaluation semantics."""

    def __init__(self, feasible: bool = True, success_if_done: bool = True):
        self.feasible = feasible
        self.success_if_done = success_if_done
        self.controller = _Controller()
        self.vm_ip = "127.0.0.1"
        self.action_history: List[Any] = []
        self.n = 0

    def reset(self, task_config=None):
        self.action_history = []
        self.n = 0

    def _get_obs(self):
        return {"screenshot": make_png(self.n)}

    def step(self, action, pause=2):
        self.action_history.append(action)
        self.n += 1
        done = action in ("DONE", "FAIL")
        info = {"fail": True} if action == "FAIL" else ({"done": True} if action == "DONE" else {})
        return self._get_obs(), 0, done, info

    def evaluate(self):
        last = self.action_history[-1] if self.action_history else None
        if not self.feasible:
            return 1 if last == "FAIL" else 0
        if last == "FAIL":
            return 0
        return 1 if (self.success_if_done and last == "DONE") else 0


class Args:
    sleep_after_execution = 0.0
    settle_after_reset = 0
    settle_before_eval = 0
    result_dir = None
    model = "test-model"
