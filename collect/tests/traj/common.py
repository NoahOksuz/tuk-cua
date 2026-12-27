"""Shared helpers for the cua22_traj tests (stdlib only)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ORCH = os.path.dirname(os.path.dirname(HERE))
FIX = os.path.join(ORCH, "tests", "fixtures")
HOLO_RUN = os.path.join(FIX, "traj_run_holo")
QWEN_RUN = os.path.join(FIX, "traj_run_qwen")
LEGACY_RUN = os.path.join(FIX, "traj_legacy")
TEMPLATES = os.path.join(FIX, "chat_templates")
if ORCH not in sys.path:
    sys.path.insert(0, ORCH)


def holo_task(domain: str, tid: str, sample: Optional[str] = None) -> str:
    base = os.path.join(HOLO_RUN, "results", *([sample] if sample else []), "pyautogui", "screenshot", "holo4-27b")
    return os.path.join(base, domain, tid)


def qwen_task(domain: str, tid: str) -> str:
    return os.path.join(QWEN_RUN, "results", "pyautogui", "screenshot", "qwen3.5-4b", domain, tid)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="trajtest_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def copy_fixture(self, src: str, name: str = "copy") -> str:
        dst = os.path.join(self.tmp, name)
        shutil.copytree(src, dst)
        return dst


# --------------------------------------------------------------------------- hand-written synthetic Holo dir

OBS_OPEN, OBS_CLOSE, EVICTED = "<observation>\n", "\n</observation>", "[screenshot evicted]"


def _png(i: int) -> bytes:
    return b"\x89PNG-synthetic-%d" % i  # content is irrelevant for the holo path (never decoded)


def build_synth_holo_dir(root: str, task_id: str = "synth-1", domain: str = "os", n_steps: int = 5,
                         result: Optional[float] = 1.0, instruction: str = "Do the synthetic thing.",
                         model: str = "holo4-27b", reasoning: bool = True, max_images: int = 3,
                         final_answer: bool = True) -> str:
    """Write a result dir the way the runner would, but by hand (independent of the rebuild code):
    every request is spelled out from scratch with an explicit 'keep the newest 3 images' rule."""
    d = os.path.join(root, "pyautogui", "screenshot", model, domain, task_id)
    os.makedirs(d, exist_ok=True)
    system = "SYSTEM PROMPT synthetic"
    tools = [{"type": "function", "function": {"name": "click_desktop", "description": "c", "parameters": {
        "type": "object", "properties": {}, "required": []}}},
             {"type": "function", "function": {"name": "answer", "description": "a", "parameters": {
                 "type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}}}]
    static = {"agent": "holo", "model": model, "base_url": "http://127.0.0.1:8080/v1", "tools": tools,
              "tool_choice": "required", "system_prompt": system,
              "sampling": {"temperature": 0.8, "max_tokens": 8192, "top_p": 0.95,
                           "extra_body": {"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20}},
              "config": {"model": model, "max_images": max_images, "max_steps": 50, "enable_thinking": True}}
    with open(os.path.join(d, "agent_request_static.json"), "w") as f:
        json.dump(static, f)
    history: List[Dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": instruction}]
    recs = []
    for k in range(1, n_steps + 1):
        fn = f"step_{k - 1}.png"
        data = _png(k)
        with open(os.path.join(d, fn), "wb") as f:
            f.write(data)
        ref = {"type": "image_ref", "file": fn, "sha256": hashlib.sha256(data).hexdigest(), "mime": "image/png"}
        history.append({"role": "user", "content": [{"type": "text", "text": OBS_OPEN}, ref,
                                                     {"type": "text", "text": OBS_CLOSE}]})
        # explicit window rule: only the newest `max_images` images stay, older ones become text
        imgs = [c for m in history if isinstance(m["content"], list) for c in m["content"] if c["type"] == "image_ref"]
        for c in imgs[:-max_images] if len(imgs) > max_images else []:
            c.clear()
            c.update({"type": "text", "text": EVICTED})
        last = k == n_steps and final_answer
        call_id = f"call-{k}"
        if last:
            tc = [{"id": call_id, "type": "function", "function": {"name": "answer", "arguments": json.dumps({"content": "ok"})}}]
            executed = [{"tool_call_id": call_id, "name": "answer", "raw_arguments": tc[0]["function"]["arguments"],
                         "args": {"content": "ok"}, "status": "terminal", "terminal": "DONE"}]
            actions, terminal = ["DONE"], "DONE"
        else:
            args = json.dumps({"element": "button", "x": 10 * k, "y": 20 * k, "button": "left"})
            tc = [{"id": call_id, "type": "function", "function": {"name": "click_desktop", "arguments": args}}]
            executed = [{"tool_call_id": call_id, "name": "click_desktop", "raw_arguments": args, "status": "ok",
                         "pyautogui": f"pyautogui.click({k}, {k})", "tool_result": ""}]
            actions, terminal = [f"pyautogui.click({k}, {k})"], None
        content = None if last else f"step {k}"
        rsn = f"REASON-{k}\n" if reasoning else None
        recs.append({"step": k, "time": "2026-12-01T00:00:00+00:00", "screen_size": [1920, 1080],
                     "is_last_step": False, "budget_alert_sent": False, "images_evicted_this_step": 0,
                     "attempts": [{"request_messages": copy.deepcopy(history),
                                   "response": {"usage": {"prompt_tokens": 1000 * k, "completion_tokens": 50,
                                                          "prompt_tokens_details": {"cached_tokens": 10}}},
                                   "latency_s": 1.0, "api_attempts": 1, "parsed": {}}],
                     "reasoning": rsn, "content": content, "tool_calls": tc, "finish_reason": "tool_calls",
                     "usage": {"prompt_tokens": 1000 * k, "completion_tokens": 50,
                               "prompt_tokens_details": {"cached_tokens": 10}},
                     "parse_notes": [], "executed": executed, "actions": actions, "terminal": terminal,
                     "final_step_override": None})
        history.append({"role": "assistant", "content": content, "tool_calls": tc})
        for it in executed:
            if "tool_result" in it:
                history.append({"role": "tool", "tool_call_id": it["tool_call_id"], "content": it["tool_result"]})
    with open(os.path.join(d, "agent_steps.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    if result is not None:
        with open(os.path.join(d, "result.txt"), "w") as f:
            f.write(f"{result}\n")
        with open(os.path.join(d, "summary.json"), "w") as f:
            json.dump({"task_id": task_id, "instruction": instruction, "result": result, "steps": n_steps,
                       "terminal": "DONE" if final_answer else None, "max_steps": 50, "agent": "HoloAgent",
                       "infeasible_task": False}, f)
    return d
