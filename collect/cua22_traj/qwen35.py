"""Qwen3.5 control agent (mm_agents/qwen35 over OSWorld's mm_agents/qwen) logs -> compact steps,
deterministic request rebuild, quality stats, image materialisation.

QwenAgent builds the request from scratch every step (history.build_messages):
  system (tools + format text, list-of-chunks content)
  per kept step: user [image, instruction_prompt] (first kept turn) or
                      [<tool_response>\\n, image, \\n</tool_response>] (later turns),
                 an image folded away (step <= folded_prefix_k) becomes a text chunk
                 "This screenshot has been collapsed.",
                 assistant = ensure_empty_think_prefix(response of that step)   # reasoning dropped
The image the model sees is the smart_resize(factor=32) re-encode of the raw screenshot; the log
references the raw step_*.png with a `transform` note (see ImageStore.register_derived).
"""
from __future__ import annotations

import copy
import io
import math
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .holo import (LOOP_CYCLE, LOOP_REPEAT, LOOP_STUCK, _longest_block, _usage, compact_ref, img_chunk,
                   tokens_total)
from .util import first_diff, jsonable, sha256_bytes, strip_paths

DEFAULT_COLLAPSE_TEXT = "This screenshot has been collapsed."
EMPTY_THINK = "<think>\n\n</think>\n\n"
_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_ACTION_RE = re.compile(r"<parameter=action>\s*([A-Za-z_]+)\s*</parameter>")


# --------------------------------------------------------------------------- ports of qwen history helpers

def update_folding_state(total_screenshots: int, folded_prefix_k: int, image_max: int, fold_size: int) -> int:
    while (total_screenshots - folded_prefix_k) > image_max:
        folded_prefix_k += fold_size
    if folded_prefix_k > total_screenshots:
        folded_prefix_k = total_screenshots
    return folded_prefix_k


def previous_actions_text(actions: List[Any], start_step: int) -> str:
    prev = [f"Step {i + 1}: {actions[i]}" for i in range(0, min(start_step - 1, len(actions)))]
    return "\n".join(prev) if prev else "None"


def build_instruction_prompt(instruction: str, previous_actions_str: str) -> str:
    return ("\nPlease generate the next move according to the UI screenshot, instruction and previous actions.\n\n"
            f"Instruction: {instruction}\n\n"
            f"Previous actions:\n"
            f"{previous_actions_str}")


def ensure_empty_think_prefix(response: str) -> str:
    text = response or ""
    if _THINK_RE.match(text):
        return text
    return EMPTY_THINK + text.lstrip("\n")


def strip_think(response: str) -> str:
    """Replace a leading <think>..</think> block by the empty one (used when a run kept reasoning in history)."""
    return _THINK_RE.sub(EMPTY_THINK, response or "", count=1)


# --------------------------------------------------------------------------- extraction

def find_qwen_obs(request_messages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not request_messages:
        return None
    m = request_messages[-1]
    if m.get("role") != "user" or not isinstance(m.get("content"), list):
        return None
    for ch in m["content"]:
        if ch.get("type") == "image_ref":
            return ch
    return None


def extract_qwen_steps(raw: List[Dict[str, Any]], task_dir: Optional[str]) -> List[Dict[str, Any]]:
    steps = []
    for r in raw:
        atts = r.get("attempts") or []
        a = atts[-1] if atts else {}
        obs = find_qwen_obs(a.get("request_messages") or [])
        steps.append({
            "step": r.get("step"),
            "time": r.get("time"),
            "is_last_step": bool(r.get("is_last_step")),
            "n_attempts": len(atts),
            "obs": compact_ref(obs, task_dir) if obs else None,
            "content": a.get("content"),
            "reasoning": a.get("reasoning"),
            "returned_to_agent": a.get("returned_to_agent"),
            "finish_reason": a.get("finish_reason") or None,
            "usage": _usage(a.get("usage") or (a.get("response") or {}).get("usage")),
            "latency_s": a.get("latency_s"),
            "low_level_instruction": r.get("low_level_instruction"),
            "actions": r.get("actions") or [],
            "terminal": r.get("terminal"),
            "final_step_override": r.get("final_step_override"),
        })
    return steps


_INSTR_RE = re.compile(r"Instruction: (.*?)\n\nPrevious actions:", re.DOTALL)


def logged_instruction(raw: List[Dict[str, Any]]) -> Optional[str]:
    for r in raw:
        for att in r.get("attempts") or []:
            for m in att.get("request_messages") or []:
                if m.get("role") == "user" and isinstance(m.get("content"), list):
                    for ch in m["content"]:
                        mm = _INSTR_RE.search(ch.get("text") or "") if ch.get("type") == "text" else None
                        if mm:
                            return mm.group(1)
            return None
    return None


# --------------------------------------------------------------------------- rebuild

def _collapse_text(system_msg: Dict[str, Any]) -> str:
    try:
        text = system_msg["content"][0]["text"]
        m = re.search(r"Collapsed screenshots appear as text: (.*)\n", text)
        if m:
            return m.group(1)
    except (KeyError, IndexError, TypeError):
        pass
    return DEFAULT_COLLAPSE_TEXT


def rebuild_qwen_requests(static: Dict[str, Any], instruction: str, steps: List[Dict[str, Any]],
                          strip_history_think: bool = False,
                          with_paths: bool = False) -> Iterator[List[Dict[str, Any]]]:
    cfg = static.get("config") or {}
    history_n = int(cfg.get("history_n") or 100)
    image_max = int(cfg.get("image_max") or 20)
    fold_size = int(cfg.get("fold_size") or 10)
    system = copy.deepcopy(static.get("system_prompt"))
    collapse = _collapse_text(system or {})
    shots: List[Optional[Dict[str, Any]]] = []
    responses: List[str] = []
    actions: List[Any] = []
    folded = 0
    for st in steps:
        shots.append(st.get("obs"))
        total = len(shots)
        folded = update_folding_state(total, folded, image_max, fold_size)
        start_step = max(1, total - history_n)
        instr_prompt = build_instruction_prompt(instruction, previous_actions_text(actions, start_step))
        msgs: List[Dict[str, Any]] = [copy.deepcopy(system)]
        for step_num in range(start_step, total + 1):
            first = step_num == start_step
            if step_num <= folded:
                if first:
                    content = [{"type": "text", "text": instr_prompt}]
                else:
                    content = [{"type": "text", "text": "<tool_response>\n"}, {"type": "text", "text": collapse},
                               {"type": "text", "text": "\n</tool_response>"}]
            else:
                ref = shots[step_num - 1]
                img = img_chunk(ref) if ref else {"type": "text", "text": "[missing screenshot]"}
                if first:
                    content = [img, {"type": "text", "text": instr_prompt}]
                else:
                    content = [{"type": "text", "text": "<tool_response>\n"}, img,
                               {"type": "text", "text": "\n</tool_response>"}]
            msgs.append({"role": "user", "content": content})
            if step_num <= total - 1 and (step_num - 1) < len(responses):
                resp = responses[step_num - 1]
                text = ensure_empty_think_prefix(strip_think(resp) if strip_history_think else resp)
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        yield strip_paths(msgs) if not with_paths else msgs
        responses.append(st.get("returned_to_agent") or "")
        actions.append(st.get("low_level_instruction"))


def verify_qwen(static: Dict[str, Any], instruction: Optional[str], steps: List[Dict[str, Any]],
                raw: List[Dict[str, Any]]) -> Tuple[bool, List[int], Optional[str]]:
    if not static or instruction is None:
        return False, [], "missing static request info or instruction"
    bad: List[int] = []
    detail: Optional[str] = None
    for st, rebuilt, r in zip(steps, rebuild_qwen_requests(static, instruction, steps), raw):
        atts = r.get("attempts") or []
        if not atts:
            bad.append(st["step"])
            detail = detail or f"step {st['step']}: no attempts logged"
            continue
        d = first_diff(jsonable(rebuilt), atts[-1].get("request_messages"))
        if d:
            bad.append(st["step"])
            detail = detail or f"step {st['step']}: {d}"
    return (not bad), bad, detail


# --------------------------------------------------------------------------- target text

def target_text(step: Dict[str, Any], keep_reasoning: bool = False, reasoning_format: str = "field",
                empty_think_prefix: bool = True) -> Tuple[str, Optional[str]]:
    """(assistant text, reasoning_content or None) for the step's target turn.

    Without reasoning: the text QwenAgent returns (`returned_to_agent`, history_reasoning=drop)
    behind the empty think block that the agent also puts in front of every history turn.
    With reasoning: `<think>\\nREASONING\\n</think>\\n\\n` + content (Qwen3.5 thinking format) or,
    for reasoning_format="field", plain content plus a separate reasoning_content."""
    content = step.get("content")
    if content is None:
        content = _THINK_RE.sub("", step.get("returned_to_agent") or "", count=1)
    reasoning = (step.get("reasoning") or "").strip()
    if keep_reasoning and reasoning:
        if reasoning_format == "think_tags":
            return f"<think>\n{reasoning}\n</think>\n\n{content.lstrip()}", None
        return content.lstrip(), reasoning
    return (ensure_empty_think_prefix(content) if empty_think_prefix else content), None


# --------------------------------------------------------------------------- quality

def qwen_action(step: Dict[str, Any]) -> Optional[str]:
    m = _ACTION_RE.search(step.get("content") or step.get("returned_to_agent") or "")
    return m.group(1) if m else None


def qwen_target_kind(step: Dict[str, Any]) -> str:
    a = qwen_action(step)
    if a in ("terminate", "call_user"):
        return "answer"
    if a:
        return "gui"
    return "answer" if step.get("terminal") in ("DONE", "FAIL") else "none"


def qwen_step_flags(st: Dict[str, Any]) -> Dict[str, bool]:
    text = st.get("content") or st.get("returned_to_agent") or ""
    return {"length": st.get("finish_reason") == "length",
            "no_tool_call": "<function=" not in text and st.get("terminal") is None}


def qwen_quality(steps: List[Dict[str, Any]], loop: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    thr = {"repeat": LOOP_REPEAT, "cycle": LOOP_CYCLE, "stuck": LOOP_STUCK}
    thr.update(loop or {})
    flags = [qwen_step_flags(s) for s in steps]
    sigs = [("|".join(map(str, s.get("actions") or [])) or None) for s in steps]
    shas = [((s.get("obs") or {}).get("sha256")) for s in steps]
    best = run = 0
    prev = None
    for sig, sha in zip(sigs, shas):
        key = (sig, sha)
        valid = sig is not None and sha is not None
        run = run + 1 if (valid and key == prev) else (1 if valid else 0)
        best = max(best, run)
        prev = key
    mr, mc = _longest_block(sigs, 1), max(_longest_block(sigs, 2), _longest_block(sigs, 3))
    return {
        "n_no_tool_call_steps": sum(f["no_tool_call"] for f in flags),
        "n_length_steps": sum(f["length"] for f in flags),
        "n_invalid_json_steps": 0, "n_fallback_parser_steps": 0, "n_tool_error_steps": 0,
        "n_parse_error_steps": sum(f["no_tool_call"] or f["length"] for f in flags),
        "n_retry_steps": 0,
        "max_repeat_run": mr, "max_cycle_run": mc, "max_same_obs_action_run": best,
        "loop_detected": bool(mr >= thr["repeat"] or mc >= thr["cycle"] or best >= thr["stuck"]),
        "budget_alert_steps": 0,
    }


# --------------------------------------------------------------------------- image materialisation

def smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 56 * 56,
                 max_pixels: int = 16 * 16 * 4 * 12800, max_long_side: int = 8192) -> Tuple[int, int]:
    """Port of mm_agents/utils/qwen_vl_utils.smart_resize with the arguments process_image uses."""
    if height < 2 or width < 2:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 100, got {height} / {width}")
    if max(height, width) > max_long_side:
        beta = max(height, width) / max_long_side
        height, width = int(height / beta), int(width / beta)
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def process_image_bytes(raw_png: bytes) -> bytes:
    """mm_agents.qwen.images.process_image, returning PNG bytes (PIL imported lazily)."""
    from PIL import Image
    image = Image.open(io.BytesIO(raw_png))
    width, height = image.size
    rh, rw = smart_resize(height, width)
    image = image.resize((rw, rh))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def materialize_ref(ref: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    """For a ref with a `transform` note: write the processed PNG to out_dir/<sha>.png and return a
    new ref pointing at it. `sha_ok` tells whether it equals the sha256 logged at inference time."""
    raw_path = ref["path"]
    with open(raw_path, "rb") as f:
        raw = f.read()
    data = process_image_bytes(raw)
    sha = sha256_bytes(data)
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"{sha}.png")
    if not os.path.exists(dst):
        with open(dst, "wb") as f:
            f.write(data)
    new = {k: v for k, v in ref.items() if k not in ("transform",)}
    new.update({"path": dst, "file": os.path.basename(dst), "sha256": sha,
                "sha_ok": sha == ref.get("sha256"), "materialized_from": ref.get("file")})
    return new
