"""Holo agent logs -> compact steps; deterministic rebuild of the inference requests; quality stats.

The runner (mm_agents/holo/agent.py, trace.py) logs for every model call the FULL request
message list (images replaced by image_ref chunks). Storing that per step is quadratic, so the
store keeps only the per-step turn data and `rebuild_holo_requests` reconstructs each request
exactly like HoloAgent.predict builds it:

    messages = [system, user(instruction)]
    per step:  + user [<observation>\\n, image, \\n</observation>]
               + user "<system_alert>..."   (only on a budget-alert last step)
               trim_to_last_n_images(max_images)      # older images -> text "[screenshot evicted]"
               -> request
               + assistant {content, tool_calls?}     # parsed output only, never the reasoning
               + tool messages (one per executed call, in dispatch order)

`verify_holo` compares the rebuild with the logged request of every step; ingest records the
result as `format_verified` so a converter that drifted from the runner is caught.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .util import first_diff, jsonable, strip_paths

OBS_OPEN = "<observation>\n"
OBS_CLOSE = "\n</observation>"
EVICTED_TEXT = "[screenshot evicted]"
ALERT_TEXT = ("<system_alert>\nMAXIMUM BUDGET REACHED. This is your final turn: call `answer` now and "
              "nothing else.\n</system_alert>")
GUI_NON_ACTION_TOOLS = ("update_plan", "zoom_desktop")
IMG_KEYS = ("file", "sha256", "transform", "mime")

# loop-detection defaults (the raw run lengths are stored, so the filter can re-threshold)
LOOP_REPEAT = 4   # same (tool, args) signature this many steps in a row
LOOP_CYCLE = 6    # period-2/3 cycle covering this many steps
LOOP_STUCK = 3    # same screenshot AND same action this many steps in a row


# --------------------------------------------------------------------------- refs

def compact_ref(chunk: Dict[str, Any], task_dir: Optional[str]) -> Dict[str, Any]:
    """image_ref chunk of the log -> compact ref {type, file, sha256, [transform], [mime], path}."""
    ref: Dict[str, Any] = {"type": "image_ref"}
    for k in IMG_KEYS:
        if k in chunk:
            ref[k] = chunk[k]
    if task_dir and "file" in ref:
        import os
        ref["path"] = os.path.join(task_dir, ref["file"])
    return ref


def img_chunk(ref: Dict[str, Any], default_mime: bool = True) -> Dict[str, Any]:
    """compact ref -> the image chunk as it appears in a logged request (keeps `path` if present)."""
    c = {"type": "image_ref"}
    for k in IMG_KEYS:
        if k in ref:
            c[k] = ref[k]
    if default_mime and "mime" not in c and "file" in c:
        c["mime"] = "image/png"  # trace.messages_for_log adds the mime to request refs only
    if "path" in ref:
        c["path"] = ref["path"]
    return c


def find_obs_chunk(request_messages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The image chunk of the newest `<observation>` user message of a logged request."""
    for m in reversed(request_messages):
        c = m.get("content")
        if m.get("role") == "user" and isinstance(c, list) and c and c[0].get("text") == OBS_OPEN:
            for ch in c:
                if ch.get("type") == "image_ref":
                    return ch
            return None
    return None


def _usage(u: Optional[Dict[str, Any]]) -> Dict[str, int]:
    u = u or {}
    det = u.get("prompt_tokens_details") or {}
    return {"prompt_tokens": u.get("prompt_tokens") or 0, "completion_tokens": u.get("completion_tokens") or 0,
            "cached_tokens": det.get("cached_tokens") or 0}


def tokens_total(raw: List[Dict[str, Any]]) -> Dict[str, int]:
    """Sum over every model attempt (same accounting as lib_run_single_cua22._usage_totals)."""
    tot = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "model_calls": 0}
    for r in raw:
        for att in r.get("attempts", []):
            u = _usage((att.get("response") or {}).get("usage"))
            tot["model_calls"] += 1
            for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                tot[k] += u[k]
    return tot


# --------------------------------------------------------------------------- extraction

def _call_item(it: Dict[str, Any], task_dir: Optional[str]) -> Dict[str, Any]:
    out = {"tool_call_id": it.get("tool_call_id"), "name": it.get("name"), "status": it.get("status"),
           "raw_arguments": it.get("raw_arguments")}
    if "tool_result" in it:
        tr = it["tool_result"]
        if isinstance(tr, list):
            tr = [compact_ref(c, task_dir) if isinstance(c, dict) and c.get("type") == "image_ref" else c
                  for c in tr]
        out["tool_result"] = tr
    for k in ("terminal", "pyautogui", "zoom_box"):
        if k in it:
            out[k] = it[k]
    return out


def extract_holo_steps(raw: List[Dict[str, Any]], task_dir: Optional[str]) -> List[Dict[str, Any]]:
    steps = []
    for r in raw:
        atts = r.get("attempts") or []
        last = atts[-1] if atts else {}
        obs_chunk = find_obs_chunk(last.get("request_messages") or [])
        steps.append({
            "step": r.get("step"),
            "time": r.get("time"),
            "screen_size": r.get("screen_size"),
            "is_last_step": bool(r.get("is_last_step")),
            "budget_alert": bool(r.get("budget_alert_sent")),
            "images_evicted": r.get("images_evicted_this_step", 0),
            "n_attempts": len(atts),
            "obs": compact_ref(obs_chunk, task_dir) if obs_chunk else None,
            "content": r.get("content"),
            "tool_calls": r.get("tool_calls") or [],
            "reasoning": r.get("reasoning"),
            "finish_reason": r.get("finish_reason"),
            "usage": _usage(r.get("usage")),
            "latency_s": last.get("latency_s"),
            "parse_notes": r.get("parse_notes") or [],
            "calls": [_call_item(it, task_dir) for it in r.get("executed") or []],
            "actions": r.get("actions") or [],
            "terminal": r.get("terminal"),
            "final_step_override": r.get("final_step_override"),
        })
    return steps


def logged_instruction(raw: List[Dict[str, Any]]) -> Optional[str]:
    for r in raw:
        for att in r.get("attempts") or []:
            msgs = att.get("request_messages") or []
            if len(msgs) > 1 and msgs[1].get("role") == "user" and isinstance(msgs[1].get("content"), str):
                return msgs[1]["content"]
    return None


# --------------------------------------------------------------------------- rebuild

def trim_to_last_n_images(messages: List[Dict[str, Any]], n: int = 3, include_tool_messages: bool = True) -> int:
    """HoloAgent's trim (prompts.trim_to_last_n_images) applied to image_ref chunks: user AND tool
    messages count; every image older than the newest n becomes the text chunk `[screenshot evicted]`."""
    seen = evicted = 0
    roles = ("user", "tool") if include_tool_messages else ("user",)
    for msg in reversed(messages):
        if msg["role"] not in roles or not isinstance(msg.get("content"), list):
            continue
        for chunk in msg["content"]:
            if chunk.get("type") not in ("image_ref", "image_url", "image"):
                continue
            seen += 1
            if seen > n:
                chunk.clear()
                chunk.update({"type": "text", "text": EVICTED_TEXT})
                evicted += 1
    return evicted


def obs_message(ref: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    mid = img_chunk(ref) if ref else {"type": "text", "text": EVICTED_TEXT}
    return {"role": "user", "content": [{"type": "text", "text": OBS_OPEN}, mid,
                                         {"type": "text", "text": OBS_CLOSE}]}


def assistant_message(step: Dict[str, Any]) -> Dict[str, Any]:
    """The assistant message HoloAgent appends to its history: parsed output only (no reasoning)."""
    m: Dict[str, Any] = {"role": "assistant", "content": step.get("content")}
    if step.get("tool_calls"):
        m["tool_calls"] = copy.deepcopy(step["tool_calls"])
    elif m["content"] is None:
        m["content"] = ""
    return m


def _tool_content(tr: Any) -> Any:
    if isinstance(tr, list):
        return [img_chunk(c) if isinstance(c, dict) and c.get("type") == "image_ref" else copy.deepcopy(c)
                for c in tr]
    return tr


def tool_messages(step: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Tool messages in _dispatch order: one per call that produced a result (answer / calls after
    an answer produce none)."""
    out = []
    for it in step.get("calls") or []:
        if it.get("status") in ("ok", "error", "skipped") and "tool_result" in it:
            out.append({"role": "tool", "tool_call_id": it["tool_call_id"], "content": _tool_content(it["tool_result"])})
    return out


def rebuild_holo_requests(static: Dict[str, Any], instruction: str, steps: List[Dict[str, Any]],
                          with_paths: bool = False) -> Iterator[List[Dict[str, Any]]]:
    """Yield, per step, the exact message list the model was asked to continue.
    with_paths=False gives chunks identical to the logged ones; True keeps the file `path` on refs."""
    max_images = (static.get("config") or {}).get("max_images", 3)
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": static.get("system_prompt")},
                                  {"role": "user", "content": instruction}]
    for st in steps:
        msgs.append(obs_message(st.get("obs")))
        if st.get("budget_alert"):
            msgs.append({"role": "user", "content": ALERT_TEXT})
        trim_to_last_n_images(msgs, max_images)
        yield strip_paths(msgs) if not with_paths else copy.deepcopy(msgs)
        msgs.append(assistant_message(st))
        msgs.extend(tool_messages(st))


def verify_holo(static: Dict[str, Any], instruction: Optional[str], steps: List[Dict[str, Any]],
                raw: List[Dict[str, Any]]) -> Tuple[bool, List[int], Optional[str]]:
    """Compare the rebuild with attempts[-1].request_messages of every logged step."""
    if not static or instruction is None:
        return False, [], "missing static request info or instruction"
    bad: List[int] = []
    detail: Optional[str] = None
    for st, rebuilt, r in zip(steps, rebuild_holo_requests(static, instruction, steps), raw):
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


# --------------------------------------------------------------------------- quality

def action_signature(step: Dict[str, Any]) -> Optional[str]:
    """Canonical text of what the step did (None when it made no tool call)."""
    parts = []
    for c in step.get("calls") or []:
        if c.get("name") == "update_plan":
            continue
        parts.append(f"{c.get('name')}:{c.get('raw_arguments')}")
    if not parts:
        return None
    return "|".join(parts)


def _longest_block(sigs: List[Optional[str]], period: int) -> int:
    """Longest block of consecutive steps where sig[i] == sig[i - period] (block length incl. the
    first `period` steps); 0/1 if there is none. Steps without a signature never extend a block."""
    best = 1 if sigs else 0
    run = 0
    for i in range(period, len(sigs)):
        if sigs[i] is not None and sigs[i] == sigs[i - period]:
            run += 1
            best = max(best, run + period)
        else:
            run = 0
    return best


def holo_step_flags(st: Dict[str, Any]) -> Dict[str, bool]:
    calls = st.get("calls") or []
    notes = " ".join(st.get("parse_notes") or [])
    invalid_json = False
    for c in calls:
        if c.get("status") == "error":
            raw = c.get("raw_arguments")
            tr = c.get("tool_result")
            if isinstance(tr, str) and "not valid JSON" in tr:
                invalid_json = True
            elif isinstance(raw, str):
                try:
                    json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    invalid_json = True
    return {
        "no_tool_call": not st.get("tool_calls"),
        "length": st.get("finish_reason") == "length",
        "invalid_json": invalid_json,
        "fallback_parser": "fallback" in notes,
        "tool_error": any(c.get("status") in ("error", "skipped") for c in calls),
    }


def holo_quality(steps: List[Dict[str, Any]], loop: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    thr = {"repeat": LOOP_REPEAT, "cycle": LOOP_CYCLE, "stuck": LOOP_STUCK}
    thr.update(loop or {})
    flags = [holo_step_flags(s) for s in steps]
    sigs = [action_signature(s) for s in steps]
    obs_sha = [((s.get("obs") or {}).get("sha256")) for s in steps]
    # same screenshot AND same action
    stuck = best = 0
    prev = None
    for sig, sha in zip(sigs, obs_sha):
        key = (sig, sha)
        if sig is not None and sha is not None and key == prev:
            stuck += 1
        else:
            stuck = 1 if sig is not None and sha is not None else 0
        best = max(best, stuck)
        prev = key
    max_repeat = _longest_block(sigs, 1)
    max_cycle = max(_longest_block(sigs, 2), _longest_block(sigs, 3))
    q = {
        "n_no_tool_call_steps": sum(f["no_tool_call"] for f in flags),
        "n_length_steps": sum(f["length"] for f in flags),
        "n_invalid_json_steps": sum(f["invalid_json"] for f in flags),
        "n_fallback_parser_steps": sum(f["fallback_parser"] for f in flags),
        "n_tool_error_steps": sum(f["tool_error"] for f in flags),
        "n_parse_error_steps": sum(f["no_tool_call"] or f["length"] or f["invalid_json"] or f["fallback_parser"]
                                   for f in flags),
        "n_retry_steps": sum(1 for s in steps if (s.get("n_attempts") or 1) > 1),
        "max_repeat_run": max_repeat,
        "max_cycle_run": max_cycle,
        "max_same_obs_action_run": best,
        "loop_detected": bool(max_repeat >= thr["repeat"] or max_cycle >= thr["cycle"] or best >= thr["stuck"]),
        "budget_alert_steps": sum(1 for s in steps if s.get("budget_alert")),
    }
    return q


def holo_terminal(steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    last = steps[-1] if steps else {}
    override = any(s.get("final_step_override") for s in steps)
    return {"terminal": last.get("terminal"), "final_step_override": override,
            "terminal_by_model": None if override else last.get("terminal")}


def holo_target_kind(st: Dict[str, Any]) -> str:
    names = [c.get("name") for c in st.get("calls") or []] or [
        (tc.get("function") or {}).get("name") for tc in st.get("tool_calls") or []]
    if not names:
        return "none"
    if "answer" in names:
        return "answer"
    gui = [n for n in names if n not in GUI_NON_ACTION_TOOLS]
    if gui:
        return "gui"
    if "zoom_desktop" in names:
        return "zoom"
    return "plan"
