"""One result dir -> one compact trajectory record (see docs/TRAJ.md for the schema)."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from . import holo as H
from . import qwen35 as Q
from .util import SCHEMA, canon_json, read_json, read_jsonl, sha256_bytes

STATIC_DROP = ("base_url",)  # machine specific (server :8080 vs laptop tunnel :18080) -> would split dedup


def reward_from_task_dir(task_dir: str) -> Tuple[Optional[float], str]:
    """Cheap outcome read (result.txt only). status: ok | incomplete | bad_result.
    bad_result returns reward 0.0 like the runner's own get_result does."""
    p = os.path.join(task_dir, "result.txt")
    try:
        with open(p, encoding="utf-8") as f:
            txt = f.read().strip()
    except OSError:
        return None, "incomplete"
    if not txt:
        return None, "incomplete"  # being written
    try:
        return float(txt), "ok"
    except ValueError:
        return 0.0, "bad_result"


def static_id_of(static: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    clean = {k: v for k, v in (static or {}).items() if k not in STATIC_DROP}
    return sha256_bytes(canon_json(clean).encode("utf-8"))[:16], clean


def path_meta(task_dir: str) -> Dict[str, str]:
    """.../<model>/<domain>/<task_id> -> defaults for model_dir/domain/task_id."""
    p = os.path.abspath(task_dir)
    return {"task_id": os.path.basename(p), "domain": os.path.basename(os.path.dirname(p)),
            "model_dir": os.path.basename(os.path.dirname(os.path.dirname(p)))}


def make_traj_id(run: Optional[str], model_dir: str, domain: str, task_id: str, sample_idx: int) -> str:
    tid = f"{run or 'local'}/{model_dir}/{domain}/{task_id}"
    return tid + (f"/s{sample_idx}" if sample_idx else "")


def _all_refs(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    refs = []
    for st in steps:
        if st.get("obs"):
            refs.append(st["obs"])
        for c in st.get("calls") or []:
            tr = c.get("tool_result")
            if isinstance(tr, list):
                refs.extend(x for x in tr if isinstance(x, dict) and x.get("type") == "image_ref")
    return refs


def load_task_dir(task_dir: str, *, meta: Optional[Dict[str, Any]] = None, success_threshold: float = 1.0,
                  verify: bool = True, keep_reasoning: bool = True,
                  loop: Optional[Dict[str, int]] = None) -> Optional[Dict[str, Any]]:
    """Compact trajectory record for one result dir; None when there is no agent_steps.jsonl.

    `meta` may set: source, split, run, machine, batch, batch_vms, sample_idx, teacher_model,
    task_id, domain, model_dir, instruction, traj_id. In-flight dirs (no result.txt) give
    complete=False and outcome.result=None. The record carries the full static request info
    under `static` (the store dedups it into statics/<static_id>.json)."""
    task_dir = os.path.abspath(task_dir)
    steps_path = os.path.join(task_dir, "agent_steps.jsonl")
    if not os.path.isfile(steps_path):
        return None
    meta = dict(meta or {})
    raw, jstat = read_jsonl(steps_path)
    static = read_json(os.path.join(task_dir, "agent_request_static.json"), {}) or {}
    summary = read_json(os.path.join(task_dir, "summary.json"), {}) or {}
    pm = path_meta(task_dir)
    task_id = meta.get("task_id") or pm["task_id"]
    domain = meta.get("domain") or pm["domain"]
    model_dir = meta.get("model_dir") or pm["model_dir"]
    agent = static.get("agent") or ("qwen35" if raw and "low_level_instruction" in raw[0] else "holo")

    if agent == "qwen35":
        steps = Q.extract_qwen_steps(raw, task_dir)
        logged_instr = Q.logged_instruction(raw)
    else:
        steps = H.extract_holo_steps(raw, task_dir)
        logged_instr = H.logged_instruction(raw)
    if not keep_reasoning:
        for s in steps:
            s["reasoning"] = None
    instruction = summary.get("instruction") or logged_instr or meta.get("instruction")

    result, rstatus = reward_from_task_dir(task_dir)
    complete = rstatus in ("ok", "bad_result")

    if verify and static:
        if agent == "qwen35":
            ok, bad, detail = Q.verify_qwen(static, instruction, steps, raw)
        else:
            ok, bad, detail = H.verify_holo(static, instruction, steps, raw)
    else:
        ok, bad, detail = False, [], ("verification skipped" if not verify else "no agent_request_static.json")
    quality = (Q.qwen_quality if agent == "qwen35" else H.holo_quality)(steps, loop)
    term = H.holo_terminal(steps)
    sid, static_clean = static_id_of(static)
    sample_idx = int(meta.get("sample_idx") or 0)
    cfg = static.get("config") or {}
    max_steps = summary.get("max_steps") or cfg.get("max_steps")
    n_steps = len(steps)
    hit_limit = bool(term["final_step_override"] or (complete and max_steps and n_steps >= max_steps
                                                     and term["terminal"] is None))
    refs = _all_refs(steps)
    traj_err = None
    tj = os.path.join(task_dir, "traj.jsonl")
    if os.path.isfile(tj):
        rows, _ = read_jsonl(tj)
        errs = [r["Error"] for r in rows if isinstance(r, dict) and "Error" in r]
        traj_err = errs[-1] if errs else None

    teacher = meta.get("teacher_model") or static.get("model") or cfg.get("model") or model_dir
    rec: Dict[str, Any] = {
        "schema": SCHEMA,
        "traj_id": meta.get("traj_id") or make_traj_id(meta.get("run"), model_dir, domain, task_id, sample_idx),
        "task_id": task_id, "domain": domain, "instruction": instruction,
        "agent": agent, "teacher_model": teacher, "model_dir": model_dir,
        "source": meta.get("source"), "split": meta.get("split"),
        "run": meta.get("run"), "machine": meta.get("machine"), "batch": meta.get("batch"),
        "batch_vms": meta.get("batch_vms"), "sample_idx": sample_idx,
        "task_dir": task_dir, "complete": complete,
        "outcome": {
            "result": result, "result_status": rstatus,
            "success": bool(complete and result is not None and result >= success_threshold),
            "success_threshold": success_threshold,
            "terminal": term["terminal"], "terminal_by_model": term["terminal_by_model"],
            "final_step_override": term["final_step_override"], "hit_step_limit": hit_limit,
            "n_steps": n_steps, "n_actions": sum(len(s.get("actions") or []) for s in steps),
            "max_steps": max_steps, "infeasible_task": bool(summary.get("infeasible_task")),
        },
        "tokens": H.tokens_total(raw),
        "quality": quality,
        "format_verified": bool(ok), "format_mismatch_steps": bad, "format_detail": detail,
        "images": {"n_refs": len(refs), "n_missing": sum(1 for r in refs if r.get("path") and not os.path.exists(r["path"]))},
        "log": {"corrupt_lines": jstat["corrupt"], "truncated_tail": bool(jstat["truncated_tail"]),
                "traj_error": traj_err},
        "static_id": sid,
        "static": static_clean,
        "steps": steps,
    }
    return rec


# --------------------------------------------------------------------------- legacy (EvoCUA) dirs

def load_legacy_task_dir(task_dir: str, *, meta: Optional[Dict[str, Any]] = None,
                         success_threshold: float = 1.0) -> Optional[Dict[str, Any]]:
    """Outcome-only record for runs of the older runners (traj.jsonl + result.txt, no agent_steps).
    No steps, no verification: usable for scoring/stats, not for SFT."""
    task_dir = os.path.abspath(task_dir)
    tj = os.path.join(task_dir, "traj.jsonl")
    result, rstatus = reward_from_task_dir(task_dir)
    if not os.path.isfile(tj) and result is None:
        return None
    meta = dict(meta or {})
    pm = path_meta(task_dir)
    task_id = meta.get("task_id") or pm["task_id"]
    domain = meta.get("domain") or pm["domain"]
    model_dir = meta.get("model_dir") or pm["model_dir"]
    rows, _ = read_jsonl(tj) if os.path.isfile(tj) else ([], {})
    step_nums = {r.get("step_num") for r in rows if isinstance(r, dict) and "step_num" in r}
    complete = rstatus in ("ok", "bad_result")
    sample_idx = int(meta.get("sample_idx") or 0)
    last = next((r for r in reversed(rows) if isinstance(r, dict) and r.get("action") in ("DONE", "FAIL")), {})
    return {
        "schema": SCHEMA,
        "traj_id": meta.get("traj_id") or make_traj_id(meta.get("run"), model_dir, domain, task_id, sample_idx),
        "task_id": task_id, "domain": domain, "instruction": meta.get("instruction"),
        "agent": "legacy", "teacher_model": meta.get("teacher_model") or model_dir, "model_dir": model_dir,
        "source": meta.get("source"), "split": meta.get("split"), "run": meta.get("run"),
        "machine": meta.get("machine"), "batch": meta.get("batch"), "batch_vms": meta.get("batch_vms"),
        "sample_idx": sample_idx, "task_dir": task_dir, "complete": complete,
        "outcome": {"result": result, "result_status": rstatus,
                    "success": bool(complete and result is not None and result >= success_threshold),
                    "success_threshold": success_threshold, "terminal": last.get("action"),
                    "terminal_by_model": last.get("action"), "final_step_override": False,
                    "hit_step_limit": False, "n_steps": len(step_nums), "n_actions": len(step_nums),
                    "max_steps": None, "infeasible_task": False},
        "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "model_calls": 0},
        "quality": {"n_parse_error_steps": 0, "n_tool_error_steps": 0, "n_no_tool_call_steps": 0,
                    "n_length_steps": 0, "n_invalid_json_steps": 0, "n_fallback_parser_steps": 0,
                    "n_retry_steps": 0, "max_repeat_run": 0, "max_cycle_run": 0, "max_same_obs_action_run": 0,
                    "loop_detected": False, "budget_alert_steps": 0},
        "format_verified": False, "format_mismatch_steps": [], "format_detail": "legacy dir: no agent_steps.jsonl",
        "images": {"n_refs": 0, "n_missing": 0},
        "log": {"corrupt_lines": 0, "truncated_tail": False, "traj_error": None},
        "static_id": None, "static": None, "steps": [],
    }
