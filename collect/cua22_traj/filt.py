"""Rejection-sampling filter over trajectory records (API + CLI helpers)."""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .holo import LOOP_CYCLE, LOOP_REPEAT, LOOP_STUCK
from .store import Store


@dataclass
class FilterOptions:
    success_only: bool = True                 # keep only runs with result >= success_threshold
    success_threshold: Optional[float] = None  # None = trust the stored outcome.success
    min_steps: Optional[int] = None
    max_steps: Optional[int] = None           # cap on model steps (n_steps)
    max_parse_errors: Optional[int] = 0       # steps with no tool call / length cut / invalid JSON / fallback parse
    max_tool_errors: Optional[int] = None     # steps where a tool call errored or was skipped (None = unlimited)
    drop_loops: bool = True
    loop_repeat: int = LOOP_REPEAT            # same (tool,args) this many steps in a row
    loop_cycle: int = LOOP_CYCLE              # period-2/3 cycle covering this many steps
    loop_stuck: int = LOOP_STUCK              # same screenshot + same action this many steps in a row
    drop_final_override: bool = True          # runs cut by the step limit (final-step FAIL override)
    require_verified: bool = True             # format_verified (rebuild == logged requests)
    require_answer: bool = False              # the model itself ended with answer/terminate
    infeasible: str = "keep"                  # keep | drop | only  (OSWorld infeasible tasks)
    domains: Optional[List[str]] = None
    exclude_domains: Optional[List[str]] = None
    sources: Optional[List[str]] = None
    splits: Optional[List[str]] = None
    agents: Optional[List[str]] = None
    teacher_models: Optional[List[str]] = None
    dedupe_per_task: Optional[int] = None     # keep the best K per (source, domain, task_id): fewest steps, then tokens
    max_per_domain: Optional[int] = None      # cap per domain, round-robin over tasks (best-ranked first)
    seed: int = 0

    @classmethod
    def from_kwargs(cls, **kw) -> "FilterOptions":
        names = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(kw) - names
        if unknown:
            raise TypeError(f"unknown filter option(s): {sorted(unknown)}")
        return cls(**kw)


def drop_reason(rec: Dict[str, Any], o: FilterOptions) -> Optional[str]:
    out = rec.get("outcome") or {}
    q = rec.get("quality") or {}
    if not rec.get("complete"):
        return "incomplete"
    if o.success_only:
        if o.success_threshold is not None:
            ok = out.get("result") is not None and out["result"] >= o.success_threshold
        else:
            ok = bool(out.get("success"))
        if not ok:
            return "not_success"
    if o.require_verified and not rec.get("format_verified"):
        return "unverified"
    n = out.get("n_steps") or 0
    if o.min_steps is not None and n < o.min_steps:
        return "too_short"
    if o.max_steps is not None and n > o.max_steps:
        return "too_long"
    if o.max_parse_errors is not None and (q.get("n_parse_error_steps") or 0) > o.max_parse_errors:
        return "parse_errors"
    if o.max_tool_errors is not None and (q.get("n_tool_error_steps") or 0) > o.max_tool_errors:
        return "tool_errors"
    if o.drop_loops and ((q.get("max_repeat_run") or 0) >= o.loop_repeat or (q.get("max_cycle_run") or 0) >= o.loop_cycle
                         or (q.get("max_same_obs_action_run") or 0) >= o.loop_stuck):
        return "loop"
    if o.drop_final_override and (out.get("final_step_override") or out.get("hit_step_limit")):
        return "final_override"
    if o.require_answer and not out.get("terminal_by_model"):
        return "no_answer"
    inf = bool(out.get("infeasible_task"))
    if (o.infeasible == "drop" and inf) or (o.infeasible == "only" and not inf):
        return "infeasible_excluded"
    for val, allowed, name in ((rec.get("domain"), o.domains, "domain"), (rec.get("source"), o.sources, "source"),
                               (rec.get("split"), o.splits, "split"), (rec.get("agent"), o.agents, "agent"),
                               (rec.get("teacher_model"), o.teacher_models, "teacher_model")):
        if allowed is not None and val not in allowed:
            return name
    if o.exclude_domains and rec.get("domain") in o.exclude_domains:
        return "domain"
    return None


def _rank_key(rec: Dict[str, Any]) -> Tuple:
    out, tok = rec.get("outcome") or {}, rec.get("tokens") or {}
    return (out.get("n_steps") or 0, tok.get("completion_tokens") or 0, rec["traj_id"])


def _h(seed: int, s: str) -> int:
    return int(hashlib.sha256(f"{seed}:{s}".encode()).hexdigest()[:12], 16)


def select_records(records: Iterable[Dict[str, Any]], options: Optional[FilterOptions] = None, **kw
                   ) -> Tuple[List[Dict[str, Any]], Counter]:
    """Apply the rejection-sampling rules. Returns (kept records, Counter of drop reasons).
    Works on full records or headers (records without `steps`)."""
    o = options or FilterOptions.from_kwargs(**kw)
    reasons: Counter = Counter()
    kept: List[Dict[str, Any]] = []
    for rec in records:
        r = drop_reason(rec, o)
        if r:
            reasons[r] += 1
        else:
            kept.append(rec)
    # best-K per task
    by_task: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    for rec in kept:
        by_task[(rec.get("source"), rec.get("domain"), rec.get("task_id"))].append(rec)
    rank: Dict[str, int] = {}
    for key, grp in by_task.items():
        for i, rec in enumerate(sorted(grp, key=_rank_key)):
            rank[rec["traj_id"]] = i
    if o.dedupe_per_task is not None:
        new = []
        for rec in kept:
            if rank[rec["traj_id"]] < o.dedupe_per_task:
                new.append(rec)
            else:
                reasons["dedupe"] += 1
        kept = new
    if o.max_per_domain is not None:
        by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in kept:
            by_dom[rec.get("domain")].append(rec)
        keep_ids = set()
        for dom, grp in by_dom.items():
            grp.sort(key=lambda r: (rank[r["traj_id"]], _h(o.seed, r["traj_id"])))
            keep_ids.update(r["traj_id"] for r in grp[:o.max_per_domain])
        reasons["domain_cap"] += sum(1 for r in kept if r["traj_id"] not in keep_ids)
        kept = [r for r in kept if r["traj_id"] in keep_ids]
    return kept, reasons


def header(rec: Dict[str, Any]) -> Dict[str, Any]:
    h = {k: v for k, v in rec.items() if k != "steps"}
    return h


def filter_store(store_dir: str, out_path: str, **options) -> Dict[str, Any]:
    """Filter a store. out_path: `*.txt` (traj_ids, one per line), `*.json` (ids + reasons + options), or a
    directory path (a new store holding only the kept records; image paths then point into the source store)."""
    o = FilterOptions.from_kwargs(**options)
    store = Store(store_dir)
    heads = [header(r) for r in store.iter_records(resolve_static=False, resolve_paths=False)]
    kept, reasons = select_records(heads, o)
    ids = [r["traj_id"] for r in kept]
    stats = {"n_in": len(heads), "n_kept": len(ids), "dropped": dict(reasons), "options": asdict(o)}
    if out_path.endswith(".txt"):
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(ids) + ("\n" if ids else ""))
    elif out_path.endswith(".json"):
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"ids": ids, **stats}, f, indent=1)
    else:
        out = Store(out_path, create=True)
        keep = set(ids)
        recs, hashes = [], {}
        idx = store.index()
        for rec in store.iter_records(resolve_static=False, resolve_paths=True):  # abs paths into the source store
            if rec["traj_id"] in keep:
                sid = rec.get("static_id")
                if sid and store.get_static(sid):
                    out.put_static(sid, store.get_static(sid))
                recs.append(rec)
                hashes[rec["traj_id"]] = idx.get(rec["traj_id"], {}).get("hash", "")
        out.write_records(recs, hashes)
    return stats


def load_ids(path: str) -> List[str]:
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            return json.load(f)["ids"]
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]
