"""P3 mixed-policy (handoff) trajectories -> teacher-only SFT samples (2026-12-07, NEW module; the rest of
cua22_traj is unchanged).

A handoff episode dir is a normal Holo result dir (load_task_dir / ingest / sft-holo all work on it unchanged) plus:
  * agent_steps.jsonl records carry `actor` ("student"|"teacher"), `actor_model`, `handoff_k`;
  * handoff.json (k, k_mode, handoff_step, actors, source_task_id, ...); agent_request_static.json has a `handoff` block
    and the TEACHER as `model` (so `teacher_model` of the record is the teacher).
The existing extractor drops unknown record fields, so `annotate()` re-attaches `actor` to each compact step from
agent_steps.jsonl (task_dir) and puts the handoff block on the record.

Training rule (P3 design): only TEACHER steps are targets; the student prefix appears only as context (history) of
the teacher's samples, so it gets no loss. Since one SFT sample = one target step, "masking the student prefix" =
emitting no sample for student steps. The trainer can also check meta.actor == "teacher".

Selection (`select_handoff`): checker success (result >= threshold), format verified, and the quality rules of the
default filter applied to the TEACHER steps only (0 parse errors, no loop, no final-step override); the student part
may contain loops/errors (that is why the teacher took over).

  python -m cua22_traj.handoff sft --from RUN_OR_RESULTS_DIR --out samples.jsonl [--keep-reasoning]
         [--arguments-format dict] [--image-url-mode path|file|data] [--all] [--allow-teacher-loops]
  python -m cua22_traj.handoff list --from DIR          # one line per episode: kept/why, k, steps by actor
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from . import holo as H
from .loader import load_task_dir
from .sft import Stats, iter_sft_holo


def read_actors(task_dir: str) -> List[Optional[str]]:
    out: List[Optional[str]] = []
    p = os.path.join(task_dir, "agent_steps.jsonl")
    if not os.path.isfile(p):
        return out
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line).get("actor"))
        except json.JSONDecodeError:
            break
    return out


def is_handoff_dir(task_dir: str) -> bool:
    return os.path.isfile(os.path.join(task_dir, "handoff.json"))


def annotate(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Attach step['actor'] and rec['handoff'] (in place; returns rec). Non-handoff records are left alone."""
    td = rec.get("task_dir")
    if not td or not is_handoff_dir(td):
        return rec
    actors = read_actors(td)
    for i, st in enumerate(rec.get("steps") or []):
        st["actor"] = actors[i] if i < len(actors) else None
    ho = json.load(open(os.path.join(td, "handoff.json")))
    rec["handoff"] = {k: ho.get(k) for k in ("k", "k_mode", "handoff_step", "n_student_steps", "n_teacher_steps",
                                             "source_task_id", "episode_id", "T", "loop", "tag", "source", "split",
                                             "discarded_student_answers")}
    rec["handoff"]["student_model"] = (ho.get("student") or {}).get("model")
    rec["handoff"]["teacher_model"] = (ho.get("teacher") or {}).get("model")
    if rec["handoff"]["teacher_model"]:
        rec["teacher_model"] = rec["handoff"]["teacher_model"]
    if ho.get("source_task_id"):
        rec["source_task_id"] = ho["source_task_id"]
    if not rec.get("split") and ho.get("split"):
        rec["split"] = ho["split"]
    if not rec.get("source") and ho.get("source"):
        rec["source"] = ho["source"]
    return rec


def teacher_steps(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [s for s in rec.get("steps") or [] if s.get("actor") == "teacher"]


def drop_reason(rec: Dict[str, Any], *, success_only: bool = True, allow_unverified: bool = False,
                max_teacher_parse_errors: int = 0, allow_teacher_loops: bool = False,
                allow_override: bool = False, min_teacher_steps: int = 1) -> Optional[str]:
    if "handoff" not in rec:
        return "not_handoff"
    if not rec.get("complete"):
        return "incomplete"
    out = rec.get("outcome") or {}
    if success_only and not out.get("success"):
        return "not_success"
    if not rec.get("format_verified") and not allow_unverified:
        return "unverified"
    ts = teacher_steps(rec)
    if len(ts) < min_teacher_steps:
        return "no_teacher_steps"
    q = H.holo_quality(ts)
    if max_teacher_parse_errors >= 0 and q["n_parse_error_steps"] > max_teacher_parse_errors:
        return "teacher_parse_errors"
    if q["loop_detected"] and not allow_teacher_loops:
        return "teacher_loop"
    if out.get("final_step_override") and not allow_override:
        return "final_step_override"
    return None


def select_handoff(records: Iterable[Dict[str, Any]], **kw) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    kept, why = [], {}
    for rec in records:
        annotate(rec)
        r = drop_reason(rec, **kw)
        if r:
            why[r] = why.get(r, 0) + 1
        else:
            kept.append(rec)
    return kept, why


def iter_sft_holo_handoff(records: Iterable[Dict[str, Any]], stats: Optional[Stats] = None,
                          **options) -> Iterator[Dict[str, Any]]:
    """iter_sft_holo on annotated handoff records, keeping only samples whose TARGET is a teacher step.
    Options as iter_sft_holo (the record-level filter there is the format check only: select first)."""
    stats = stats if stats is not None else Stats()
    per_traj_norm = bool(options.pop("per_traj_normalize", False))
    for rec in records:
        annotate(rec)
        actor_by_step = {st.get("step"): st.get("actor") for st in rec.get("steps") or []}
        keep = []
        for s in iter_sft_holo([rec], stats, **options):
            a = actor_by_step.get(s["meta"]["step"])
            if a != "teacher":
                stats.bump("step_dropped_student_prefix" if a == "student" else "step_dropped_no_actor")
                continue
            s["meta"]["actor"] = "teacher"
            ho = rec.get("handoff") or {}
            s["meta"]["handoff_k"] = ho.get("k")
            s["meta"]["handoff_k_mode"] = ho.get("k_mode")
            s["meta"]["source_task_id"] = ho.get("source_task_id")
            s["meta"]["n_student_prefix_steps"] = ho.get("n_student_steps")
            keep.append(s)
        if per_traj_norm and keep:
            tot = sum(s["weight"] for s in keep) or 1.0
            for s in keep:
                s["weight"] = s["weight"] / tot
        stats.bump("handoff_samples", len(keep))
        for s in keep:
            yield s


def episode_dirs(root: str) -> List[str]:
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", "handoff.json"), recursive=True))


def load_episodes(root: str) -> List[Dict[str, Any]]:
    out = []
    for d in episode_dirs(root):
        rec = load_task_dir(d)
        if rec is not None:
            out.append(annotate(rec))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cua22_traj.handoff")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sft", "list"):
        p = sub.add_parser(name)
        p.add_argument("--from", dest="src", required=True, help="run dir / results root / episode dir")
        p.add_argument("--all", action="store_true", help="no success filter")
        p.add_argument("--allow-teacher-loops", action="store_true")
        p.add_argument("--allow-unverified", action="store_true")
        p.add_argument("--max-teacher-parse-errors", type=int, default=0)
        if name == "sft":
            p.add_argument("--out", required=True)
            p.add_argument("--keep-reasoning", action="store_true")
            p.add_argument("--reasoning-format", default="field")
            p.add_argument("--arguments-format", default="json_string")
            p.add_argument("--image-format", default="image_url")
            p.add_argument("--image-url-mode", default="path")
    a = ap.parse_args(argv)
    recs = load_episodes(a.src)
    kw = dict(success_only=not a.all, allow_unverified=a.allow_unverified,
              max_teacher_parse_errors=a.max_teacher_parse_errors, allow_teacher_loops=a.allow_teacher_loops)
    if a.cmd == "list":
        for rec in recs:
            r = drop_reason(rec, **kw)
            ho = rec.get("handoff") or {}
            print(f"{'KEEP' if not r else 'drop:' + r:24s} {rec['traj_id']} k={ho.get('k')} mode={ho.get('k_mode')} "
                  f"student={ho.get('n_student_steps')} teacher={ho.get('n_teacher_steps')} "
                  f"result={(rec.get('outcome') or {}).get('result')}")
        return 0
    kept, why = select_handoff(recs, **kw)
    st = Stats()
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for s in iter_sft_holo_handoff(kept, st, keep_reasoning=a.keep_reasoning, reasoning_format=a.reasoning_format,
                                       arguments_format=a.arguments_format, image_format=a.image_format,
                                       image_url_mode=a.image_url_mode, allow_unverified=a.allow_unverified):
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"episodes": len(recs), "kept": len(kept), "dropped": why, "samples": n, "stats": dict(st)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
