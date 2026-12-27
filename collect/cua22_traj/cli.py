"""python -m cua22_traj {ingest,filter,sft-holo,sft-qwen35,stats}"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

from .filt import FilterOptions, filter_store, header, load_ids, select_records
from .holo import LOOP_CYCLE, LOOP_REPEAT, LOOP_STUCK
from .sft import SFTOptions, Stats, iter_sft_holo, iter_sft_qwen35
from .store import Store, ingest


def _csv(s: Optional[str]) -> Optional[List[str]]:
    return [x for x in s.split(",") if x] if s else None


def add_filter_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("rejection-sampling filter")
    g.add_argument("--no-success-only", dest="success_only", action="store_false", help="keep failed runs too")
    g.add_argument("--success-threshold", type=float, default=None, help="result >= T (default: stored outcome.success)")
    g.add_argument("--min-steps", type=int)
    g.add_argument("--max-steps", type=int, help="drop runs with more model steps than this")
    g.add_argument("--max-parse-errors", type=int, default=0,
                   help="steps with no tool call / length cut / invalid JSON args (default 0; -1 = unlimited)")
    g.add_argument("--max-tool-errors", type=int, default=-1,
                   help="steps with an errored or skipped tool call (default -1 = unlimited)")
    g.add_argument("--strict", action="store_true", help="shorthand for --max-parse-errors 0 --max-tool-errors 0")
    g.add_argument("--keep-loops", dest="drop_loops", action="store_false")
    g.add_argument("--loop-repeat", type=int, default=LOOP_REPEAT)
    g.add_argument("--loop-cycle", type=int, default=LOOP_CYCLE)
    g.add_argument("--loop-stuck", type=int, default=LOOP_STUCK)
    g.add_argument("--keep-final-override", dest="drop_final_override", action="store_false")
    g.add_argument("--allow-unverified", dest="require_verified", action="store_false")
    g.add_argument("--require-answer", action="store_true")
    g.add_argument("--infeasible", choices=["keep", "drop", "only"], default="keep")
    g.add_argument("--domains"), g.add_argument("--exclude-domains"), g.add_argument("--sources")
    g.add_argument("--splits"), g.add_argument("--agents"), g.add_argument("--teacher-models")
    g.add_argument("--dedupe-per-task", type=int, metavar="K", help="keep the best K runs per task")
    g.add_argument("--max-per-domain", type=int)
    g.add_argument("--seed", type=int, default=0)


def filter_options_from_args(a: argparse.Namespace) -> FilterOptions:
    mp, mt = a.max_parse_errors, a.max_tool_errors
    if a.strict:
        mp, mt = 0, 0
    return FilterOptions(
        success_only=a.success_only, success_threshold=a.success_threshold, min_steps=a.min_steps,
        max_steps=a.max_steps, max_parse_errors=None if mp < 0 else mp, max_tool_errors=None if mt < 0 else mt,
        drop_loops=a.drop_loops, loop_repeat=a.loop_repeat, loop_cycle=a.loop_cycle, loop_stuck=a.loop_stuck,
        drop_final_override=a.drop_final_override, require_verified=a.require_verified,
        require_answer=a.require_answer, infeasible=a.infeasible, domains=_csv(a.domains),
        exclude_domains=_csv(a.exclude_domains), sources=_csv(a.sources), splits=_csv(a.splits),
        agents=_csv(a.agents), teacher_models=_csv(a.teacher_models), dedupe_per_task=a.dedupe_per_task,
        max_per_domain=a.max_per_domain, seed=a.seed)


def add_sft_args(p: argparse.ArgumentParser, qwen: bool) -> None:
    p.add_argument("--store", required=True)
    p.add_argument("--out", required=True, help="output JSONL ('-' = stdout)")
    p.add_argument("--ids", help="traj ids file from `filter` (.txt/.json); replaces the inline filter")
    p.add_argument("--no-filter", action="store_true", help="convert every record (default: apply the filter flags)")
    add_filter_args(p)
    g = p.add_argument_group("sample construction")
    g.add_argument("--keep-reasoning", action="store_true", help="teacher reasoning in the TARGET turn only")
    g.add_argument("--reasoning-format", choices=["field", "think_tags"], default="field")
    g.add_argument("--require-reasoning", action="store_true")
    g.add_argument("--image-format", choices=["image_url", "image", "ref"], default="image_url")
    g.add_argument("--image-url-mode", choices=["path", "file", "data"], default="path")
    g.add_argument("--steps", choices=["all", "last_k", "stride"], default="all")
    g.add_argument("--last-k", type=int, default=3)
    g.add_argument("--stride", type=int, default=2)
    g.add_argument("--max-samples-per-traj", type=int)
    g.add_argument("--no-keep-terminal", dest="keep_terminal", action="store_false")
    g.add_argument("--terminal-only", action="store_true")
    g.add_argument("--target-kinds", help="comma list of gui,answer" + ("" if qwen else ",zoom,plan"))
    g.add_argument("--allow-tool-error-targets", action="store_true")
    g.add_argument("--allow-override-targets", action="store_true")
    g.add_argument("--arguments-format", choices=["json_string", "dict"], default="json_string",
                   help="tool_calls arguments as logged (JSON string) or parsed dicts (what HF chat templates iterate)")
    g.add_argument("--weight-answer", type=float, default=1.0)
    g.add_argument("--per-traj-normalize", action="store_true")
    if qwen:
        g.add_argument("--materialize-images", metavar="DIR", help="write smart_resize(32) PNGs there")
        g.add_argument("--keep-history-think", dest="strip_history_think", action="store_false")
        g.add_argument("--no-empty-think-prefix", dest="empty_think_prefix", action="store_false")


def sft_options_from_args(a: argparse.Namespace) -> SFTOptions:
    return SFTOptions.from_kwargs(
        keep_reasoning=a.keep_reasoning, reasoning_format=a.reasoning_format, require_reasoning=a.require_reasoning,
        image_format=a.image_format, image_url_mode=a.image_url_mode, steps=a.steps, last_k=a.last_k, stride=a.stride,
        max_samples_per_traj=a.max_samples_per_traj, keep_terminal=a.keep_terminal, terminal_only=a.terminal_only,
        target_kinds=tuple(_csv(a.target_kinds)) if a.target_kinds else None,
        allow_tool_error_targets=a.allow_tool_error_targets, allow_override_targets=a.allow_override_targets,
        allow_unverified=not a.require_verified, arguments_format=a.arguments_format, weight_answer=a.weight_answer,
        per_traj_normalize=a.per_traj_normalize, seed=a.seed,
        materialize_dir=getattr(a, "materialize_images", None),
        strip_history_think=getattr(a, "strip_history_think", True),
        empty_think_prefix=getattr(a, "empty_think_prefix", True))


def _selected_ids(store: Store, a: argparse.Namespace) -> Optional[set]:
    if a.ids:
        return set(load_ids(a.ids))
    if a.no_filter:
        return None
    heads = [header(r) for r in store.iter_records(resolve_static=False, resolve_paths=False)]
    kept, reasons = select_records(heads, filter_options_from_args(a))
    print(f"filter: {len(heads)} records -> {len(kept)} kept; dropped {dict(reasons)}", file=sys.stderr)
    return {r["traj_id"] for r in kept}


def run_sft(a: argparse.Namespace, qwen: bool) -> int:
    store = Store(a.store)
    ids = _selected_ids(store, a)
    opts = sft_options_from_args(a)
    stats = Stats()
    recs = (r for r in store.iter_records() if ids is None or r["traj_id"] in ids)
    it = (iter_sft_qwen35 if qwen else iter_sft_holo)(recs, stats=stats, opts=opts)
    out = sys.stdout if a.out == "-" else open(a.out, "w", encoding="utf-8")
    try:
        for s in it:
            out.write(json.dumps(s, ensure_ascii=False) + "\n")
    finally:
        if out is not sys.stdout:
            out.close()
    print("sft:", json.dumps(dict(sorted(stats.items()))), file=sys.stderr)
    return 0


def run_stats(a: argparse.Namespace) -> int:
    store = Store(a.store)
    heads = [header(r) for r in store.iter_records(resolve_static=False, resolve_paths=False)]
    c: Dict[str, Counter] = {k: Counter() for k in ("agent", "teacher_model", "domain", "source", "split", "machine")}
    ok = ver = loops = parse = 0
    steps = []
    for h in heads:
        for k in c:
            c[k][str(h.get(k))] += 1
        ok += bool((h.get("outcome") or {}).get("success"))
        ver += bool(h.get("format_verified"))
        loops += bool((h.get("quality") or {}).get("loop_detected"))
        parse += bool((h.get("quality") or {}).get("n_parse_error_steps"))
        steps.append((h.get("outcome") or {}).get("n_steps") or 0)
    res = {"n_records": len(heads), "n_success": ok, "success_rate": round(ok / len(heads), 4) if heads else None,
           "n_format_verified": ver, "n_with_loops": loops, "n_with_parse_errors": parse,
           "mean_steps": round(sum(steps) / len(steps), 2) if steps else None,
           **{f"by_{k}": dict(v) for k, v in c.items()}}
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        for k, v in res.items():
            print(f"{k}: {v}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cua22_traj", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="result dir(s) -> trajectory store (incremental)")
    p.add_argument("path", help="run dir, results root or a single task dir")
    p.add_argument("--store", required=True)
    p.add_argument("--source", help="where the task came from, e.g. osworld-test | gen-v1")
    p.add_argument("--split", help="train | dev | test ...")
    p.add_argument("--split-map", help="json {task_id | domain/task_id: split}")
    p.add_argument("--teacher-model", help="default: model name from agent_request_static.json")
    p.add_argument("--copy-images", nargs="?", const="copy", choices=["copy", "hardlink", "symlink"],
                  help="copy screenshots into the store (content-addressed)")
    p.add_argument("--include-incomplete", action="store_true")
    p.add_argument("--include-legacy", action="store_true", help="outcome-only records for traj.jsonl-only (EvoCUA) dirs")
    p.add_argument("--success-threshold", type=float, default=1.0)
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--no-reasoning", action="store_true", help="do not store teacher reasoning")
    p.add_argument("--run-name")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("filter", help="rejection sampling over a store -> ids list or filtered store")
    p.add_argument("--store", required=True)
    p.add_argument("--out", required=True, help="*.txt ids | *.json ids+stats | directory = new filtered store")
    add_filter_args(p)

    p = sub.add_parser("sft-holo", help="Holo function-calling SFT samples")
    add_sft_args(p, qwen=False)
    p = sub.add_parser("sft-qwen35", help="Qwen3.5 computer_use SFT samples")
    add_sft_args(p, qwen=True)

    p = sub.add_parser("check-template", help="render SFT samples with a chat_template.jinja and check the invariants")
    p.add_argument("--template", required=True, help="chat_template.jinja (HF cache or tests/fixtures/chat_templates)")
    p.add_argument("--samples", required=True, help="JSONL from sft-holo / sft-qwen35 (image_url|image chunks)")
    p.add_argument("--limit", type=int, default=200)

    p = sub.add_parser("stats", help="summary of a store")
    p.add_argument("--store", required=True)
    p.add_argument("--json", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "ingest":
        sm = None
        if a.split_map:
            with open(a.split_map, encoding="utf-8") as f:
                sm = json.load(f)
        st = ingest(a.path, a.store, source=a.source, split=a.split, split_map=sm, teacher_model=a.teacher_model,
                    copy_images=a.copy_images or False, include_incomplete=a.include_incomplete,
                    include_legacy=a.include_legacy, success_threshold=a.success_threshold, verify=not a.no_verify,
                    keep_reasoning=not a.no_reasoning, run_name=a.run_name, force=a.force)
        print(json.dumps(st, indent=1))
        return 1 if st["errors"] else 0
    if a.cmd == "filter":
        o = filter_options_from_args(a)
        st = filter_store(a.store, a.out, **{k: v for k, v in vars(o).items()})
        print(json.dumps({k: v for k, v in st.items() if k != "options"}, indent=1))
        return 0
    if a.cmd == "sft-holo":
        return run_sft(a, qwen=False)
    if a.cmd == "sft-qwen35":
        return run_sft(a, qwen=True)
    if a.cmd == "stats":
        return run_stats(a)
    if a.cmd == "check-template":
        from . import render_check as R
        tpl = R.load_template(a.template)
        n = bad = 0
        with open(a.samples, encoding="utf-8") as f:
            for line in f:
                if n >= a.limit:
                    break
                s = json.loads(line)
                n += 1
                pr = R.check_sample(tpl, s)
                if pr:
                    bad += 1
                    print(f"FAIL {s['sample_id']}: {pr[0]}")
        print(f"checked {n} samples, {bad} with problems")
        return 1 if bad else 0
    return 2
