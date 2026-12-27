#!/usr/bin/env python3
"""P3 mixed-policy (handoff) queue builder (2026-12-07, NEW file). Plan JSONL (schema cua22.p3.handoff_plan/1, see
research/p3_runner.md) -> episodes -> normal orchestrate batches.

  handoff_queue.py <run_dir> <plan.jsonl> [--student-model M] [--student-url URL] [--teacher-model M]
                   [--teacher-url URL] [--bs 12] [--seed 0] [--prefix h] [--start N] [--subdir h] [--model-key handoff]
                   [--profile train_nocap] [--runner-args "..."] [--create] [--dry-run]

Per plan line (one source task) and per episode e < n:
  * k: the line's `k` (mode fixed), else drawn from `prior_attempt` with lib/handoff/kpick.py (P3 rule; RNG seeded with
    (seed, task_id, e) so a rebuild gives the same k);
  * episode id <task_id>__h<NN> (NN continues after episodes already in the run);
  * <run_dir>/handoff_taskcfg/examples/<domain>/<episode>.json = the task JSON + a `cua22_handoff` block
    {episode_id, source_task_id, k, k_mode, k_draw, T, loop, prior_attempt, student, teacher, split, source, tag, seed};
  * one line in <run_dir>/episodes.jsonl.
Then add_batches.py writes the batches (--task-config-dir handoff_taskcfg, --model <model-key>, profile, runner args
= protocol P). ENDPOINTS ARE NOT IN THE BATCHES by default: the worker that claims a batch decides them (teacher =
its preset @ its alias's vllm= URL, i.e. the local 5090 teacher or the H API proxy; student = its `-- --handoff_student_url`),
so one queue feeds both teacher routes. A plan line's student/teacher block, or --student-*/--teacher-* here, pins
them per episode instead (URLs as seen FROM THE BOX).
Data hygiene: every task must be split=train in the task manifests (v1/v2/h5/p3/h5c; any h5/h5c id and any eval_only /
probe row counts as eval) and must not be in any eval set (dev303, dev_hard, h5 halves, v2 dev, h5c, p3 dev); otherwise
the build stops before writing anything. Each line's own task_config_dir is used (r1/taskcfg or r1_addon/taskcfg).
clean_teacher=true on a line gives P(k=0)=0.1 (kpick.P_CLEAN_TEACHER).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import subprocess
import sys

ORCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ORCH, "lib", "handoff"))
import kpick  # noqa: E402

HOME = os.path.expanduser("~")
MANIFESTS = [f"{HOME}/cua22/data/tasks/{g}/manifest.jsonl" for g in ("v1", "v2", "h5", "p3", "h5c")]
# every id of these manifests is eval-only whatever its split (same rule as ~/cua22/p3/pool/common.py)
EVAL_ONLY_MANIFESTS = ("h5", "h5c")
EVAL_METAS = [f"{HOME}/cua22/p2/eval/meta/dev303.json", f"{HOME}/cua22/data/tasks/v2/osworld/dev_hard_all.json",
              f"{HOME}/cua22/p0/h5_halfB.json", f"{HOME}/cua22/p2/eval/meta/h5_halfA.json",
              f"{HOME}/cua22/data/tasks/v2/osworld/dev_all.json",
              f"{HOME}/cua22/data/tasks/v2/osworld/dev_infeasible_all.json",
              f"{HOME}/cua22/data/tasks/h5c/osworld/dev_infeasible_all.json",   # P3 generator (2026-12-08)
              f"{HOME}/cua22/data/tasks/p3/osworld/dev_all.json"]
PROTO = "--final_step_policy none --infeasible_rule h_marker_anywhere"


def load_splits(paths):
    out = {}
    for p in paths:
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("id"):
                    sp = r.get("split")
                    if r.get("eval_only") or r.get("probe") or \
                            os.path.basename(os.path.dirname(p)) in EVAL_ONLY_MANIFESTS:
                        sp = f"eval_only:{sp}"
                    out.setdefault(r["id"], set()).add(sp)
    return out


def load_eval_ids(paths):
    ids = set()
    for p in paths:
        if os.path.isfile(p):
            for ts in json.load(open(p)).values():
                ids.update(ts)
    return ids


def check_hygiene(lines, splits, eval_ids):
    bad = []
    for i, ln in enumerate(lines):
        t = ln["task_id"]
        if ln.get("split") != "train":
            bad.append(f"line {i + 1} {t}: plan split {ln.get('split')!r} != 'train'")
        if splits.get(t) != {"train"}:
            bad.append(f"line {i + 1} {t}: manifest split {sorted(map(str, splits.get(t, {None})))} != ['train']")
        if t in eval_ids:
            bad.append(f"line {i + 1} {t}: task is in a P2 eval set")
        tcd = os.path.abspath(os.path.expanduser(ln["task_config_dir"]))
        if "evaluation_examples" in tcd or "/OSWorld" in tcd:
            bad.append(f"line {i + 1} {t}: task_config_dir {tcd} looks like OSWorld")
    return bad


def existing_count(taskcfg, domain, task_id):
    return len(glob.glob(os.path.join(taskcfg, "examples", domain, f"{task_id}__h*.json")))


def seed_for(seed, task_id, e):
    return int(hashlib.sha256(f"{seed}|{task_id}|{e}".encode()).hexdigest()[:12], 16)


def actor(line_cfg, model, url):
    """Pinned actor settings for the episode block, or None (= the claiming worker's defaults)."""
    cfg = {k: v for k, v in (("model", model), ("base_url", url)) if v}
    cfg.update({k: v for k, v in (line_cfg or {}).items() if v is not None})
    return cfg or None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("plan")
    ap.add_argument("--student-model", default=None)
    ap.add_argument("--student-url", default=None)
    ap.add_argument("--teacher-model", default=None)
    ap.add_argument("--teacher-url", default=None)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="h")
    ap.add_argument("--start", type=int, default=None, help="first batch index (default: after existing <prefix>NNN)")
    ap.add_argument("--subdir", default="h")
    ap.add_argument("--model-key", default="handoff")
    ap.add_argument("--profile", default="train_nocap")
    ap.add_argument("--runner-args", default="")
    ap.add_argument("--create", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manifest", action="append", default=None, help="task manifests for the split check")
    ap.add_argument("--eval-meta", action="append", default=None, help="eval metas to refuse")
    ap.add_argument("--allow-repeat", action="store_true",
                    help="queue a prior_attempt again although the run's episodes.jsonl already has it")
    a = ap.parse_args(argv)

    run = os.path.abspath(os.path.expanduser(a.run))
    lines = []
    with open(a.plan) as f:
        for n, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            ln = json.loads(raw)
            for key in ("task_id", "domain", "task_config_dir"):
                if not ln.get(key):
                    raise SystemExit(f"plan line {n}: {key} missing")
            if ln.get("k") is None and not ln.get("prior_attempt"):
                raise SystemExit(f"plan line {n}: k is null and there is no prior_attempt")
            lines.append(ln)
    bad = check_hygiene(lines, load_splits(a.manifest or MANIFESTS), load_eval_ids(a.eval_meta or EVAL_METAS))
    if bad:
        raise SystemExit("REFUSED (data hygiene), nothing written:\n  " + "\n  ".join(bad[:50]))

    taskcfg = os.path.join(run, "handoff_taskcfg")
    seen_prior = set()
    if not a.allow_repeat and os.path.isfile(os.path.join(run, "episodes.jsonl")):
        seen_prior = {json.loads(x).get("prior_attempt") for x in open(os.path.join(run, "episodes.jsonl")) if x.strip()}
    seen_prior.discard(None)
    episodes, meta, count, skipped = [], {}, {}, 0
    for ln in lines:
        if ln.get("prior_attempt") and ln["prior_attempt"] in seen_prior:
            skipped += 1                       # incremental feed: this failed attempt is already queued in the run
            continue
        if ln.get("prior_attempt"):
            seen_prior.add(ln["prior_attempt"])
        src = os.path.join(os.path.expanduser(ln["task_config_dir"]), "examples", ln["domain"], ln["task_id"] + ".json")
        with open(src) as f:
            task = json.load(f)
        key = (ln["domain"], ln["task_id"])
        if key not in count:               # duplicate lines of a task (both samples failed): numbers continue
            count[key] = existing_count(taskcfg, ln["domain"], ln["task_id"])
        for e in range(int(ln.get("n") or 1)):
            idx = count[key]
            count[key] += 1
            eid = f"{ln['task_id']}__h{idx:02d}"
            s = seed_for(a.seed, ln["task_id"], idx)
            if ln.get("k") is not None:
                draw = {"k": int(ln["k"]), "mode": "fixed", "T": None, "loop": None, "u": None}
            else:
                draw = kpick.k_from_prior(os.path.expanduser(ln["prior_attempt"]), random.Random(s),
                                          clean_teacher=bool(ln.get("clean_teacher")), probs=ln.get("k_probs"))
            blk = {"episode_id": eid, "source_task_id": ln["task_id"], "domain": ln["domain"], "k": draw["k"],
                   "k_mode": draw["mode"], "k_draw": draw.get("u"), "k_probs": draw.get("probs"),
                   "clean_teacher": bool(ln.get("clean_teacher")), "T": draw.get("T"), "loop": draw.get("loop"),
                   "prior_attempt": ln.get("prior_attempt"), "split": ln["split"], "source": ln.get("source"),
                   "tag": ln.get("tag"), "seed": s, "plan": os.path.abspath(a.plan),
                   "task_config_src": os.path.abspath(src)}
            for w, m, u in (("student", a.student_model, a.student_url), ("teacher", a.teacher_model, a.teacher_url)):
                c = actor(ln.get(w), m, u)
                if c:
                    blk[w] = c
            episodes.append((ln["domain"], eid, {**task, "cua22_handoff": blk}, blk))
            meta.setdefault(ln["domain"], []).append(eid)

    modes = {}
    for _, _, _, b in episodes:
        modes[b["k_mode"]] = modes.get(b["k_mode"], 0) + 1
    print(f"{len(lines)} plan lines ({skipped} already queued, skipped) -> {len(episodes)} episodes; k modes {modes}; "
          f"k values {sorted(b['k'] for *_, b in episodes)[:40]}{' ...' if len(episodes) > 40 else ''}")
    if not episodes:
        print("nothing new to queue")
        return 0
    if a.dry_run:
        for d, eid, _, b in episodes[:10]:
            print(f"  {d}/{eid} k={b['k']} mode={b['k_mode']} T={b['T']} loop={b['loop']}")
        return 0

    if a.create:
        for sub in ("queue", "claims", "done", "results", "logs", "ctl", "workers"):
            os.makedirs(os.path.join(run, sub), exist_ok=True)
        rj = os.path.join(run, "run.json")
        if not os.path.exists(rj):
            json.dump({"run": os.path.basename(run), "kind": "p3_handoff",
                       "meta_source": "handoff_queue.py", "pinned_student": [a.student_model, a.student_url],
                       "pinned_teacher": [a.teacher_model, a.teacher_url],
                       "note": "P3 mixed-policy episodes: student k steps then teacher, same loop/VM/history"},
                      open(rj, "w"), indent=1)
    if not os.path.isdir(os.path.join(run, "queue")):
        raise SystemExit(f"{run}/queue missing (use --create)")
    for d, eid, task, _ in episodes:
        p = os.path.join(taskcfg, "examples", d, eid + ".json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w") as f:
            json.dump(task, f, indent=1, ensure_ascii=False)
        os.replace(p + ".tmp", p)
    with open(os.path.join(run, "episodes.jsonl"), "a") as f:
        for _, _, _, b in episodes:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
    mp = os.path.join(run, f"handoff_meta_{len(glob.glob(os.path.join(run, 'handoff_meta_*.json'))):03d}.json")
    json.dump(meta, open(mp, "w"), indent=1)
    start = a.start
    if start is None:
        have = [os.path.basename(x)[len(a.prefix):len(a.prefix) + 3] for x in glob.glob(os.path.join(run, "queue", a.prefix + "[0-9][0-9][0-9].json"))]
        start = max([int(h) for h in have if h.isdigit()] + [-1]) + 1
    rargs = " ".join(x for x in [PROTO, a.runner_args] if x)
    cmd = [sys.executable, os.path.join(ORCH, "add_batches.py"), run, a.prefix, str(start), mp, str(a.bs), a.subdir,
           "--model", a.model_key, "--task-config-dir", taskcfg, "--seed", str(a.seed), "--runner-args", rargs]
    if a.profile and a.profile != "none":
        cmd += ["--profile", a.profile]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
    print(f"meta {mp}\nbatches: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
