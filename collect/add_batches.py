#!/usr/bin/env python3
"""Append batches to an existing run's queue (P0 H7 eval: several models/arms and task sets in ONE run, so one
long-lived worker per machine serves all of them; queue order = batch-name order).
  add_batches.py <run_dir> <prefix> <start_idx> <meta_json> <batch_size> <result_subdir> [--model NAME]
                 [--task-config-dir DIR] [--exclude IDS_FILE] [--exclude-domains a,b] [--seed N]
                 [--profile NAME] [--est-manifest PATH ...] [--runner-args "ARGS"] [--create]
--model NAME: requests go to served model NAME (vLLM LoRA module name) and results are keyed by it.
--profile NAME: runner settings from configs/rollout_profiles.json (train = fast reset-side settle + per-task step cap
  min(50, 3*est_steps+10); osworld_eval = 60/20/5, 50 steps). A step-cap profile batches the tasks per cap value
  (one --max_steps per runner process); est_steps come from the profile's manifests or --est-manifest.
  Without --profile the batches carry no settle/step flags (runner defaults: 5/60/20, 50 steps), as before.
--runner-args "ARGS": extra runner flags stored in every batch's opts.extra_args after the profile's (they win), e.g.
  protocol P: "--final_step_policy none --infeasible_rule h_marker_anywhere", so the batch runs under P whatever the
  worker's own `-- args` are (P2 eval, 2026-12-05).
--create: create the run's directories if missing (a run made only of added batches).
Prints the batch names it wrote. Refuses to overwrite an existing batch, claim or done marker."""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import rollout_profiles  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("prefix"); ap.add_argument("start", type=int); ap.add_argument("meta")
ap.add_argument("bs", type=int); ap.add_argument("subdir")
ap.add_argument("--model"); ap.add_argument("--task-config-dir"); ap.add_argument("--exclude")
ap.add_argument("--exclude-domains", default=""); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--profile"); ap.add_argument("--est-manifest", action="append", default=[])
ap.add_argument("--runner-args", default="")
ap.add_argument("--create", action="store_true")
a = ap.parse_args()
meta = json.load(open(a.meta))
xi = set(open(a.exclude).read().split()) if a.exclude else set()
xd = set(filter(None, a.exclude_domains.split(",")))
tasks = [(d, t) for d, ts in meta.items() if d not in xd for t in ts if t not in xi and t[:8] not in xi]
random.Random(a.seed).shuffle(tasks)
prof = rollout_profiles.get(a.profile) if a.profile else None
base_extra = (["--model", a.model] if a.model else []) + (rollout_profiles.extra_args(prof) if prof else []) \
    + a.runner_args.split()
caps = {}
if prof and prof.get("step_cap"):
    est = rollout_profiles.load_est_steps(a.est_manifest or prof.get("manifests") or [])
    caps = rollout_profiles.caps_for(prof, [t for _, t in tasks], est)
groups = {}   # cap -> tasks, in shuffled order; largest cap first (None = no cap)
for d, t in tasks:
    groups.setdefault(caps.get(t), []).append((d, t))
if a.create:
    for sub in ("queue", "claims", "done", "results", "logs", "ctl", "workers"):
        os.makedirs(os.path.join(a.run, sub), exist_ok=True)
q = os.path.join(a.run, "queue"); out = []; k = 0
for cap in sorted(groups, key=lambda c: -(c or 10 ** 6)):
    gt = groups[cap]
    n = (len(gt) + a.bs - 1) // a.bs
    sizes = [len(gt) // n + (1 if i < len(gt) % n else 0) for i in range(n)]  # even split, none tiny
    extra = base_extra + (["--max_steps", str(cap)] if cap else [])
    i0 = 0
    for sz in sizes:
        b = f"{a.prefix}{a.start + k:03d}"; k += 1
        for p in (os.path.join(q, b + ".json"), os.path.join(a.run, "claims", b), os.path.join(a.run, "done", b)):
            assert not os.path.exists(p), p
        frag = {}
        for d, t in gt[i0:i0 + sz]:
            frag.setdefault(d, []).append(t)
        i0 += sz
        opts = {"result_subdir": a.subdir}
        if a.model:
            opts["model"] = a.model
        if extra:
            opts["extra_args"] = extra
        if prof:
            opts["profile"] = prof["name"]
        if a.task_config_dir:
            opts["task_config_dir"] = a.task_config_dir
        json.dump(opts, open(os.path.join(q, b + ".opts.json.tmp"), "w"))
        json.dump(frag, open(os.path.join(q, b + ".json.tmp"), "w"), indent=1)
        os.rename(os.path.join(q, b + ".opts.json.tmp"), os.path.join(q, b + ".opts.json"))
        os.rename(os.path.join(q, b + ".json.tmp"), os.path.join(q, b + ".json"))   # batch file last: visible = complete
        out.append(f"{b}:{sz}" + (f"@{cap}" if cap else ""))
print(len(tasks), "tasks ->", " ".join(out))
