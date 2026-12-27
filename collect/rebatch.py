#!/usr/bin/env python3
"""Merge a run's UNCLAIMED batches into bigger ones (same result_subdir only), safely against live workers:
each old batch is first claimed atomically (mkdir claims/<b>), so no worker can take it while we merge.
  rebatch.py <run_dir> <batch_size> [prefix]"""
import json, os, sys, glob
run, bs = sys.argv[1], int(sys.argv[2]); prefix = sys.argv[3] if len(sys.argv) > 3 else "m"
q, c = os.path.join(run, "queue"), os.path.join(run, "claims")
groups, taken = {}, []
for f in sorted(glob.glob(os.path.join(q, "*.json"))):
    if f.endswith(".opts.json"):
        continue
    b = os.path.basename(f)[:-5]
    try:
        os.mkdir(os.path.join(c, b))          # atomic: fails if a worker holds (or held) it
    except FileExistsError:
        continue
    with open(os.path.join(c, b, "owner"), "w") as fo:
        fo.write("rebatch-p0\n")
    taken.append(b)
    meta = json.load(open(f))
    op = os.path.join(q, b + ".opts.json")
    opts = json.load(open(op)) if os.path.exists(op) else {}
    key = json.dumps(opts, sort_keys=True)
    groups.setdefault(key, []).extend((d, t) for d, ts in meta.items() for t in ts)
n = 0
existing = {os.path.basename(x)[:-5] for x in glob.glob(os.path.join(q, prefix + "*.json")) if not x.endswith(".opts.json")}
made = []
for key, tasks in groups.items():
    opts = json.loads(key)
    for i in range(0, len(tasks), bs):
        chunk = tasks[i:i + bs]
        while f"{prefix}{n:03d}" in existing:
            n += 1
        name = f"{prefix}{n:03d}"; n += 1
        meta = {}
        for d, t in chunk:
            meta.setdefault(d, []).append(t)
        if opts:
            json.dump(opts, open(os.path.join(q, name + ".opts.json.tmp"), "w"))
            os.replace(os.path.join(q, name + ".opts.json.tmp"), os.path.join(q, name + ".opts.json"))
        json.dump(meta, open(os.path.join(q, name + ".json.tmp"), "w"))
        os.replace(os.path.join(q, name + ".json.tmp"), os.path.join(q, name + ".json"))
        made.append((name, len(chunk), opts.get("result_subdir")))
for b in taken:                                # old batches leave the queue entirely
    for ext in (".json", ".opts.json"):
        p = os.path.join(q, b + ext)
        if os.path.exists(p):
            os.remove(p)
    os.remove(os.path.join(c, b, "owner")); os.rmdir(os.path.join(c, b))
with open(os.path.join(run, "events.log"), "a") as f:
    f.write(f"REBATCH merged {len(taken)} unclaimed batches into {len(made)} of <= {bs}: {made}\n")
print("merged", len(taken), "->", made)
