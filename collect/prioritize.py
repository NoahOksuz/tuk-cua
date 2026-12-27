#!/usr/bin/env python3
"""Re-order a run's UNCLAIMED batches of one result_subdir: tasks in a priority list first.
  prioritize.py <run_dir> <subdir> <priority_ids_file> <bs_priority> <bs_rest>
Old batches are claimed atomically first (safe against live workers). Priority batches are named a000.. (sort before
b*/m*), the rest r000..; queue order = name order."""
import json, os, sys, glob
run, sub, pf, bsp, bsr = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
pri = set(open(pf).read().split())
q, c = os.path.join(run, "queue"), os.path.join(run, "claims")
taken, tasks = [], []
for f in sorted(glob.glob(os.path.join(q, "*.json"))):
    if f.endswith(".opts.json"):
        continue
    b = os.path.basename(f)[:-5]
    op = os.path.join(q, b + ".opts.json")
    opts = json.load(open(op)) if os.path.exists(op) else {}
    if opts.get("result_subdir", "") != sub:
        continue
    try:
        os.mkdir(os.path.join(c, b))
    except FileExistsError:
        continue
    open(os.path.join(c, b, "owner"), "w").write("prioritize-p0\n")
    taken.append(b)
    tasks += [(d, t) for d, ts in json.load(open(f)).items() for t in ts]
hi = [x for x in tasks if x[1] in pri]
lo = [x for x in tasks if x[1] not in pri]
def write(prefix, lst, bs):
    out = []
    for n, i in enumerate(range(0, len(lst), bs)):
        name = f"{prefix}{n:03d}"; meta = {}
        for d, t in lst[i:i + bs]:
            meta.setdefault(d, []).append(t)
        for nm, obj in ((name + ".opts.json", {"result_subdir": sub}), (name + ".json", meta)):
            json.dump(obj, open(os.path.join(q, nm + ".tmp"), "w")); os.replace(os.path.join(q, nm + ".tmp"), os.path.join(q, nm))
        out.append((name, len(lst[i:i + bs])))
    return out
made = write("a", hi, bsp) + write("r", lo, bsr)
for b in taken:
    for ext in (".json", ".opts.json"):
        p = os.path.join(q, b + ext)
        if os.path.exists(p): os.remove(p)
    os.remove(os.path.join(c, b, "owner")); os.rmdir(os.path.join(c, b))
open(os.path.join(run, "events.log"), "a").write(f"PRIORITIZE {sub}: {len(taken)} batches -> {made}\n")
print("priority tasks", len(hi), "rest", len(lo), made)
