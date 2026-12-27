#!/usr/bin/env python
"""Offline checker validation (no VM): for every generated task

  checker(initial state)            must be 0
  checker(oracle end state)         must be 1
  checker(each near-miss perturbation) must be 0

using the real OSWorld metric functions (imported by path from the OSWorld clone) plus
cua22tasks.metrics_ext, with getters emulated from the task's oracle.json file maps.
Postconfig steps (Ctrl+S, closing windows) are not emulated: the oracle states already are
the saved files.

  python scripts/validate_offline.py --root ~/cua22/data/tasks/v1 --workers 4 \
      [--osworld ~/cua22/OSWorld] [--families a,b] [--limit-per-family N]

Writes <root>/validation_offline.json (per task) and prints a per-family summary.
Exit code 1 if anything failed.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import traceback
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cua22tasks import offline  # noqa: E402

_METRICS = None
_ROOT = None


def _init(osw, root):
    global _METRICS, _ROOT
    _METRICS = offline.load_osworld_metrics(osw)
    _ROOT = root


def _score(ev, state):
    try:
        return offline.evaluate(ev, state, _METRICS), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"[:400] + "\n" + traceback.format_exc()[-600:]


def check_task(entry):
    d = os.path.join(_ROOT, entry["task_dir"])
    with open(os.path.join(d, "task.json")) as f:
        task = json.load(f)
    with open(os.path.join(d, "oracle.json")) as f:
        orc = json.load(f)
    ev = task["evaluator"]
    init = orc["initial"]
    out = {"id": entry["id"], "family": entry["family"], "split": entry["split"], "problems": []}
    meta = task.get("cua22", {})
    if meta.get("infeasible"):
        # infeasible task: no end state can satisfy it; check the OSWorld convention and the premise
        s0, e0 = _score(ev, init)
        s1, e1 = offline.evaluate(ev, init, _METRICS, declared_infeasible=True), None
        out.update(initial=s0, oracle=s1, perturbations=[], alternatives=[])
        if ev.get("func") != "infeasible":
            out["problems"].append("infeasible task without func=infeasible")
        if e0 or s0 != 0.0:
            out["problems"].append(f"undeclared={s0} {e0 or ''}")
        if s1 != 1.0:
            out["problems"].append(f"declared={s1}")
        prem = meta.get("infeasible_premise", {})
        for pth in prem.get("absent", []):
            if init.get(pth):
                out["problems"].append(f"premise: {pth} should be absent")
        for pth in prem.get("present", []):
            if not init.get(pth):
                out["problems"].append(f"premise: {pth} should be present")
        for pth, txt in prem.get("absent_text", {}).items():
            lp = init.get(pth)
            if lp and _contains_text(lp, txt):
                out["problems"].append(f"premise: {txt!r} found in {pth}")
        if not meta.get("twin_id"):
            out["problems"].append("no twin_id")
        out["ok"] = not out["problems"]
        return out
    s0, e0 = _score(ev, init)
    out["initial"] = s0
    if e0 or s0 != 0.0:
        out["problems"].append(f"initial={s0} {e0 or ''}")
    s1, e1 = _score(ev, offline.overlay(init, orc["oracle"]))
    out["oracle"] = s1
    if e1 or s1 != 1.0:
        out["problems"].append(f"oracle={s1} {e1 or ''}")
    out["perturbations"] = []
    for p in orc["perturbations"]:
        sp, ep = _score(ev, offline.overlay(init, p["changes"]))
        out["perturbations"].append({"label": p["label"], "score": sp})
        if ep or sp != 0.0:
            out["problems"].append(f"perturb[{p['label']}]={sp} {ep or ''}")
    out["alternatives"] = []
    for p in orc.get("alternatives", []):
        sa, ea = _score(ev, offline.overlay(init, p["changes"]))
        out["alternatives"].append({"label": p["label"], "score": sa})
        if ea or sa != 1.0:
            out["problems"].append(f"alternative[{p['label']}]={sa} {ea or ''}")
    if meta.get("twin_of"):
        sd = offline.evaluate(ev, offline.overlay(init, orc["oracle"]), _METRICS, declared_infeasible=True)
        if sd != 0.0:
            out["problems"].append(f"twin scored {sd} when the agent declares infeasible")
    out["ok"] = not out["problems"]
    return out


def _contains_text(local_path, text):
    """Premise helper: does a (possibly zipped office) file contain text?"""
    import zipfile
    try:
        if zipfile.is_zipfile(local_path):
            with zipfile.ZipFile(local_path) as z:
                blob = " ".join(z.read(n).decode("utf-8", "replace") for n in z.namelist() if n.endswith(".xml"))
        else:
            blob = open(local_path, "rb").read().decode("utf-8", "replace")
    except Exception:
        return False
    return text.lower() in blob.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--osworld", default=offline.OSWORLD_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--families", default="")
    ap.add_argument("--limit-per-family", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(a.root))
    entries = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl"))]
    if a.families:
        keep = set(a.families.split(","))
        entries = [e for e in entries if e["family"] in keep]
    if a.limit_per_family:
        c = collections.Counter()
        sel = []
        for e in entries:
            if c[e["family"]] < a.limit_per_family:
                sel.append(e)
                c[e["family"]] += 1
        entries = sel
    entries = [e for e in entries if e.get("offline_checkable", True)]
    errs = offline.load_osworld_metrics(os.path.expanduser(a.osworld)).get("__errors__")
    if errs:
        print("metric module import errors:", json.dumps(errs, indent=1))
    with Pool(min(a.workers, 4), initializer=_init, initargs=(os.path.expanduser(a.osworld), root),
              maxtasksperchild=200) as pool:
        results = list(pool.imap_unordered(check_task, entries, chunksize=2))
    results.sort(key=lambda r: (r["family"], r["split"], r["id"]))
    fam = collections.defaultdict(lambda: {"n": 0, "ok": 0, "perturbations": 0, "alternatives": 0, "failed": []})
    for r in results:
        f = fam[r["family"]]
        f["n"] += 1
        f["ok"] += r["ok"]
        f["perturbations"] += len(r["perturbations"])
        f["alternatives"] += len(r.get("alternatives", []))
        if not r["ok"]:
            f["failed"].append({"id": r["id"], "problems": r["problems"]})
    summary = {"tasks": len(results), "ok": sum(r["ok"] for r in results),
               "perturbations_checked": sum(len(r["perturbations"]) for r in results),
               "alternatives_checked": sum(len(r.get("alternatives", [])) for r in results),
               "families": len(fam), "families_all_ok": sum(1 for f in fam.values() if f["ok"] == f["n"])}
    out = a.out or os.path.join(root, "validation_offline.json")
    with open(out, "w") as fh:
        json.dump({"summary": summary, "by_family": fam, "tasks": results}, fh, indent=1)
    for name in sorted(fam):
        f = fam[name]
        flag = "OK  " if f["ok"] == f["n"] else "FAIL"
        print(f"{flag} {name:34s} {f['ok']:4d}/{f['n']:<4d} perturb={f['perturbations']} alt={f['alternatives']}")
        for fl in f["failed"][:2]:
            for p in fl["problems"][:3]:
                print("      ", fl["id"][:8], p.strip().replace("\n", " | ")[:400])
    print(json.dumps(summary))
    sys.exit(0 if summary["ok"] == summary["tasks"] else 1)


if __name__ == "__main__":
    main()
