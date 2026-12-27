"""Write manifest.jsonl and the OSWorld-style layout (examples/<domain>/<id>.json and
<split>_all.json / subset index files) from a list of manifest entries."""
from __future__ import annotations

import collections
import json
import os
import shutil
from typing import Any, Dict, List

SUBSETS = {"train_100": ("train", 100), "train_500": ("train", 500), "dev_50": ("dev", 50), "dev_100": ("dev", 100),
           "dev_hard_50": ("dev_hard", 50)}


def _strat(entries: List[Dict[str, Any]], split: str, n: int) -> List[Dict[str, Any]]:
    """Round-robin over families -> a small subset that covers every family."""
    by_f = collections.defaultdict(list)
    for e in entries:
        if e["split"] == split:
            by_f[e["family"]].append(e)
    fams = sorted(by_f)
    out, i = [], 0
    while len(out) < n and any(len(by_f[f]) > i for f in fams):
        for f in fams:
            if len(by_f[f]) > i and len(out) < n:
                out.append(by_f[f][i])
        i += 1
    return out


def write_layout(root: str, manifest: List[Dict[str, Any]]) -> None:
    osw = os.path.join(root, "osworld")
    if os.path.exists(osw):
        shutil.rmtree(osw)
    by_split = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in manifest:
        os.makedirs(os.path.join(osw, "examples", e["domain"]), exist_ok=True)
        shutil.copyfile(os.path.join(root, e["task_dir"], "task.json"),
                        os.path.join(osw, "examples", e["domain"], f"{e['id']}.json"))
        by_split[e["split"]][e["domain"]].append(e["id"])
    subsets = {k: _strat(manifest, sp, n) for k, (sp, n) in SUBSETS.items()}
    ids = {k: {e["id"] for e in v} for k, v in subsets.items()}
    for e in manifest:
        e["subsets"] = [k for k in SUBSETS if e["id"] in ids[k]]
    with open(os.path.join(root, "manifest.jsonl"), "w") as f:
        for e in manifest:
            f.write(json.dumps(e) + "\n")
    for split, doms in by_split.items():
        with open(os.path.join(osw, f"{split}_all.json"), "w") as f:
            json.dump({d: sorted(v) for d, v in sorted(doms.items())}, f, indent=1)
    for k, v in subsets.items():
        d = collections.defaultdict(list)
        for e in v:
            d[e["domain"]].append(e["id"])
        with open(os.path.join(osw, f"{k}.json"), "w") as f:
            json.dump(dict(sorted(d.items())), f, indent=1)


def read_manifest(root: str) -> List[Dict[str, Any]]:
    with open(os.path.join(root, "manifest.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]
