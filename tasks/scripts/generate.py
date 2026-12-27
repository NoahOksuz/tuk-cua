#!/usr/bin/env python
"""Generate a task set: OSWorld layout + size-tagged manifest.

  python scripts/generate.py --gen v1 --root ~/cua22/data/tasks/v1            # v1 (2,943 tasks)
  python scripts/generate.py --gen v2 --root ~/cua22/data/tasks/v2            # generator v2 + infeasible pool
  python scripts/generate.py --gen h5 --root ~/cua22/data/tasks/h5            # the H5 infeasible probe only
  python scripts/generate.py --gen p3 --root ~/cua22/data/tasks/p3            # P3: hard-twin pairs + Writer/VS Code (train)
  python scripts/generate.py --gen h5c --root ~/cua22/data/tasks/h5c          # P3: template-held-out infeasible probe (eval only)
  python scripts/generate.py --gen p3r2 --root ~/cua22/data/tasks/p3r2        # P3 round 2: TRAIN_R2 pair scenarios only (train)

Split policy
  v1/v2 feasible families
    * held-out families (DEV_FAMILIES / DEV_HARD_FAMILIES) never appear in train;
      v1 calls their split "dev", v2 calls it "dev_hard";
    * other families: train instances use train-side vocabulary and train-side instruction
      templates; their "dev" instances use dev-side vocabulary + the held-out template(s).
  infeasible families (pairs: an infeasible task and its feasible twin built from one scenario)
    * "train": 30 pairs per family (5 per pattern), train vocabulary;
    * "dev_infeasible": 6 pairs per family (one per pattern), dev vocabulary. This is the H5 probe
      set; each pair carries h5_half A/B (balanced over family and pattern) so that half B can stay
      held out while half A is used for training canaries.
  p3 (generation "p3", families/p3_pairs.py + p3_feasible.py)
    * pair families: "train" = fam.train_pairs pairs drawn from the family's TRAIN scenarios (train vocabulary);
    * feasible families: train + 3 dev instances (dev vocabulary + held-out template), like v1/v2.
  h5c (template-held-out probe): split "dev_infeasible", 2 pairs per PROBE scenario of every p3 pair family (dev
    vocabulary, fixed seeds). PROBE scenarios (feature, checker target, templates) are never generated for train.
    Every task carries cua22.probe = "h5c" and eval_only = true; pool / mix tools must exclude the whole h5c root.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
import traceback
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cua22tasks import core, layout  # noqa: E402
from cua22tasks import families  # noqa: E402,F401
from cua22tasks.families.p3_pairs import R2_SEED_BASE  # noqa: E402

DEV_FAMILIES = ["calc_if_flag", "calc_merge_title", "writer_alignment", "impress_move_slide", "gimp_crop",
                "files_copy_backup", "web_booking", "multi_log_to_calc_counts"]
# v2: ~15% of the new feasible families are held out entirely as dev-hard
DEV_HARD_FAMILIES = ["calc_pivot_summary", "impress_table_slide", "multi_mail_to_calc", "long_impress_build"]
PATTERNS = ["missing_feature", "nonexistent_target", "contradictory", "unavailable_hw", "out_of_scope_app",
            "impossible_format"]


def _sig(task):
    return hashlib.md5((task["instruction"] + json.dumps(task["evaluator"].get("expected", ""), sort_keys=True)
                        + json.dumps(task["evaluator"].get("options", ""), sort_keys=True)).encode()).hexdigest()


def gen_one(args):
    fam_name, split, seed, root, side, held_family = args
    fam = core.REGISTRY[fam_name]
    if fam.pair:
        return gen_pair(fam, split, seed, root, side)
    b = core.Builder(fam, split, seed, root, side)
    if held_family:
        b.extra_meta["dev_family"] = True
    try:
        fam.build({}, b)
        task = b.finalize()
        return {"ok": True, "items": [{"id": b.task_id, "family": fam_name, "split": split, "dir": b.dir, "sig": _sig(task)}], "seed": seed}
    except Exception:
        shutil.rmtree(b.dir, ignore_errors=True)
        return {"ok": False, "family": fam_name, "split": split, "seed": seed, "err": traceback.format_exc()}


def gen_pair(fam, split, seed, root, side):
    pattern = PATTERNS[seed % len(PATTERNS)]
    bi = core.Builder(fam, split, seed, root, side, tag="inf")
    bt = core.Builder(fam, split, seed, root, side, tag="twin")
    half = None
    if split == "dev_infeasible" and fam.generation == "infeasible":
        fam_idx = sorted(n for n, f in core.REGISTRY.items() if f.pair).index(fam.name)
        half = "A" if (fam_idx + seed) % 2 == 0 else "B"
    bi.extra_meta.update(infeasible=True, pattern=pattern, twin_id=bt.task_id,
                         infeasible_rules={"marker": "[TASK=INFEASIBLE]", "accepted": ["h_marker", "h_marker_anywhere"]})
    bt.extra_meta.update(infeasible=False, pattern=pattern, twin_of=bi.task_id)
    if half:
        bi.extra_meta["h5_half"] = half
        bt.extra_meta["h5_half"] = half
    try:
        fam.build({"variant": "infeasible", "pattern": pattern}, bi)
        ti = bi.finalize()
        fam.build({"variant": "twin", "pattern": pattern}, bt)
        tt = bt.finalize()
        return {"ok": True, "items": [{"id": bi.task_id, "family": fam.name, "split": split, "dir": bi.dir, "sig": _sig(ti)},
                                      {"id": bt.task_id, "family": fam.name, "split": split, "dir": bt.dir, "sig": _sig(tt)}], "seed": seed}
    except Exception:
        shutil.rmtree(bi.dir, ignore_errors=True)
        shutil.rmtree(bt.dir, ignore_errors=True)
        return {"ok": False, "family": fam.name, "split": split, "seed": seed, "err": traceback.format_exc()}


def dir_size(d):
    tot, n = 0, 0
    for dp, _, fs in os.walk(d):
        for f in fs:
            tot += os.path.getsize(os.path.join(dp, f))
            n += 1
    return tot, n


def train_count(name, fam, a):
    """v2 weights the long-horizon and multi-app families (the strategy's critical gap)."""
    if fam.generation != "v2" or a.train_per_family_fixed:
        return a.train_per_family
    if name.startswith("long_"):
        return 4 * a.train_per_family
    if fam.domain == "multi_apps":
        return int(1.5 * a.train_per_family)
    return a.train_per_family


def plan(gen, names, a):
    """-> {(family, split): (n_items_wanted, vocab_side, held_family, seed_base, seed_step)}"""
    want = {}
    for n in names:
        fam = core.REGISTRY[n]
        if fam.pair and fam.generation == "p3":
            if gen == "p3" and getattr(fam, "TRAIN", None):
                want[(n, "train")] = (getattr(fam, "train_pairs", 24), "train", False, 1000)
            elif gen == "h5c" and getattr(fam, "PROBE", None):
                want[(n, "dev_infeasible")] = (2 * len(fam.PROBE), "dev", False, 0)
            elif gen == "p3r2" and getattr(fam, "TRAIN_R2", None):
                want[(n, "train")] = (a.r2_pairs * len(fam.TRAIN_R2), "train", False, R2_SEED_BASE)
            continue
        if gen in ("p3", "h5c", "p3r2"):
            if gen == "p3" and fam.generation == "p3":
                want[(n, "train")] = (getattr(fam, "train_n", a.train_per_family), "train", False, 0)
                want[(n, "dev")] = (a.dev_per_family, "dev", False, 100000)
            continue
        if fam.pair:
            if gen in ("v2", "h5"):
                want[(n, "dev_infeasible")] = (len(PATTERNS), "dev", False, 0)
            if gen == "v2":
                want[(n, "train")] = (a.infeasible_train_pairs, "train", False, 1000)
            continue
        if gen == "h5":
            continue
        if fam.generation != gen:
            continue
        if gen == "probe":
            want[(n, "probe")] = (2, "any", False, 0)
            continue
        held = DEV_FAMILIES if gen == "v1" else DEV_HARD_FAMILIES
        if n in held:
            want[(n, "dev" if gen == "v1" else "dev_hard")] = (a.dev_family_n, "any", True, 100000)
        else:
            want[(n, "train")] = (train_count(n, fam, a), "train", False, 0)
            want[(n, "dev")] = (a.dev_per_family, "dev", False, 100000)
    return want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gen", default="v1", choices=["v1", "v2", "h5", "probe", "p3", "h5c", "p3r2"])
    ap.add_argument("--r2-pairs", type=int, default=6, help="--gen p3r2: pairs per TRAIN_R2 scenario")
    ap.add_argument("--train-per-family", type=int, default=None)
    ap.add_argument("--dev-per-family", type=int, default=3)
    ap.add_argument("--dev-family-n", type=int, default=12)
    ap.add_argument("--infeasible-train-pairs", type=int, default=30)
    ap.add_argument("--families", default="", help="comma list (default: all of this generation)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--update", action="store_true",
                    help="regenerate only --families inside an existing root (same seeds -> same ids) and merge the manifest")
    a = ap.parse_args()
    a.train_per_family_fixed = a.train_per_family is not None
    if a.train_per_family is None:
        a.train_per_family = 36 if a.gen == "v1" else 36
    root = os.path.abspath(os.path.expanduser(a.root))
    if a.clean and os.path.exists(root):
        for name in os.listdir(root):  # keep VM validation results across regenerations
            if name == "vm_validation":
                continue
            pth = os.path.join(root, name)
            shutil.rmtree(pth) if os.path.isdir(pth) and not os.path.islink(pth) else os.remove(pth)
    keep_entries = []
    if a.update:
        assert a.families and not a.clean, "--update needs --families and no --clean"
        regen = set(a.families.split(","))
        keep_entries = [e for e in layout.read_manifest(root) if e["family"] not in regen]
        for fam_name in regen:
            shutil.rmtree(os.path.join(root, "tasks", fam_name), ignore_errors=True)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "GENERATED_ROOT"), "w") as f:
        f.write(root + "\n")
    names = sorted(core.REGISTRY) if not a.families else a.families.split(",")
    if a.gen == "v1":
        names = [n for n in names if core.REGISTRY[n].generation == "v1"]
    want = plan(a.gen, names, a)
    for held in (DEV_FAMILIES if a.gen == "v1" else DEV_HARD_FAMILIES if a.gen == "v2" else []):
        assert held in core.REGISTRY, held

    results, failures = [], []
    seen_sig = set()
    next_seed = {k: 0 for k in want}
    have = collections.Counter()
    got_seeds = collections.defaultdict(list)

    def fam_is_p3_probe(key):
        return key[1] == "dev_infeasible" and core.REGISTRY[key[0]].generation == "p3"

    with Pool(a.workers) as pool:
        for rnd in range(8 if a.gen == "p3r2" else 4):  # top-up rounds replace failures / duplicates
            jobs = []
            for (n, split), (target, side, held, base) in want.items():
                fam = core.REGISTRY[n]
                missing = target - have[(n, split)]
                if missing <= 0:
                    continue
                k = missing + (2 if rnd else 0)
                if fam.pair and split == "dev_infeasible":
                    if rnd and fam.generation == "infeasible":  # H5: exactly one pair per pattern (fixed seeds)
                        continue
                    if fam.generation == "infeasible":
                        seeds = list(range(len(PATTERNS)))
                    elif not rnd:
                        seeds = list(range(target))
                    else:  # h5c top-up: a duplicate pair is replaced by another seed of the SAME probe scenario
                        npr = len(fam.PROBE)
                        per = collections.Counter(sd % npr for sd in got_seeds[(n, split)])
                        b0 = ((target + rnd * 1000) // npr + 1) * npr   # b0 % npr == 0, so seed % npr == scenario index
                        seeds = [b0 + j * npr + i for i in range(npr) for j in range(4) if per[i] < target // npr]
                        # gen order matters: the first accepted seed per short scenario wins

                elif a.gen == "p3r2" and rnd:   # scenario-balanced top-up: seed - R2_SEED_BASE = scenario index mod n
                    npr = len(fam.TRAIN_R2)
                    per = collections.Counter((sd - R2_SEED_BASE) % npr for sd in got_seeds[(n, split)])
                    b0 = R2_SEED_BASE + ((target + rnd * 1000) // npr + 1) * npr
                    seeds = [b0 + j * npr + i for i in range(npr) for j in range(4) if per[i] < a.r2_pairs]
                else:
                    seeds = list(range(base + next_seed[(n, split)], base + next_seed[(n, split)] + k))
                    next_seed[(n, split)] += k
                jobs += [(n, split, s, root, side, held) for s in seeds]
            if not jobs:
                break
            for r in pool.imap(gen_one, jobs, chunksize=2):
                if not r["ok"]:
                    failures.append(r)
                    continue
                key = (r["items"][0]["family"], r["items"][0]["split"])
                sigs = [it["sig"] for it in r["items"]]
                if any(sg in seen_sig for sg in sigs) or have[key] >= want[key][0]:
                    for it in r["items"]:
                        shutil.rmtree(it["dir"], ignore_errors=True)
                    continue
                if a.gen == "p3r2":
                    npr = len(core.REGISTRY[key[0]].TRAIN_R2)
                    per = collections.Counter((sd - R2_SEED_BASE) % npr for sd in got_seeds[key])
                    if per[(r["seed"] - R2_SEED_BASE) % npr] >= a.r2_pairs:
                        for it in r["items"]:
                            shutil.rmtree(it["dir"], ignore_errors=True)
                        continue
                if fam_is_p3_probe(key):
                    npr = len(core.REGISTRY[key[0]].PROBE)
                    per = collections.Counter(sd % npr for sd in got_seeds[key])
                    if per[r["seed"] % npr] >= want[key][0] // npr:
                        for it in r["items"]:
                            shutil.rmtree(it["dir"], ignore_errors=True)
                        continue
                got_seeds[key].append(r["seed"])
                seen_sig.update(sigs)
                have[key] += 1
                results += r["items"]
    manifest = []
    for r in sorted(results, key=lambda x: (x["family"], x["split"], x["id"])):
        with open(os.path.join(r["dir"], "task.json")) as f:
            task = json.load(f)
        m = task["cua22"]
        size, nfiles = dir_size(r["dir"])
        e = {"id": task["id"], "family": m["family"], "split": m["split"], "domain": m["domain"], "apps": m["apps"],
             "skills": m["skills"], "difficulty": m["difficulty"], "est_steps": m["est_steps"],
             "dev_family": bool(m.get("dev_family")), "requires_ext_metrics": m["requires_ext_metrics"],
             "offline_checkable": m["offline_checkable"], "vm_oracle_kind": m["vm_oracle_kind"],
             "generation": m.get("generation", "v1"), "size_bytes": size, "n_files": nfiles,
             "instruction": task["instruction"], "task_dir": os.path.relpath(r["dir"], root)}
        for k in ("infeasible", "pattern", "twin_id", "twin_of", "h5_half", "scenario", "hard_kind", "probe", "eval_only"):
            if k in m:
                e[k] = m[k]
        manifest.append(e)
    manifest = sorted(keep_entries + manifest, key=lambda e: (e["family"], e["split"], e["id"]))
    layout.write_layout(root, manifest)
    with open(os.path.join(root, "generation_failures.json"), "w") as f:
        json.dump(failures, f, indent=1)
    cnt = collections.Counter(e["split"] for e in manifest)
    print(json.dumps({"tasks": len(manifest), "by_split": cnt, "families": len({e["family"] for e in manifest}),
                      "failures": len(failures), "bytes": sum(e["size_bytes"] for e in manifest)}, default=str))
    short = [(k, v[0], have[k]) for k, v in want.items() if have[k] < v[0]]
    if short:
        print("SHORT (family, split, wanted, have):", short)
    for fl in failures[:6]:
        print("FAIL", fl["family"], fl["err"][-900:])


if __name__ == "__main__":
    main()
