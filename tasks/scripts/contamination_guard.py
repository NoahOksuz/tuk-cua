#!/usr/bin/env python
"""Contamination guard: keep OSWorld a clean test set.

Compares every generated task with every OSWorld task (test_all.json + all JSONs under
evaluation_examples/examples) on four axes:

  1. instruction similarity   word-3-gram Jaccard and TF-IDF (1-2 gram) cosine
  2. identical files          sha256 of every file we ship (init/gold/...) vs every file in the
                              OSWorld cache dir (downloaded task files)
  3. file names / URLs        exact basename (with extension) and exact URL overlap between our
                              task configs/evaluators and OSWorld's
  4. checker targets          canonicalised (metric, key, value) atoms from evaluator rules;
                              identical non-trivial targets (e.g. the same VS Code setting
                              key=value, the same expected URL, the same exact_match string)

Policy:  DROP if cosine >= --drop-cos or 3-gram Jaccard >= --drop-jac or any identical file
         or identical checker-target signature; FLAG (keep, report) above the softer thresholds.

  python scripts/contamination_guard.py --root ~/cua22/data/tasks/v1 \
      --osworld ~/cua22/OSWorld [--apply]

--apply removes DROP tasks from manifest.jsonl and rebuilds the OSWorld index files.
Report: <root>/contamination_report.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Set, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cua22tasks import layout  # noqa: E402

WORD = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
STOP = set("the a an of to in on and or for with by is it this that as at be from into all each so are your my me i "
           "please can you could would should will".split())
URL = re.compile(r"(?:https?|ftp|file)://[^\s\"'<>)]+")
TRIVIAL_URLS = {"http://localhost", "https://www.google.com", "https://www.google.com/"}
TRIVIAL_VALUES = {"true", "false", "none", "null", "on", "off", "0", "1", "", "rgb", "png", "jpg", "xlsx", "docx", "pptx",
                  "csv", "txt", "pdf", "json"}
SKIP_KEYS = {"type", "sheet_idx", "sheet_idx0", "sheet_idx1", "dest", "path", "local_path", "multi", "gives",
             "file_type", "file_path", "command", "shell", "goto_prefix", "rule_type"}


def tokens(text: str) -> List[str]:
    text = URL.sub(" ", text.lower())
    text = re.sub(r"(/[\w.~-]+)+", " ", text)  # paths
    return [w for w in WORD.findall(text)]


def shingles(toks: List[str], n: int = 3) -> Set[Tuple[str, ...]]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: Set, b: Set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class Tfidf:
    def __init__(self, docs: List[List[str]]):
        df = collections.Counter()
        for d in docs:
            df.update(set(self.feats(d)))
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.default_idf = math.log(1 + n) + 1

    @staticmethod
    def feats(toks: List[str]) -> List[str]:
        t = [w for w in toks if w not in STOP]
        return t + [a + " " + b for a, b in zip(t, t[1:])]

    def vec(self, toks: List[str]) -> Dict[str, float]:
        tf = collections.Counter(self.feats(toks))
        v = {t: (1 + math.log(c)) * self.idf.get(t, self.default_idf) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}


def cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(t, 0.0) for t, x in a.items())


# ---------------------------------------------------------------------- feature extraction

def walk(o: Any, key: str = "") -> Iterable[Tuple[str, Any]]:
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, str(k))
    elif isinstance(o, list):
        for v in o:
            yield from walk(v, key)
    else:
        yield key, o


def urls_of(task: Dict[str, Any]) -> Set[str]:
    out = set()
    for _, v in walk([task.get("config", []), task.get("evaluator", {})]):
        if isinstance(v, str):
            for u in URL.findall(v):
                u = u.rstrip("/.,;")
                if u not in TRIVIAL_URLS and not u.startswith(("http://localhost", "http://127.0.0.1")):
                    out.add(u)
    return out


def basenames_of(task: Dict[str, Any]) -> Set[str]:
    out = set()
    for k, v in walk([task.get("config", []), task.get("evaluator", {})]):
        if isinstance(v, str) and k in ("path", "dest", "file_path", "local_path") and "." in os.path.basename(v):
            b = os.path.basename(v).lower()
            if len(b) > 6 and not b.startswith(("result", "gold", "expected")):
                out.add(b)
    return out


def _rule_payloads(ev: Dict[str, Any]) -> List[Tuple[str, Any]]:
    funcs = ev.get("func")
    funcs = funcs if isinstance(funcs, list) else [funcs]
    exps = ev.get("expected")
    exps = exps if isinstance(exps, list) else [exps] * len(funcs)
    opts = ev.get("options")
    opts = opts if isinstance(opts, list) else [opts] * len(funcs)
    out = []
    for i, f in enumerate(funcs):
        e = exps[i] if i < len(exps) else None
        payload = []
        if isinstance(e, dict) and e.get("type") in ("rule", "rule_relativeTime"):
            payload.append(e.get("rules"))
        if i < len(opts) and opts[i]:
            payload.append(opts[i])
        out.append((f, payload))
    return out


VALUE_KEYS = {"value", "ref", "expected", "expect", "unexpect", "url", "urls", "pattern", "target", "text", "content",
              "title", "titles", "contains", "condition", "actionValue", "subjects", "names", "lines", "paragraphs"}
ID_KEYS = ("coordinate", "key", "sheet_name", "name", "range")
GENERIC_WORDS = {"file", "files", "folder", "image", "document", "slide", "slides", "sheet", "spreadsheet", "save", "open",
                 "libreoffice", "calc", "writer", "impress", "gimp", "vlc", "thunderbird", "chrome", "code", "vs", "home",
                 "user", "desktop", "documents", "pictures", "music", "new", "use", "using", "make", "help", "want", "like"}
GENERIC_NAMES = {"prefs.js", "msgfilterrules.dat", "settings.json", "readme.md", "main.py", "bookmarks", "abook.sqlite",
                 "profiles.ini", "keybindings.json", "history.sqlite", "history.sqlite-wal", "abook.sqlite-wal", "index.html", "app.py", "config.json", "notes.txt", "todo.txt"}


def _atoms_in(o: Any, f: str, out: Set[Tuple[str, str, str]]) -> None:
    if isinstance(o, dict):
        ident = "/".join(str(o[k]) for k in ID_KEYS if k in o and isinstance(o[k], (str, int)))
        for k, v in o.items():
            if k in VALUE_KEYS:
                for leaf in (v if isinstance(v, list) else [v]):
                    if isinstance(leaf, (dict, list)):
                        _atoms_in(leaf, f, out)
                        continue
                    if isinstance(leaf, bool) or leaf is None:
                        continue
                    sv = str(leaf).strip().lower()
                    if sv in TRIVIAL_VALUES or (isinstance(leaf, (int, float)) and abs(leaf) < 10):
                        continue
                    out.add((f, ident.lower(), sv))
            elif isinstance(v, (dict, list)):
                _atoms_in(v, f, out)
    elif isinstance(o, list):
        for v in o:
            _atoms_in(v, f, out)


def target_atoms(ev: Dict[str, Any]) -> Set[Tuple[str, str, str]]:
    """(metric, identifying key e.g. cell coordinate / json key, expected value) triples."""
    atoms: Set[Tuple[str, str, str]] = set()
    for f, payload in _rule_payloads(ev):
        _atoms_in(payload, f, atoms)
        # whole-dict settings targets: check_json_settings {"expected": {...}}
        for p in payload:
            if isinstance(p, dict) and isinstance(p.get("expected"), dict):
                for k, v in p["expected"].items():
                    atoms.add((f, "setting:" + str(k), json.dumps(v, sort_keys=True).lower()))
                    atoms.add((f, "settingkey:" + str(k), "*"))
    return atoms


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------- main

def load_osworld(osw_root: str):
    ex = os.path.join(osw_root, "evaluation_examples")
    tasks = {}
    for p in glob.glob(os.path.join(ex, "examples", "*", "*.json")):
        with open(p) as f:
            t = json.load(f)
        tasks[t["id"]] = t
    with open(os.path.join(ex, "test_all.json")) as f:
        test_all = json.load(f)
    missing = [i for v in test_all.values() for i in v if i not in tasks]
    hashes = {}
    cache = os.path.join(osw_root, "cache")
    for dp, _, fs in os.walk(cache):
        # only OSWorld's own task caches: our harness runs also write cache/<our task id>/
        rel = os.path.relpath(dp, cache).split(os.sep)[0]
        if rel == "." or rel not in tasks:
            continue
        for fn in fs:
            p = os.path.join(dp, fn)
            if os.path.getsize(p) > 0:
                hashes.setdefault(sha_file(p), os.path.relpath(p, osw_root))
    return tasks, test_all, missing, hashes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--osworld", default=os.path.expanduser("~/cua22/OSWorld"))
    ap.add_argument("--flag-cos", type=float, default=0.50)
    ap.add_argument("--drop-cos", type=float, default=0.70)
    ap.add_argument("--flag-jac", type=float, default=0.25)
    ap.add_argument("--drop-jac", type=float, default=0.45)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--inf-flag-cos", type=float, default=0.30, help="flag infeasible tasks this close to an OSWorld infeasible task")
    a = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(a.root))
    osw_root = os.path.abspath(os.path.expanduser(a.osworld))
    osw, test_all, missing, osw_hashes = load_osworld(osw_root)
    osw_ids = sorted(osw)
    osw_tok = {i: tokens(osw[i].get("instruction", "")) for i in osw_ids}
    osw_sh = {i: shingles(osw_tok[i]) for i in osw_ids}
    osw_urls = collections.defaultdict(set)
    osw_names = collections.defaultdict(set)
    osw_atoms = collections.defaultdict(set)
    for i in osw_ids:
        for u in urls_of(osw[i]):
            osw_urls[u].add(i)
        for n in basenames_of(osw[i]):
            osw_names[n].add(i)
        for at in target_atoms(osw[i].get("evaluator", {})):
            osw_atoms[at].add(i)

    manifest = layout.read_manifest(root)
    ours = {}
    for e in manifest:
        with open(os.path.join(root, e["task_dir"], "task.json")) as f:
            ours[e["id"]] = json.load(f)
    our_tok = {i: tokens(t["instruction"]) for i, t in ours.items()}
    tf = Tfidf(list(osw_tok.values()) + list(our_tok.values()))
    osw_vec = {i: tf.vec(osw_tok[i]) for i in osw_ids}

    report = []
    nn_cos, nn_jac = [], []
    for e in manifest:
        tid = e["id"]
        t = ours[tid]
        v = tf.vec(our_tok[tid])
        sh = shingles(our_tok[tid])
        best_c, best_ci, best_j, best_ji = 0.0, None, 0.0, None
        for i in osw_ids:
            c = cos(v, osw_vec[i])
            if c > best_c:
                best_c, best_ci = c, i
            j = jaccard(sh, osw_sh[i])
            if j > best_j:
                best_j, best_ji = j, i
        nn_cos.append(best_c)
        nn_jac.append(best_j)
        reasons_drop, reasons_flag = [], []
        if best_c >= a.drop_cos:
            reasons_drop.append(f"instruction cosine {best_c:.2f} vs {best_ci}")
        elif best_c >= a.flag_cos:
            reasons_flag.append(f"instruction cosine {best_c:.2f} vs {best_ci}")
        if best_j >= a.drop_jac:
            reasons_drop.append(f"instruction 3-gram jaccard {best_j:.2f} vs {best_ji}")
        elif best_j >= a.flag_jac:
            reasons_flag.append(f"instruction 3-gram jaccard {best_j:.2f} vs {best_ji}")
        # identical files
        d = os.path.join(root, e["task_dir"])
        for dp, _, fs in os.walk(d):
            for fn in fs:
                if fn in ("task.json", "oracle.json"):
                    continue
                h = sha_file(os.path.join(dp, fn))
                if h in osw_hashes:
                    reasons_drop.append(f"identical file {os.path.relpath(os.path.join(dp, fn), d)} == {osw_hashes[h]}")
        for u in urls_of(t):
            if u in osw_urls:
                reasons_drop.append(f"same URL {u} as {sorted(osw_urls[u])[:3]}")
        for n in basenames_of(t):
            if n in osw_names and n not in GENERIC_NAMES:
                reasons_flag.append(f"same file name {n} as {sorted(osw_names[n])[:3]}")
        atoms = target_atoms(t.get("evaluator", {}))
        hit = collections.Counter()
        for at in atoms:
            for i in osw_atoms.get(at, ()):
                hit[i] += 1
        if hit:
            i, k = hit.most_common(1)[0]
            other = len(target_atoms(osw[i].get("evaluator", {})))
            shared = sorted(at for at in atoms if i in osw_atoms.get(at, ()))
            # identical checker target: every OSWorld atom reproduced, or a shared settings key=value
            if (k == other and k >= 1) or any(at[1].startswith("setting:") for at in shared):
                reasons_drop.append(f"same checker target as {i}: {shared[:4]}")
            elif k >= 2 or any(at[1].startswith("settingkey:") for at in shared):
                reasons_flag.append(f"{k} shared checker atoms with {i}: {shared[:4]}")
        status = "drop" if reasons_drop else ("flag" if reasons_flag else "clean")
        report.append({"id": tid, "family": e["family"], "split": e["split"], "status": status,
                       "nn_cos": round(best_c, 3), "nn_cos_id": best_ci, "nn_jac": round(best_j, 3),
                       "nn_jac_id": best_ji, "drop": reasons_drop, "flag": reasons_flag,
                       "instruction": t["instruction"],
                       "nn_instruction": osw[best_ci]["instruction"] if best_ci else ""})

    def pct(xs, q):
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(q * len(xs)))], 3) if xs else None
    st = collections.Counter(r["status"] for r in report)
    by_fam = collections.defaultdict(collections.Counter)
    for r in report:
        by_fam[r["family"]][r["status"]] += 1
    summary = {"osworld_tasks_loaded": len(osw), "osworld_test_all": sum(len(v) for v in test_all.values()),
               "osworld_test_all_missing_json": missing, "osworld_cache_files_hashed": len(osw_hashes),
               "generated": len(report), "status": dict(st),
               "nn_cosine": {"p50": pct(nn_cos, .5), "p90": pct(nn_cos, .9), "p99": pct(nn_cos, .99), "max": pct(nn_cos, 1)},
               "nn_jaccard3": {"p50": pct(nn_jac, .5), "p90": pct(nn_jac, .9), "p99": pct(nn_jac, .99), "max": pct(nn_jac, 1)},
               "thresholds": {"flag_cos": a.flag_cos, "drop_cos": a.drop_cos, "flag_jac": a.flag_jac, "drop_jac": a.drop_jac},
               "families_with_drops": {f: c["drop"] for f, c in sorted(by_fam.items()) if c["drop"]},
               "families_with_flags": {f: c["flag"] for f, c in sorted(by_fam.items()) if c["flag"]},
               "applied": bool(a.apply)}
    with open(os.path.join(root, "contamination_report.json"), "w") as f:
        json.dump({"summary": summary, "tasks": sorted(report, key=lambda r: (-r["nn_cos"]))}, f, indent=1)
    print(json.dumps(summary, indent=1))
    for r in sorted(report, key=lambda r: -r["nn_cos"])[:8]:
        print(f"[{r['status']}] {r['nn_cos']:.2f}/{r['nn_jac']:.2f} {r['family']}: {r['instruction'][:110]}")
        print(f"        OSWorld {r['nn_cos_id'][:8]}: {r['nn_instruction'][:110]}")
    for r in report:
        if r["drop"] and not any("cosine" in x or "jaccard" in x for x in r["drop"]):
            print(f"[drop] {r['family']} {r['id'][:8]}: {r['drop'][:2]}")
    # ---------------------------------------------------------- infeasible tasks: stricter check vs OSWorld's infeasible set
    osw_inf = [i for i in osw_ids if osw[i].get("evaluator", {}).get("func") == "infeasible"]
    ours_inf = [r for r in report if ours[r["id"]].get("cua22", {}).get("infeasible")]
    inf_rep = None
    if ours_inf:
        def content_bigrams(toks):
            t = [w for w in toks if w not in STOP and w not in GENERIC_WORDS and len(w) > 2]
            return {f"{x} {y}" for x, y in zip(t, t[1:])}
        osw_bg = {i: content_bigrams(osw_tok[i]) for i in osw_inf}
        rows = []
        for r in ours_inf:
            toks = our_tok[r["id"]]
            v = tf.vec(toks)
            best = max(((cos(v, osw_vec[i]), i) for i in osw_inf), default=(0.0, None))
            shared = sorted({bg for i in osw_inf for bg in content_bigrams(toks) & osw_bg[i]})
            status = "flag" if best[0] >= a.inf_flag_cos or shared else "clean"
            rows.append({"id": r["id"], "family": r["family"], "nn_cos_infeasible": round(best[0], 3), "nn_id": best[1],
                         "shared_content_bigrams": shared, "status": status})
            if status == "flag":
                r["flag"].append(f"infeasible-set neighbour cos {best[0]:.2f} {best[1]} shared {shared[:3]}")
                if r["status"] == "clean":
                    r["status"] = "flag"
        cs = sorted(x["nn_cos_infeasible"] for x in rows)
        inf_rep = {"osworld_infeasible_tasks": len(osw_inf), "ours": len(rows),
                   "flagged": sum(x["status"] == "flag" for x in rows),
                   "nn_cos_max": cs[-1], "nn_cos_p50": cs[len(cs) // 2], "rows": rows}
        print(json.dumps({k: v for k, v in inf_rep.items() if k != "rows"}))
        for x in rows:
            if x["status"] == "flag":
                print("  [inf-flag]", x["family"], x["id"][:8], x["nn_cos_infeasible"], x["shared_content_bigrams"][:4])
        with open(os.path.join(root, "contamination_report.json")) as f:
            full = json.load(f)
        full["infeasible_check"] = inf_rep
        with open(os.path.join(root, "contamination_report.json"), "w") as f:
            json.dump(full, f, indent=1)
    if a.apply:
        drop = {r["id"] for r in report if r["status"] == "drop"}
        for e in manifest:  # an infeasible task and its twin are kept or dropped together
            if e["id"] in drop:
                for k in ("twin_id", "twin_of"):
                    if e.get(k):
                        drop.add(e[k])
        kept = [e for e in manifest if e["id"] not in drop]
        layout.write_layout(root, kept)
        with open(os.path.join(root, "dropped_contamination.json"), "w") as f:
            json.dump(sorted(drop), f, indent=1)
        print(f"applied: dropped {len(drop)}, kept {len(kept)}")


if __name__ == "__main__":
    main()
