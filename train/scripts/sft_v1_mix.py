#!/usr/bin/env python3
"""P2 SFT-v1 mix builder (strategy §3.4). Dataset-v1 only: local teacher Holo4-27B (NVFP4, :18082) and local
student Holo-3.1-4B; nothing from the H Models API, OSWorld, checkpoint evaluations, the relabel set or
Hcompany/trajectories.

  python3 scripts/sft_v1_mix.py pools --out ~/cua22/p2/mix_v1      # episodes -> stores -> step pools (+ teacher order)
  python3 scripts/sft_v1_prefilter.py --pools ~/cua22/p2/mix_v1 ... # student-agreement prefilter of teacher steps
  python3 scripts/sft_v1_mix.py build --out ~/cua22/p2/mix_v1 --name full --n-total 15000
  python3 scripts/sft_v1_mix.py build --out ~/cua22/p2/mix_v1 --name pilot --n-total 6000
  # full SFT-v1 on dataset v1.1 (option b + plan A): see scripts/sft_v1_1_recipe.py
  python3 scripts/sft_v1_mix.py pools --out ~/cua22/p2/mix_v1_1 --fix-runs --trim-add-slide --release-manifest ...
  python3 scripts/sft_v1_mix.py build --out ~/cua22/p2/mix_v1_1 --name full --recipe v1_1

Shares (§3.4): 55% teacher-verified steps on train tasks the student failed (student attempt 1 or 2 < 1; teacher
attempt 1 or 2 verified, score >= 1), prefiltered by student agreement (agreeing steps dropped except a 20% sample);
10% infeasible-set episodes on infeasible tasks (search steps + final declaration; terminal steps first); 10% their
feasible twins; 15% the student's own verified successes (sample weight 0.5; one episode per task); 10% grounding
replay from the 145.6k mix with the agent's system prompt and tools (as H7). Infeasible-set data comes from the
600-task infeasible-set TRAIN split only (H5 = dev_infeasible is a gate set); verified teacher episodes first,
then verified student episodes (weight 0.5, the student-sample rule). A share that runs short is filled with
teacher steps (logged in the report). The pilot is a prefix of the full mix's per-share orders, so pilot ⊂ full.

Every sample is a ONE-step request exactly as the agent sent it (cua22_traj rebuild, verified at ingest against the
logged request), rendered later with the student's chat template. Only change: the system prompt's
"Max budget: N steps." is set to 50 (teacher_collect caps are < 50; protocol P inference uses 50). After that the
system prompt must equal the student's inference prompt up to the date line, and the tools must be identical, or
the sample is dropped (counted in the report).

Exclusions (episode level, first reason wins, all logged in episodes.jsonl): OSWorld task ids (hard failure if one
reaches a mix); tasks not in the v1/v2 manifests; API presets (model *api*, base_url :18083 / hcompany); a model that
is not the run's expected local model; gate sets (v1 dev, v2 dev, v2 dev_hard and its 4 families in any split, v2
dev_infeasible = H5, any family with dev_family, plus --gate-ids files); P1 held families (checker audit); the 11
P0-excluded Thunderbird/VS Code ids; split != train; P0 H4 episodes on tasks that P1 re-triaged (config changed).
Runs used are listed in RUNS; p0_h5_teacher, p0_h7_eval, p0_h8_fast, p0/relabel, p1_hapi_*, p1_hyb_* and every
OSWorld baseline run are never read.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys

HOME = os.path.expanduser("~")
ORCH = f"{HOME}/cua22/build/orchestrate"
RUNS_DIR = f"{HOME}/cua22/runs"
TASKS = f"{HOME}/cua22/data/tasks"
TEACHER, STUDENT = "holo4-27b", "holo-3.1-4b"

# (run, result subdir, role). Order matters only for the student dedupe (earlier = preferred).
RUNS = [("p1_teacher", "a1", "teacher"), ("p1_teacher", "a2", "teacher"), ("p1_tb_teacher", "a1", "teacher"),
        ("p0_h4_teacher", "", "teacher"),
        ("p1_triage", "s0", "student"), ("p1_triage_v2", "s0", "student"),
        ("p0_h4_student", "s0", "student"), ("p0_h4_student", "s1", "student")]
# checker-fix re-runs (graded with the fixed configs in data/tasks_tbfix2 / tasks_impfix; pools --fix-runs): a
# verified fix re-run supersedes every other teacher episode of its task
RUNS_FIX = [("p1_teacher", "tbfix_a1", "teacher"), ("p1_teacher", "tbfix_a2", "teacher"),
            ("p1_teacher", "impfix_a1", "teacher"), ("p1_teacher", "impfix_a2", "teacher")]
FIX_SUB = re.compile(r"^(tbfix|impfix)_a\d+$")
# H Company API teacher (hosted Holo4-27B FP8; dataset-v1.1 onwards): result model dir holo4-27b-api, served model
# holo4-27b-api (the server's :18083 proxy). pools --hapi: every (run, sub) of the release manifest that holds such
# episodes is read as teacher data, tagged meta.teacher_source = "hapi" (local: "local")
HAPI_MODEL = "holo4-27b-api"
FORBIDDEN_RUN = re.compile(r"^(p1_hapi|p1_hyb|p0_h5_teacher|p0_h7_eval|p0_h8_fast|p0_h9|relabel)")
GATE_SPLITS = {"dev", "dev_hard", "dev_infeasible"}
GATE_FAMILIES = {"calc_pivot_summary", "long_impress_build", "impress_table_slide", "multi_mail_to_calc"}
SHARES = [("teacher", 0.55), ("infeasible", 0.10), ("twin", 0.10), ("student_self", 0.15), ("grounding", 0.10)]
BUDGET_RE = re.compile(r"Max budget: \d+ steps\.")


def join_tool_text_parts(messages):
    """vLLM (the student server) flattens a tool message whose content is only text parts into one string joined
    with "\n" before the chat template runs; the template itself concatenates parts with no separator. A tool
    response whose screenshot was evicted ("[screenshot evicted]") is such a message, so render it the way the
    student sees it at inference: one text part, parts joined with "\n". User messages are not flattened by vLLM."""
    n = 0
    for m in messages:
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, list) and len(c) > 1 and all(x.get("type") == "text" for x in c):
            m["content"] = [{"type": "text", "text": "\n".join(x["text"] for x in c)}]
            n += 1
    return n
DATE_RE = re.compile(r"The current date is [^.\n]*\.")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def hfrac(key: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def manifests():
    m = {}
    for v in ("v1", "v2"):
        for line in open(f"{TASKS}/{v}/manifest.jsonl"):
            if line.strip():
                r = json.loads(line)
                m[r["id"]] = dict(r, set=v)
    return m


def osworld_ids():
    return {os.path.basename(p)[:-5] for p in glob.glob(f"{HOME}/cua22/OSWorld/evaluation_examples/**/*.json",
                                                       recursive=True)}


def gate_ids(man, extra_files):
    """Task ids of the P2 gate sets (derived from the manifests) plus any id files given by the eval lead."""
    fam_dev = {r["family"] for r in man.values() if r.get("dev_family")}
    ids = {t for t, r in man.items() if r["split"] in GATE_SPLITS or r["family"] in GATE_FAMILIES
           or r["family"] in fam_dev}
    for f in extra_files or []:
        ids |= read_ids(f)
    return ids, fam_dev | GATE_FAMILIES


def read_ids(path):
    """Task ids from a JSON file ({domain: [ids]}, [ids] or {id: ...}) or a text file (one id per line, # comments)."""
    txt = open(path).read()
    try:
        obj = json.loads(txt)
    except ValueError:
        return {l.split("#")[0].strip().split()[0] for l in txt.splitlines() if l.split("#")[0].strip()}
    out = set()

    def walk(o):
        if isinstance(o, str):
            out.add(o)
        elif isinstance(o, list):
            for x in o:
                walk(x)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
    walk(obj)
    return {x for x in out if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", x)}


def release_episodes(path):
    """{(run, sub, task_id)} of a dataset_export release manifest (episode keys run/<sub|main>/task_id)."""
    m = json.load(open(path))
    out = set()
    for k in m["episodes"]:
        run, sub, tid = k.split("/")
        out.add((run, "" if sub == "main" else sub, tid))
    return out, {"version": m.get("version"), "created_utc": m.get("created_utc"), "n_episodes": len(m["episodes"]),
                 "manifest": os.path.abspath(path), "manifest_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                 "exporter": m.get("exporter")}


def hapi_runs(release, runs):
    """(run, sub, "teacher") of every result tree with H-API teacher episodes that the release includes."""
    have, out = {(r, s) for r, s, _ in runs}, []
    for r, s in sorted({(r, s) for r, s, _ in release}):
        if (r, s) in have:
            continue
        if os.path.isdir(os.path.join(results_root(r, s), "pyautogui/screenshot", HAPI_MODEL)):
            out.append((r, s, "teacher"))
    return out


def held_families():
    p = f"{HOME}/cua22/p1/feeder_hold_families.txt"
    return {l.split("#")[0].strip() for l in open(p) if l.split("#")[0].strip()} if os.path.exists(p) else set()


def p0_excluded():
    return set(open(f"{HOME}/cua22/p0/exclude_tasks.txt").read().split())


def results_root(run, sub):
    return os.path.join(RUNS_DIR, run, "results", sub) if sub else os.path.join(RUNS_DIR, run, "results")


# ----------------------------------------------------------------------------- episodes

def scan_episodes(man, gate, gate_fams, osw, release=None, runs=None, hapi=False):
    runs = runs or RUNS
    held, p0x = held_families(), p0_excluded()
    # tasks P1 re-triaged: their P0 H4 episodes ran on an older task config / checker
    retriaged = set()
    for run, sub, role in runs:
        if run.startswith("p1_triage"):
            retriaged |= {os.path.basename(os.path.dirname(p)) for p in
                          glob.glob(os.path.join(results_root(run, sub), "pyautogui/screenshot/*/*/*/result.txt"))}
    eps = []
    for run, sub, role in runs:
        assert not FORBIDDEN_RUN.match(run) or (hapi and run.startswith("p1_hapi")), run
        want = TEACHER if role == "teacher" else STUDENT
        for rp in sorted(glob.glob(os.path.join(results_root(run, sub), "pyautogui/screenshot/*/*/*/result.txt"))):
            td = os.path.dirname(rp)
            parts = td.split(os.sep)
            model_dir, domain, tid = parts[-3], parts[-2], parts[-1]
            try:
                score = float(open(rp).read().strip() or 0)
            except ValueError:
                score = 0.0
            try:
                st = json.load(open(os.path.join(td, "agent_request_static.json")))
            except (OSError, ValueError):
                st = {}
            m = man.get(tid)
            e = {"key": f"{run}/{sub}/{domain}/{tid}", "run": run, "sub": sub, "role": role, "domain": domain,
                 "task_id": tid, "score": score, "task_dir": td, "model": st.get("model"),
                 "base_url": st.get("base_url"), "split": m and m["split"], "family": m and m["family"],
                 "set": m and m["set"], "infeasible_set": bool(m and m.get("generation") == "infeasible"),
                 "infeasible": bool(m and m.get("infeasible"))}
            bu = (st.get("base_url") or "").lower()
            if tid in osw:
                r = "osworld_task"
            elif release is not None and (run, sub, tid) not in release:
                r = "not_in_release"
            elif m is None:
                r = "not_in_manifest"
            elif (hapi and role == "teacher" and model_dir == HAPI_MODEL and st.get("model") == HAPI_MODEL
                  and (release is None or (run, sub, tid) in release)):
                e["source"] = "hapi"
                r = None if tid not in gate else "gate_set"
                if r is None and m["family"] in held:
                    r = "held_family"
                elif r is None and (tid in p0x or tid[:8] in p0x):
                    r = "p0_exclusion"
                elif r is None and m["split"] != "train":
                    r = "split_" + str(m["split"])
            elif "api" in (st.get("model") or "").lower() or ":18083" in bu or "hcompany" in bu:
                r = "api_preset"
            elif st.get("model") != want or model_dir != want:
                r = f"model_{st.get('model')}"
            elif tid in gate:
                r = "gate_set"
            elif m["family"] in held:
                r = "held_family"
            elif tid in p0x or tid[:8] in p0x:
                r = "p0_exclusion"
            elif m["split"] != "train":
                r = "split_" + str(m["split"])
            elif run.startswith("p0_h4") and tid in retriaged:
                r = "h4_stale_config"
            else:
                r = None
                if hapi and role == "teacher":
                    e["source"] = "local"
            e["excluded"] = r
            eps.append(e)
    if hapi:   # an H-API and a local episode under the same run/sub/task: the export's episode ids would collide
        local = {(e["run"], e["sub"], e["task_id"]) for e in eps if e["role"] == "teacher" and e.get("source") != "hapi"}
        for e in eps:
            if e.get("source") == "hapi" and not e["excluded"] and (e["run"], e["sub"], e["task_id"]) in local:
                e["excluded"] = "hapi_same_run_sub_task_as_local"
    return eps


def assign_shares(eps):
    """Share per kept episode (None = not used): teacher / infeasible / twin / student_self."""
    kept = [e for e in eps if not e["excluded"]]
    sfail, sseen = collections.defaultdict(bool), set()
    for e in kept:
        if e["role"] == "student":
            sseen.add(e["task_id"])
            sfail[e["task_id"]] |= e["score"] < 1.0
    seen_self = set()
    for e in kept:
        e["share"] = None
        if e["score"] < 1.0:
            continue
        if e["infeasible_set"]:
            e["share"] = "infeasible" if e["infeasible"] else "twin"
        elif e["role"] == "teacher":
            if e["task_id"] in sseen and sfail[e["task_id"]]:
                e["share"] = "teacher"
        elif e["task_id"] not in seen_self:       # student: one verified episode per task
            seen_self.add(e["task_id"])
            e["share"] = "student_self"
    for e in eps:
        e.setdefault("share", None)
    return {"student_tasks_seen": len(sseen), "student_tasks_failed": sum(1 for t in sseen if sfail[t])}


# ----------------------------------------------------------------------------- stores and step samples

def ingest_and_convert(out, run, sub, log):
    name = f"{run}__{sub or 'root'}"
    store = os.path.join(out, "stores", name)
    samples = os.path.join(out, "stores", name + ".sft.jsonl")
    with open(log, "a") as lf:
        subprocess.run([sys.executable, "-m", "cua22_traj", "ingest", results_root(run, sub), "--store", store,
                        "--source", "p1" if run.startswith("p1") else "p0", "--run-name", run],
                       cwd=ORCH, check=True, stdout=lf, stderr=lf)
        # default filter = verified successes: format-verified, no loops, no parse errors, no final-step override
        subprocess.run([sys.executable, "-m", "cua22_traj", "sft-holo", "--store", store, "--out", samples,
                        "--keep-reasoning", "--arguments-format", "dict"], cwd=ORCH, check=True, stdout=lf, stderr=lf)
    tdir = {}
    for line in open(os.path.join(store, "trajectories.jsonl")):
        r = json.loads(line)
        tdir[r["traj_id"]] = r["task_dir"]
    return samples, tdir


def inference_static():
    """System prompt and tools of the student's own protocol-P triage run (= inference layout)."""
    p = sorted(glob.glob(os.path.join(results_root("p1_triage", "s0"),
                                      "pyautogui/screenshot/*/*/*/agent_request_static.json")))[0]
    st = json.load(open(p))
    assert st["model"] == STUDENT and st["config"]["max_steps"] == 50 and st["config"]["max_images"] == 3
    return st


def supersede_by_fix_reruns(eps):
    """A task with a verified teacher episode from a checker-fix re-run (tbfix_*/impfix_*, graded with the fixed
    config) keeps only that episode: every other teacher episode of the task is excluded (old config / old
    instruction, e.g. impress_add_slide demos with the dash-repair detour)."""
    fixed = {e["task_id"] for e in eps if e["role"] == "teacher" and FIX_SUB.match(e["sub"] or "")
             and not e["excluded"] and e["score"] >= 1.0}
    seen = set()
    for e in sorted(eps, key=lambda x: (x["sub"] or "")):          # deterministic: impfix_a1 < impfix_a2 < tbfix_a1
        if e["role"] != "teacher" or e["excluded"] or e["task_id"] not in fixed:
            continue
        if FIX_SUB.match(e["sub"] or "") and e["score"] >= 1.0 and e["task_id"] not in seen:
            seen.add(e["task_id"])
            continue
        e["excluded"] = "superseded_by_fix_rerun"


ADD_SLIDE = "impress_add_slide"
BODY_WRITE = re.compile(r" (-|\u2013|\u2014) ")


def trim_add_slide(teacher_pool):
    """impress_add_slide demos collected with the old " - " bullets (not from impfix_*): keep the prefix up to and
    including the first write of the body text, the last Ctrl+S and the final answer; drop the dash-repair segment
    (audit 2026-12-06: 64% of those steps, with wrong beliefs in the reasoning)."""
    by = collections.defaultdict(list)
    for s in teacher_pool:
        if s["meta"].get("family") == ADD_SLIDE and not FIX_SUB.match(s["meta"].get("src_sub") or ""):
            by[s["meta"]["episode"]].append(s)
    drop, st = set(), collections.Counter()
    for e, steps in by.items():
        steps = sorted(steps, key=lambda s: s["meta"]["step"])
        first = None
        for s in steps:
            for c in s["messages"][-1].get("tool_calls") or []:
                f = c["function"]
                args = f.get("arguments") if isinstance(f.get("arguments"), dict) else {}
                if f["name"] in ("write_desktop", "write_at_desktop") and BODY_WRITE.search(str(args.get("content", ""))):
                    first = s["meta"]["step"]
                    break
            if first is not None:
                break
        st["add_slide_old_episodes"] += 1
        if first is None:
            st["add_slide_old_episodes_no_body_write_kept_whole"] += 1
            continue
        saves = [s["meta"]["step"] for s in steps if s["meta"]["step"] > first and any(
            c["function"]["name"] == "hotkey_desktop" and isinstance(c["function"].get("arguments"), dict)
            and [str(k).lower() for k in c["function"]["arguments"].get("keys") or []] == ["ctrl", "s"]
            for c in s["messages"][-1].get("tool_calls") or [])]
        keep = {s["meta"]["step"] for s in steps if s["meta"]["step"] <= first or s["meta"].get("is_terminal")}
        if saves:
            keep.add(saves[-1])
        for s in steps:
            if s["meta"]["step"] not in keep:
                drop.add(s["sample_id"])
        st["add_slide_old_steps_kept"] += len(keep & {s["meta"]["step"] for s in steps})
    st["add_slide_old_steps_dropped"] = len(drop)
    return [s for s in teacher_pool if s["sample_id"] not in drop], dict(st)


def cmd_pools(a):
    os.makedirs(os.path.join(a.out, "stores"), exist_ok=True)
    log = os.path.join(a.out, "pools.log")
    man, osw = manifests(), osworld_ids()
    assert not (osw & set(man)), "OSWorld ids in the task manifests"
    gate, gate_fams = gate_ids(man, a.gate_ids)
    release, rinfo = release_episodes(a.release_manifest) if a.release_manifest else (None, None)
    runs = RUNS + (RUNS_FIX if a.fix_runs else [])
    if a.hapi:
        assert release is not None, "pools --hapi needs --release-manifest"
        runs = runs + hapi_runs(release, runs)
    eps = scan_episodes(man, gate, gate_fams, osw, release, runs, hapi=a.hapi)
    if a.fix_runs:
        supersede_by_fix_reruns(eps)
    sinfo = assign_shares(eps)
    with open(os.path.join(a.out, "episodes.jsonl"), "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    by_dir = {e["task_dir"]: e for e in eps if e["share"]}
    ref = inference_static()
    ref_sys = DATE_RE.sub("DATE", ref["system_prompt"])
    stats = collections.Counter()
    pools = {k: [] for k, _ in SHARES if k != "grounding"}
    for run, sub, role in runs:
        if not os.path.isdir(results_root(run, sub)):
            continue
        if not any(e["run"] == run and e["sub"] == sub and e["share"] for e in eps):
            continue
        path, tdir = ingest_and_convert(a.out, run, sub, log)
        for line in open(path):
            s = json.loads(line)
            e = by_dir.get(tdir.get(s["meta"]["traj_id"]))
            if e is None:
                stats["steps_unused_episode"] += 1
                continue
            sysm = s["messages"][0]
            assert sysm["role"] == "system"
            new = BUDGET_RE.sub("Max budget: 50 steps.", sysm["content"])
            if new != sysm["content"]:
                stats["budget_line_rewritten"] += 1
                sysm["content"] = new
            if DATE_RE.sub("DATE", new) != ref_sys:
                stats["drop_system_prompt_mismatch"] += 1
                continue
            if s.get("tools") != ref["tools"]:
                stats["drop_tools_mismatch"] += 1
                continue
            stats["tool_msgs_text_joined"] += join_tool_text_parts(s["messages"])
            s["sample_id"] = f"{run}/{sub}/{s['sample_id']}"
            s["weight"] = 1.0 if role == "teacher" else 0.5
            s["meta"].update(kind=e["share"], share=e["share"], role=role, episode=e["key"], family=e["family"],
                             task_set=e["set"], split=e["split"], src_run=run, src_sub=sub)
            if "source" in e:                # meta.source (p0/p1, from the ingest) is kept
                s["meta"]["teacher_source"] = e["source"]
            pools[e["share"]].append(s)
            stats[f"steps_{e['share']}_{role}"] += 1
    if a.trim_add_slide:
        pools["teacher"], tstats = trim_add_slide(pools["teacher"])
        stats.update(tstats)
    # episodes whose steps all got dropped by the quality filter
    used = {s["meta"]["episode"] for p in pools.values() for s in p}
    for e in eps:
        if e["share"] and e["key"] not in used:
            stats[f"episodes_filtered_{e['share']}_{e['role']}"] += 1
    for k, p in pools.items():
        # order by a hash of the sample id: stable when the pools are rebuilt on more P1 data (new steps slot in,
        # existing ones keep their relative order, prefilter decisions stay valid)
        p.sort(key=lambda s: hfrac(s["sample_id"], a.seed))
        if k in ("infeasible", "twin"):
            # teacher before student, terminal (declaration / answer) steps first, then the search steps
            p.sort(key=lambda s: (s["meta"]["role"] != "teacher", not s["meta"].get("is_terminal")))
        with open(os.path.join(a.out, f"pool_{k}.jsonl"), "w") as f:
            for s in p:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "teacher_order.txt"), "w") as f:
        for s in pools["teacher"]:
            f.write(s["sample_id"] + "\n")
    rep = {"excluded": dict(collections.Counter(e["excluded"] or "kept" for e in eps)),
           "excluded_by_run": {f"{r}/{s}": dict(collections.Counter(e["excluded"] or "kept" for e in eps
                                                                    if e["run"] == r and e["sub"] == s))
                               for r, s, _ in runs},
           "episodes_by_share": dict(collections.Counter(f"{e['share']}_{e['role']}" for e in eps if e["share"])),
           "pool_steps": {k: len(v) for k, v in pools.items()}, "pool_tasks": {k: len({s["meta"]["task_id"] for s in v})
                                                                             for k, v in pools.items()},
           **sinfo, "stats": dict(stats), "gate_ids": len(gate), "gate_families": sorted(gate_fams),
           "osworld_ids": len(osw), "seed": a.seed, "release": rinfo, "gate_id_files": a.gate_ids,
           "fix_runs": a.fix_runs, "trim_add_slide": a.trim_add_slide,
           **({"hapi": True, "hapi_runs": [f"{r}/{s}" for r, s, _ in runs if any(
               e["run"] == r and e["sub"] == s and e.get("source") == "hapi" for e in eps)],
               "episodes_by_source": dict(collections.Counter(f"{e.get('source')}_{e['excluded'] or 'kept'}"
                                                              for e in eps if e["role"] == "teacher"))}
              if a.hapi else {}),
           "release_episodes_not_scanned": (len(release - {(e["run"], e["sub"], e["task_id"]) for e in eps})
                                            if release is not None else None)}
    json.dump(rep, open(os.path.join(a.out, "pools_report.json"), "w"), indent=1)
    print("POOLS", json.dumps(rep), flush=True)


# ----------------------------------------------------------------------------- build

def load_prefilter(paths):
    dec = {}
    for p in paths:
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                if r.get("agree") is not None:
                    dec[r["sample_id"]] = r
    return dec


def grounding_samples(n, seed, path, root, ref):
    """H7 recipe: agent-profile records (OS-Atlas Linux excluded), the student's system prompt and tools."""
    if n <= 0:
        return []
    sys_msg = {"role": "system", "content": ref["system_prompt"]}
    keys = []
    with open(path) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r.get("source", "").startswith("osatlas-linux") or r.get("profile") != "agent":
                continue
            keys.append((hfrac(r["id"], seed), i))
    keys.sort()
    want = {i for _, i in keys[:n]}
    order = {i: k for k, (_, i) in enumerate(keys[:n])}
    out = [None] * len(want)
    with open(path) as f:
        for i, line in enumerate(f):
            if i not in want:
                continue
            r = json.loads(line)
            msgs = [sys_msg]
            for m in r["messages"]:
                m = dict(m)
                if isinstance(m.get("content"), list):
                    m["content"] = [({"type": "image", "image": os.path.join(root, c["image"])}
                                     if c.get("type") == "image" else c) for c in m["content"]]
                msgs.append(m)
            out[order[i]] = {"sample_id": "gnd/" + r["id"], "messages": msgs, "tools": ref["tools"],
                             "chat_template_kwargs": {"enable_thinking": True}, "weight": 1.0,
                             "meta": {"kind": "grounding", "share": "grounding", "role": "grounding",
                                      "source": r.get("source")}}
    return out


def token_stats(mix, reasoning_weight):
    """Trained tokens per sample (text only; image tokens are never trained), split action / reasoning."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from transformers import AutoTokenizer
    from cuatrain import holo_format as H
    from cuatrain import modeling as M
    tok = AutoTokenizer.from_pretrained(M.resolve_model_path("Hcompany/Holo-3.1-4B"))
    tco, tcc = tok.convert_tokens_to_ids("<tool_call>"), tok.convert_tokens_to_ids("</tool_call>")
    out = []
    for s in mix:
        msgs = H.normalize_messages([dict(m) for m in s["messages"]])
        full = tok.apply_chat_template(msgs, tools=s["tools"], tokenize=False, enable_thinking=True)
        tail = full.rsplit("<|im_start|>assistant\n", 1)[1]
        ids = tok(tail, add_special_tokens=False)["input_ids"]
        end = ids.index(tok.convert_tokens_to_ids("<|im_end|>")) + 1
        act, inside = 0, False
        for t in ids[:end]:
            inside = inside or t == tco
            act += inside
            if t == tcc:
                inside = False
        act += 1  # <|im_end|>
        out.append((end, act, (end - act)))
    return out


def cmd_build(a):
    man, osw = manifests(), osworld_ids()
    gate, _ = gate_ids(man, a.gate_ids)
    ref = inference_static()
    pools = {k: [json.loads(l) for l in open(os.path.join(a.out, f"pool_{k}.jsonl"))]
             for k, _ in SHARES if k != "grounding"}
    extra = None
    if a.recipe == "v1_1":
        picked, short, pf, targets, extra = build_v1_1(a, pools, man, ref)
    else:
        assert a.n_total, "--n-total is required for the pilot recipe"
        picked, short, pf, targets = build_pilot(a, pools, ref)
    mix = [s for k, _ in SHARES for s in picked[k]]
    finish_build(a, mix, picked, short, pf, targets, man, osw, gate, ref, extra)


def build_pilot(a, pools, ref):
    """The pilot recipe (shares 55/10/10/15/10 of --n-total), unchanged."""
    targets = {k: int(round(f * a.n_total)) for k, f in SHARES}
    targets["teacher"] = a.n_total - sum(v for k, v in targets.items() if k != "teacher")
    picked, short = {}, {}
    for k in ("infeasible", "twin", "student_self"):
        picked[k] = pools[k][:targets[k]]
        short[k] = targets[k] - len(picked[k])
    n_teacher = targets["teacher"] + (sum(short.values()) if a.fill_short else 0)
    # teacher: walk the prefilter order; agreeing steps kept only in the 20% sample
    dec = load_prefilter(a.prefilter or [os.path.join(a.out, "prefilter", "results.jsonl")])
    pf = collections.Counter()
    tp = []
    for s in pools["teacher"]:
        if len(tp) >= n_teacher:
            break
        r = dec.get(s["sample_id"])
        if r is None:
            if a.decided_only:
                pf["skipped_undecided"] += 1
                continue
            if not a.allow_unfiltered:
                pf["stopped_at_unfiltered"] += 1
                break
            pf["unfiltered_kept"] += 1
            s["meta"]["prefilter"] = "none"
            tp.append(s)
            continue
        pf["decided"] += 1
        if r["agree"]:
            pf["agree"] += 1
            if hfrac(s["sample_id"], a.seed + 20) < a.keep_agree:
                pf["agree_kept"] += 1
                s["meta"]["prefilter"] = "agree_kept"
                tp.append(s)
            else:
                pf["agree_dropped"] += 1
        else:
            pf["disagree_kept"] += 1
            s["meta"]["prefilter"] = "disagree"
            tp.append(s)
    picked["teacher"] = tp
    short["teacher"] = n_teacher - len(tp)
    picked["grounding"] = grounding_samples(targets["grounding"], a.seed, a.grounding, a.grounding_root, ref)
    return picked, short, pf, targets


def build_v1_1(a, pools, man, ref):
    """Option (b) + plan A on dataset v1.1 (scripts/sft_v1_1_recipe.py)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sft_v1_1_recipe as R
    targets = {k: int(v) for k, v in R.parse_kv(a.targets, float).items()}
    assert set(targets) == {k for k, _ in SHARES}, targets
    n_agentic = sum(v for k, v in targets.items() if k != "grounding")
    quotas = R.quotas_by_domain(a.quotas)
    quota_n = {d: q * n_agentic for d, q in quotas.items()}
    fam_over = {k: int(v) for k, v in R.parse_kv(a.family_cap_override, float).items()}
    pattern_of = {t: r.get("pattern") for t, r in man.items()}
    picked, short, ex = {}, {}, {"targets": targets, "quotas_pct": {d: round(q * 100, 2) for d, q in quotas.items()},
                                 "quota_samples": {d: round(v) for d, v in quota_n.items()}}
    # 1. infeasible: teacher declarations (marker last), pattern cap, search steps, plan filter
    picked["infeasible"], ex["infeasible"] = R.pick_infeasible(
        pools["infeasible"], pattern_of, targets["infeasible"], a.inf_search_per_ep, a.inf_pattern_cap,
        a.plan_filter, 2)
    # 2. twins
    picked["twin"], ex["twin"] = R.pick_twin(pools["twin"], targets["twin"], a.twin_other_per_ep, a.twin_student_fill)
    for k in ("infeasible", "twin"):
        short[k] = targets[k] - len(picked[k])
    dom = collections.Counter(R.domain(s) for k in ("infeasible", "twin") for s in picked[k])
    # 3. teacher feasible: prefilter -> episode cap -> family cap -> domain limit
    dec = load_prefilter(a.prefilter or [os.path.join(a.out, "prefilter", "results.jsonl")])
    kept, pf = R.prefilter_keep(pools["teacher"], dec, a.keep_agree, a.seed, hfrac, a.decided_only, a.allow_unfiltered)
    allowed, ex["teacher_episode_cap"] = R.episode_cap(kept, a.teacher_episode_cap)
    dom_limit = {d: max(0, int(round(quota_n[d])) - dom[d]) for d in quotas}
    fam_count = collections.Counter()
    n_teacher = targets["teacher"] + (short["infeasible"] + short["twin"] if a.fill_short else 0)
    tp, left, ex["teacher_walk"] = R.pick_teacher(kept, allowed, n_teacher, a.family_cap, fam_over, dom_limit, fam_count)
    short["teacher"] = n_teacher - len(tp)
    # 4. student_self: fill the per-domain deficits (<= --student-per-ep steps per episode)
    for s in tp:
        dom[R.domain(s)] += 1
    deficits = {d: int(round(quota_n[d])) - dom[d] for d in quotas}
    cap = R.student_capacity(pools["student_self"], a.student_per_ep)
    alloc = R.allocate(targets["student_self"], deficits, quotas, cap)
    fam_pass = student_family_pass(a.out)
    hard = {"medium", "hard"}

    def tier(s):
        r = man.get(s["meta"]["task_id"], {})
        return (r.get("difficulty") not in hard) + (fam_pass.get(s["meta"].get("family"), 0.0) >= 0.9)
    picked["student_self"] = R.pick_student(pools["student_self"], a.student_per_ep, alloc, tier)
    short["student_self"] = targets["student_self"] - len(picked["student_self"])
    ex["student"] = {"deficits_before": deficits, "capacity": dict(cap), "alloc": alloc}
    # 5. shortfall: calc / multi_apps teacher steps that only the domain limit had excluded
    miss = n_agentic - len(tp) - sum(len(picked[k]) for k in ("infeasible", "twin", "student_self"))
    fill = R.fill_from(left, max(0, miss), a.family_cap, fam_over, fam_count) if a.fill_short else []
    ex["shortfall_fill_teacher"] = dict(collections.Counter(R.domain(s) for s in fill))
    picked["teacher"] = tp + fill
    short["agentic_total"] = n_agentic - sum(len(picked[k]) for k in ("teacher", "infeasible", "twin", "student_self"))
    picked["grounding"] = grounding_samples(targets["grounding"], a.seed, a.grounding, a.grounding_root, ref)
    short["grounding"] = targets["grounding"] - len(picked["grounding"])
    fam = collections.Counter(s["meta"].get("family") for s in picked["teacher"])
    ex["teacher_families_at_cap"] = sorted(f for f, c in fam.items() if c >= fam_over.get(f, a.family_cap))
    ex["teacher_top_families"] = dict(fam.most_common(15))
    per_ep = collections.Counter(R.ep(s) for s in picked["teacher"])
    ex["teacher_max_steps_per_episode"] = max(per_ep.values()) if per_ep else 0
    ex["impress_add_slide_teacher_by_source"] = dict(collections.Counter(
        ("impfix" if FIX_SUB.match(s["meta"].get("src_sub") or "") else "old_trimmed")
        for s in picked["teacher"] if s["meta"].get("family") == ADD_SLIDE))
    agentic = [s for k in ("teacher", "infeasible", "twin", "student_self") for s in picked[k]]
    dc = collections.Counter(R.domain(s) for s in agentic)
    ex["domains"] = {d: {"n": dc[d], "share_pct": round(100 * dc[d] / max(1, len(agentic)), 2),
                         "quota_pct": round(quotas[d] * 100, 2)} for d in sorted(quotas, key=lambda x: -quotas[x])}
    ex["settings"] = {k: getattr(a, k) for k in ("teacher_episode_cap", "family_cap", "family_cap_override",
                                                 "inf_search_per_ep", "inf_pattern_cap", "plan_filter",
                                                 "twin_other_per_ep", "twin_student_fill", "student_per_ep",
                                                 "keep_agree", "decided_only", "allow_unfiltered", "fill_short")}
    return picked, short, pf, targets, ex


def student_family_pass(out):
    """Student pass rate per family over the kept student episodes of the pools (episodes.jsonl)."""
    n, k = collections.Counter(), collections.Counter()
    for line in open(os.path.join(out, "episodes.jsonl")):
        e = json.loads(line)
        if e["role"] == "student" and not e["excluded"]:
            n[e["family"]] += 1
            k[e["family"]] += e["score"] >= 1.0
    return {f: k[f] / n[f] for f in n}


def finish_build(a, mix, picked, short, pf, targets, man, osw, gate, ref, extra):
    # ---- hard checks
    tids = {s["meta"]["task_id"] for s in mix if s["meta"]["kind"] != "grounding"}
    checks = {"gate_overlap": len(tids & gate), "osworld_overlap": len(tids & osw),
              "non_train_split": sum(1 for t in tids if man[t]["split"] != "train"),
              "forbidden_runs": sum(1 for s in mix if FORBIDDEN_RUN.match(s["meta"].get("src_run", "") or "")
                                    and s["meta"].get("teacher_source") != "hapi"),
              "api_runs": sum(1 for s in mix if "hapi" in (s["meta"].get("src_run") or "")
                              and s["meta"].get("teacher_source") != "hapi"),
              "duplicate_sample_ids": len(mix) - len({s["sample_id"] for s in mix}),
              "tools_mismatch": sum(1 for s in mix if s["tools"] != ref["tools"])}
    if extra is not None:
        import sft_v1_1_recipe as R
        aud = R.audit(mix, {t: r.get("pattern") for t, r in man.items()},
                      {t: bool(r.get("infeasible")) for t, r in man.items()})
        extra["audit"] = aud
        h5 = {t for t, r in man.items() if r.get("h5_half")}
        checks.update({
            "h5_overlap_both_halves": len(tids & h5),
            "declaration_targets_not_marker_last": aud.get("declaration_targets", 0)
            - aud.get("declaration_targets_marker_last", 0),
            "student_declaration_targets": aud.get("declaration_targets_student", 0),
            "plan_all_done_targets_in_infeasible_episodes": aud.get("plan_all_done_targets_in_infeasible_episodes", 0)
            if a.plan_filter else 0,
            "teacher_episode_over_cap": (int(extra["teacher_max_steps_per_episode"] > a.teacher_episode_cap)
                                         if a.teacher_episode_cap else 0)})
    assert not any(checks.values()), checks
    rng = random.Random(a.seed + 1)
    rng.shuffle(mix)
    name = os.path.join(a.out, a.name)
    with open(name + ".jsonl", "w") as f:
        for s in mix:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    # ---- report
    toks = token_stats(mix, a.reasoning_weight) if not a.no_tokens else [(0, 0, 0)] * len(mix)
    agg = collections.defaultdict(lambda: collections.Counter())
    for s, (n, act, rea) in zip(mix, toks):
        k = s["meta"]["kind"]
        c = agg[k]
        c["samples"] += 1
        c["sample_weight"] += s["weight"]
        c["trained_tokens"] += n
        c["action_tokens"] += act
        c["reasoning_tokens"] += rea
        c["eff_token_weight"] += s["weight"] * (act + a.reasoning_weight * rea)
    eps = sorted({s["meta"]["episode"] for s in mix if s["meta"]["kind"] != "grounding"})
    gnd = sorted(s["sample_id"] for s in mix if s["meta"]["kind"] == "grounding")

    def cnt(fn, kinds=None):
        return dict(sorted(collections.Counter(fn(s) for s in mix
                                               if kinds is None or s["meta"]["kind"] in kinds).items(),
                           key=lambda x: -x[1]))
    rep = {"name": a.name, "n_total": len(mix), "targets": targets, "shortfall": short, "fill_short": a.fill_short,
           "shares": {k: round(len(picked[k]) / max(1, len(mix)), 4) for k, _ in SHARES},
           "by_share": {k: dict(v) for k, v in agg.items()},
           "prefilter": {**pf, "keep_agree": a.keep_agree,
                         "agree_rate_decided": round(pf["agree"] / max(1, pf["decided"]), 4)},
           "by_role": cnt(lambda s: f"{s['meta']['kind']}/{s['meta']['role']}"),
           "by_source": cnt(lambda s: f"{s['meta'].get('src_run')}/{s['meta'].get('src_sub')}",
                            {"teacher", "infeasible", "twin", "student_self"}),
           "by_domain": cnt(lambda s: s["meta"].get("domain"), {"teacher", "infeasible", "twin", "student_self"}),
           "by_family": cnt(lambda s: s["meta"].get("family"), {"teacher", "infeasible", "twin", "student_self"}),
           "by_target_kind": cnt(lambda s: f"{s['meta']['kind']}/{s['meta'].get('target_kind')}",
                                 {"teacher", "infeasible", "twin", "student_self"}),
           "grounding_sources": cnt(lambda s: s["meta"].get("source"), {"grounding"}),
           "tasks": {k: len({s["meta"]["task_id"] for s in picked[k]}) for k, _ in SHARES if k != "grounding"},
           "checks_zero_overlap": {**checks, "gate_ids_checked": len(gate), "osworld_ids_checked": len(osw)},
           "reasoning_weight_for_token_report": a.reasoning_weight,
           "episodes": {"n": len(eps), "sha256": sha("\n".join(eps)), "file": a.name + "_episodes.txt"},
           "grounding_ids_sha256": sha("\n".join(gnd)),
           "mix_sample_ids_sha256": sha("\n".join(sorted(s["sample_id"] for s in mix))),
           "seed": a.seed, "recipe": a.recipe,
           "dataset": ("dataset-v1.1 (dataset-v1 + local post-freeze episodes up to the cut; no H API)"
                       if a.recipe == "v1_1" else "dataset-v1 (local teacher Holo4-27B NVFP4 + local student; no H API)"),
           "pools": {k: v for k, v in json.load(open(os.path.join(a.out, "pools_report.json"))).items()
                     if k in ("release", "gate_id_files", "gate_ids", "gate_families", "excluded", "pool_steps",
                              "pool_tasks", "release_episodes_not_scanned", "fix_runs", "trim_add_slide")}}
    if extra is not None:
        rep["v1_1"] = extra
    with open(name + "_episodes.txt", "w") as f:
        f.write("\n".join(eps) + "\n")
    json.dump(rep, open(name + "_report.json", "w"), indent=1)
    print("MIX", json.dumps({k: rep[k] for k in ("name", "n_total", "shares", "shortfall", "prefilter")}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pools")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gate-ids", nargs="*", default=[], help="extra gate-set id files (JSON or one id per line)")
    p.add_argument("--release-manifest", default=None,
                   help="dataset_export release manifest.json: use only its episodes (dataset-v1 freeze)")
    p.add_argument("--hapi", action="store_true",
                   help="read H Company API teacher episodes of the release (meta.teacher_source hapi/local on teacher samples)")
    p.add_argument("--fix-runs", action="store_true",
                   help="also read the checker-fix re-runs (p1_teacher tbfix_*/impfix_*); a verified re-run supersedes "
                        "the task's other teacher episodes")
    p.add_argument("--trim-add-slide", action="store_true",
                   help="old impress_add_slide teacher demos: keep only the prefix to the first body write + last save "
                        "+ answer")
    p = sub.add_parser("build")
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--n-total", type=int, default=0, help="pilot recipe: total samples")
    p.add_argument("--recipe", choices=["pilot", "v1_1"], default="pilot",
                   help="pilot = shares of --n-total (as built Dec 5); v1_1 = option (b) + plan A (sft_v1_1_recipe.py)")
    p.add_argument("--targets", default="teacher=7700,infeasible=1000,twin=1000,student_self=2000,grounding=1300")
    p.add_argument("--quotas", default="multi_apps=24,calc=19,impress=12,chrome=10,writer=8,os=6.5,vs_code=6,gimp=6,"
                                       "vlc=4.5,thunderbird=4", help="v1_1: domain shares of the agentic samples (%%)")
    p.add_argument("--teacher-episode-cap", type=int, default=20)
    p.add_argument("--family-cap", type=int, default=250)
    p.add_argument("--family-cap-override", default="impress_add_slide=250",
                   help="v1_1: per-family teacher caps (the audit's 120 for add_slide applied before the impfix re-run)")
    p.add_argument("--inf-search-per-ep", type=int, default=4)
    p.add_argument("--inf-pattern-cap", type=float, default=0.30)
    p.add_argument("--no-plan-filter", dest="plan_filter", action="store_false")
    p.add_argument("--twin-other-per-ep", type=int, default=3)
    p.add_argument("--no-twin-student-fill", dest="twin_student_fill", action="store_false")
    p.add_argument("--student-per-ep", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-agree", type=float, default=0.20, help="share of student-agreeing teacher steps kept")
    p.add_argument("--prefilter", nargs="*", default=None)
    p.add_argument("--allow-unfiltered", action="store_true", help="use teacher steps without a prefilter decision")
    p.add_argument("--decided-only", action="store_true",
                   help="skip teacher steps without a prefilter decision (instead of stopping at the first one)")
    p.add_argument("--no-fill-short", dest="fill_short", action="store_false",
                   help="do not fill short infeasible/twin/student shares with teacher steps")
    p.add_argument("--gate-ids", nargs="*", default=[])
    p.add_argument("--grounding", default=f"{HOME}/cua22/data/grounding/out/train_holo.jsonl")
    p.add_argument("--grounding-root", default=f"{HOME}/cua22/data/grounding")
    p.add_argument("--reasoning-weight", type=float, default=0.4, help="for the token/weight report only")
    p.add_argument("--no-tokens", action="store_true")
    a = ap.parse_args()
    {"pools": cmd_pools, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
