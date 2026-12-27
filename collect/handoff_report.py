#!/usr/bin/env python3
"""P3 handoff run report (2026-12-07, NEW file): per-episode outcome + consistency checks of the actor labels.

  handoff_report.py <run_dir> [--json OUT] [--quiet]

For every episode dir (results/*/pyautogui/screenshot/<key>/<domain>/<task>__hNN with result.txt) it checks:
  * agent_steps.jsonl: every record has `actor`; actors are student* then teacher* (one switch at most), the first
    teacher step == handoff.json handoff_step, #student steps == k unless a student answer was rolled back / the
    episode ended earlier; the request `model` of each record == the actor's model;
  * history carry-over: the first teacher request contains every earlier assistant turn (same tool-call ids) and the
    observation of the step before (image ref);
  * traj.jsonl lines carry the same actor as their step; result.txt parses.
Prints a table by k mode (episodes, successes, mean teacher steps) and the problems found.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict


def jl(path):
    out = []
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def check_episode(d):
    probs = []
    steps = jl(os.path.join(d, "agent_steps.jsonl"))
    ho = json.load(open(os.path.join(d, "handoff.json"))) if os.path.isfile(os.path.join(d, "handoff.json")) else None
    if ho is None:
        return None, ["no handoff.json"]
    actors = [s.get("actor") for s in steps]
    if any(a not in ("student", "teacher") for a in actors):
        probs.append("record without actor")
    sw = [i for i in range(1, len(actors)) if actors[i] != actors[i - 1]]
    if len(sw) > 1 or (sw and actors[sw[0]] != "teacher") or (actors and actors[0] == "teacher" and "student" in actors):
        probs.append(f"actor sequence not student*teacher*: {actors}")
    n_s = actors.count("student")
    k = ho.get("k")
    early = bool(ho.get("discarded_student_answers")) or (n_s < (k or 0) and "teacher" not in actors)
    if n_s != k and not early and len(steps) >= (k or 0):
        probs.append(f"{n_s} student steps != k {k}")
    first_t = next((s.get("step") for s in steps if s.get("actor") == "teacher"), None)
    if first_t is not None and ho.get("handoff_step") != first_t:
        probs.append(f"handoff_step {ho.get('handoff_step')} != first teacher step {first_t}")
    for s in steps:
        want = (ho.get(s.get("actor")) or {}).get("model")
        got = (s.get("request") or {}).get("model")
        if want and got != want:
            probs.append(f"step {s.get('step')}: request model {got} != {s.get('actor')} model {want}")
            break
    carry = None
    if first_t and first_t > 1:
        t = steps[first_t - 1]
        req = ((t.get("attempts") or [{}])[-1]).get("request_messages") or []
        ids = {tc.get("id") for m in req if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])}
        prev_ids = {tc.get("id") for s in steps[:first_t - 1] for tc in (s.get("tool_calls") or [])}
        n_ass = sum(1 for m in req if m.get("role") == "assistant")
        imgs = [c.get("file") for m in req if m.get("role") == "user" and isinstance(m.get("content"), list)
                for c in m["content"] if isinstance(c, dict) and c.get("type") == "image_ref"]
        carry = {"assistant_turns_in_first_teacher_request": n_ass, "student_steps": first_t - 1,
                 "student_tool_call_ids_present": len(prev_ids & ids), "student_tool_call_ids": len(prev_ids),
                 "images_in_request": imgs}
        if n_ass != first_t - 1 or not prev_ids <= ids:
            probs.append(f"history not carried over: {carry}")
    by_step = {s.get("step"): s.get("actor") for s in steps}
    for row in jl(os.path.join(d, "traj.jsonl")):
        if "step_num" in row and row.get("actor") != by_step.get(row["step_num"]):
            probs.append(f"traj.jsonl step {row['step_num']} actor {row.get('actor')} != {by_step.get(row['step_num'])}")
            break
    try:
        res = float(open(os.path.join(d, "result.txt")).read().strip())
    except (OSError, ValueError):
        res = None
        probs.append("result.txt missing/bad")
    return {"dir": d, "episode": os.path.basename(d), "k": k, "k_mode": ho.get("k_mode"), "result": res,
            "n_steps": len(steps), "n_student": n_s, "n_teacher": actors.count("teacher"),
            "handoff_step": ho.get("handoff_step"), "discarded": len(ho.get("discarded_student_answers") or []),
            "terminal": next((s.get("terminal") for s in reversed(steps) if s.get("terminal")), None),
            "carry": carry}, probs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--json")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    dirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.run, "results", "**", "result.txt"), recursive=True)
                  if "__h" in os.path.basename(os.path.dirname(p)))
    eps, problems = [], {}
    for d in dirs:
        e, p = check_episode(d)
        if e:
            eps.append(e)
        if p:
            problems[d] = p
    agg = defaultdict(lambda: {"n": 0, "succ": 0, "teacher_steps": 0})
    for e in eps:
        g = agg[e["k_mode"]]
        g["n"] += 1
        g["succ"] += int((e["result"] or 0) >= 1.0)
        g["teacher_steps"] += e["n_teacher"]
    if not a.quiet:
        print(f"{len(eps)} finished episodes in {a.run}")
        print(f"{'k_mode':24s} {'n':>4s} {'succ':>5s} {'rate':>6s} {'mean teacher steps':>19s}")
        for m, g in sorted(agg.items()):
            print(f"{str(m):24s} {g['n']:4d} {g['succ']:5d} {g['succ'] / g['n']:6.2f} {g['teacher_steps'] / g['n']:19.1f}")
        tot = sum(g["n"] for g in agg.values())
        if tot:
            print(f"{'ALL':24s} {tot:4d} {sum(g['succ'] for g in agg.values()):5d}")
        print(f"problems: {sum(len(v) for v in problems.values())} in {len(problems)} episode(s)")
        for d, ps in list(problems.items())[:20]:
            print(f"  {os.path.basename(d)}: {'; '.join(ps)}")
    if a.json:
        json.dump({"episodes": eps, "by_mode": agg, "problems": problems}, open(a.json, "w"), indent=1)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
