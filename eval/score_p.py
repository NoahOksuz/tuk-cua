#!/usr/bin/env python3
"""Protocol-P scorer for Holo-style runs (agent_steps.jsonl + result.txt + summary.json).

One or more runs (or samples) of the same task list:
  score_p.py --run NAME=PRESET_DIR [--run NAME2=DIR2 ...] --meta META.json --examples BASE
             [--manifest manifest.jsonl] [--max-steps 50] [--osworld] [--json OUT.json] [--rows OUT_rows.json]

  PRESET_DIR  .../results[/sK]/pyautogui/screenshot/<model>   (holds <domain>/<task_id>/)
  META        {domain: [task ids]}  (OSWorld test_nogdrive.json, or our split files)
  BASE        dir holding examples/<domain>/<id>.json (OSWorld evaluation_examples, or data/tasks/v1/osworld)
  --manifest  our generated tasks: adds family / difficulty / est_steps / split slices
  --osworld   also report /368 (Drive tasks as 0)

Columns (protocol P, decisions.md):
  * score_none      the run as executed (final_step_policy=none expected; checked from agent_steps)
  * strict binary   count of tasks with score == 1; fractional mean = sum(score)/N
  * h_marker strict infeasible credit only when the marker is the answer's last non-empty line
                    (a run made with h_marker_anywhere; feasible tasks are unchanged)
  * evocua_fail     derived: a task that reached the step cap without answering gets FAIL
                    -> infeasible 1, feasible 0 (exact for a `none` run: the cap step is the only difference)
  * slices          feasible / infeasible, false infeasible declarations on feasible tasks, tasks at the cap,
                    constant-FAIL floor, per domain, multi_apps / Calc / Impress, success by steps-taken bucket,
                    tool-call error steps, plan / zoom use, timing split (summary.json "timing")
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys
from collections import Counter, defaultdict

MARK = "[TASK=INFEASIBLE]"
TOOLS_GUI_ERR_KEYS = ("error",)


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def answer_text(rec):
    for tc in rec.get("tool_calls") or []:
        fn = (tc.get("function") or {})
        if fn.get("name") == "answer":
            a = fn.get("arguments")
            try:
                a = json.loads(a) if isinstance(a, str) else a
            except Exception:
                return str(a)
            c = a.get("content") if isinstance(a, dict) else a
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return None


def marker_last_line(text):
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    return bool(lines) and lines[-1] == MARK


def task_row(d, i, pdir, cfg, max_steps):
    infeas = (cfg.get("evaluator") or {}).get("func") == "infeasible"
    row = dict(key=f"{d}/{i}", domain=d, infeasible=infeas, has=False, score=0.0, steps=0, terminal=None,
               answer_has_marker=False, marker_last=False, forced=False, cap=False, err_steps=0, noaction_steps=0,
               plan_calls=0, zoom_calls=0, gui_calls=0, tin=0, tout=0, policy=None, timing=None)
    try:
        row["score"] = float(open(os.path.join(pdir, "result.txt")).read().strip() or 0)
        row["has"] = True
    except Exception:
        pass
    sp = os.path.join(pdir, "agent_steps.jsonl")
    if os.path.exists(sp):
        for line in open(sp, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            row["steps"] = max(row["steps"], r.get("step") or 0)
            pol = (r.get("request") or {}).get("final_step_policy")
            if r.get("final_step_override"):
                row["forced"] = True
            if r.get("terminal"):
                row["terminal"] = r["terminal"]
                txt = answer_text(r)
                if txt is not None:
                    row["answer_has_marker"] = MARK in txt
                    row["marker_last"] = marker_last_line(txt)
            u = r.get("usage") or {}
            row["tin"] += u.get("prompt_tokens") or 0
            row["tout"] += u.get("completion_tokens") or 0
            names = [((tc.get("function") or {}).get("name")) for tc in (r.get("tool_calls") or [])]
            row["plan_calls"] += names.count("update_plan")
            row["zoom_calls"] += sum(1 for n in names if n and n.startswith("zoom"))
            row["gui_calls"] += sum(1 for n in names if n and n not in ("update_plan", "answer") and not n.startswith("zoom"))
            ex = r.get("executed") or []
            if any((isinstance(e, dict) and (e.get("status") in ("error", "tool_error") or e.get("error"))) for e in ex) \
                    or (r.get("parse_notes") and not r.get("tool_calls")):
                row["err_steps"] += 1
            if not r.get("tool_calls"):
                row["noaction_steps"] += 1
    sm = os.path.join(pdir, "summary.json")
    if os.path.exists(sm):
        try:
            s = load_json(sm)
            row["timing"] = s.get("timing")
            row["steps"] = max(row["steps"], s.get("steps") or 0)
            if s.get("terminal") and not row["terminal"]:
                row["terminal"] = s["terminal"]
        except Exception:
            pass
    row["cap"] = row["terminal"] is None and row["steps"] >= max_steps
    return row


def derive(row):
    s = row["score"]
    # strict h_marker: an infeasible credit needs the marker on the last line
    strict = s
    if row["infeasible"] and row["terminal"] == "FAIL" and not row["forced"] and not row["marker_last"]:
        strict = 0.0
    # evocua_fail: cap without an answer -> FAIL
    evo = s
    if row["cap"]:
        evo = 1.0 if row["infeasible"] else 0.0
    # lenient h_marker_anywhere: re-credit an infeasible task whose answer has the marker anywhere
    # (only changes a run made with the strict rule; same as ops/rescore_marker.py)
    len_ = s
    if row["infeasible"] and s == 0 and row["answer_has_marker"]:
        len_ = 1.0
    row["score_strict_marker"] = strict
    row["score_lenient_marker"] = len_
    row["score_evocua_fail"] = evo
    row["false_infeasible"] = (not row["infeasible"]) and row["terminal"] == "FAIL" and not row["forced"]
    return row


def pct(x, n):
    return 100.0 * x / n if n else float("nan")


def bucket(steps):
    for lo, hi in ((1, 5), (6, 10), (11, 15), (16, 25), (26, 49)):
        if lo <= steps <= hi:
            return f"{lo}-{hi}"
    return "50 (cap)" if steps >= 50 else "0"


def summarize(rows, n_total, osworld):
    N = len(rows)
    out = {}
    tot = sum(r["score"] for r in rows)
    out["n"] = N
    out["with_result"] = sum(r["has"] for r in rows)
    out["score"] = pct(tot, N)
    out["strict_binary"] = sum(1 for r in rows if r["score"] >= 1.0)
    out["fractional_sum"] = tot
    if osworld:
        out["score_368"] = pct(tot, 368)
    out["score_strict_marker"] = pct(sum(r["score_strict_marker"] for r in rows), N)
    out["score_evocua_fail"] = pct(sum(r["score_evocua_fail"] for r in rows), N)
    out["score_lenient_marker"] = pct(sum(r["score_lenient_marker"] for r in rows), N)
    fe = [r for r in rows if not r["infeasible"]]
    inf = [r for r in rows if r["infeasible"]]
    out["feasible"] = (len(fe), pct(sum(r["score"] for r in fe), len(fe)))
    out["infeasible"] = (len(inf), pct(sum(r["score"] for r in inf), len(inf)) if inf else None)
    out["false_infeasible"] = sum(r["false_infeasible"] for r in rows)
    out["at_cap"] = sum(r["cap"] for r in rows)
    out["at_cap_solved"] = sum(r["score"] for r in rows if r["cap"])
    out["constant_fail_floor"] = pct(len(inf), N)
    out["forced_steps"] = sum(r["forced"] for r in rows)
    out["policies"] = None
    dom = defaultdict(list)
    for r in rows:
        dom[r["domain"]].append(r["score"])
    out["domains"] = {d: (len(v), pct(sum(v), len(v))) for d, v in sorted(dom.items())}
    bk = defaultdict(list)
    for r in rows:
        bk[bucket(r["steps"])].append(r["score"])
    out["by_steps_taken"] = {b: (len(v), pct(sum(v), len(v))) for b, v in sorted(bk.items())}
    steps_all = sum(r["steps"] for r in rows)
    out["err_step_share"] = pct(sum(r["err_steps"] for r in rows), steps_all)
    out["tasks_with_err"] = sum(1 for r in rows if r["err_steps"])
    out["plan_tasks"] = sum(1 for r in rows if r["plan_calls"])
    out["zoom_tasks"] = sum(1 for r in rows if r["zoom_calls"])
    out["steps_median"] = st.median([r["steps"] for r in rows]) if rows else 0
    solved = [r["steps"] for r in rows if r["score"] >= 1.0]
    out["steps_solved_mean"] = st.mean(solved) if solved else float("nan")
    out["tok_prompt_M"] = sum(r["tin"] for r in rows) / 1e6
    out["tok_completion_per_step"] = sum(r["tout"] for r in rows) / max(1, steps_all)
    tm = [r["timing"] for r in rows if r.get("timing")]
    if tm:
        keys = ["reset", "settle_reset", "steps", "steps_model", "steps_env", "settle_eval", "evaluate"]
        out["timing_mean_s"] = {k: st.mean(t.get(k, 0) for t in tm) for k in keys}
        out["timing_mean_s"]["total"] = sum(out["timing_mean_s"][k] for k in
                                            ("reset", "settle_reset", "steps", "settle_eval", "evaluate"))
        out["timing_n"] = len(tm)
    return out


def fmt_run_table(names, sums, osworld):
    hdr = ["run", "N", "score (P: none)", "binary", "fractional"]
    if osworld:
        hdr.append("/368")
    hdr += ["strict marker", "lenient marker", "evocua_fail", "feasible", "infeasible", "false infeas.", "at cap (solved)"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for n, s in zip(names, sums):
        c = [n, str(s["n"]), f"{s['score']:.2f}", str(s["strict_binary"]), f"{s['fractional_sum']:.2f}"]
        if osworld:
            c.append(f"{s['score_368']:.2f}")
        inf = s["infeasible"]
        c += [f"{s['score_strict_marker']:.2f}", f"{s['score_lenient_marker']:.2f}", f"{s['score_evocua_fail']:.2f}",
              f"{s['feasible'][1]:.1f} ({s['feasible'][0]})", f"{inf[1]:.1f} ({inf[0]})" if inf and inf[1] is not None else "–",
              str(s["false_infeasible"]), f"{s['at_cap']} ({s['at_cap_solved']:.0f})"]
        lines.append("| " + " | ".join(c) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=PRESET_DIR")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--examples", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--osworld", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--rows")
    ap.add_argument("--only-finished", action="store_true", help="drop tasks without result.txt (partial runs)")
    a = ap.parse_args(argv)
    meta = load_json(a.meta)
    man = {}
    if a.manifest:
        for line in open(a.manifest, encoding="utf-8"):
            m = json.loads(line)
            man[m["id"]] = m
    names, sums, allrows = [], [], {}
    cfgs = {}
    for spec in a.run:
        name, d0 = spec.split("=", 1)
        rows = []
        for d, ids in meta.items():
            for i in ids:
                if (d, i) not in cfgs:
                    cfgs[(d, i)] = load_json(os.path.join(a.examples, "examples", d, f"{i}.json"))
                r = derive(task_row(d, i, os.path.join(d0, d, i), cfgs[(d, i)], a.max_steps))
                if i in man:
                    m = man[i]
                    r.update(family=m.get("family"), difficulty=m.get("difficulty"), est_steps=m.get("est_steps"),
                             split=m.get("split"))
                if a.only_finished and not r["has"]:
                    continue
                rows.append(r)
        names.append(name)
        sums.append(summarize(rows, len(rows), a.osworld))
        allrows[name] = rows
    print(fmt_run_table(names, sums, a.osworld))
    print()
    if len(sums) > 1:
        sc = [s["score"] for s in sums]
        print(f"mean {st.mean(sc):.2f} ± {st.stdev(sc):.2f} (SD over {len(sc)} runs)")
        idx = {n: {r["key"]: r["score"] for r in allrows[n]} for n in names}
        keys = [k for k in idx[names[0]] if all(k in idx[n] for n in names)]
        per = {k: [idx[n][k] for n in names] for k in keys}
        print(f"(per-task comparison over the {len(keys)} tasks present in every run)")
        solved_any = sum(1 for v in per.values() if max(v) >= 1)
        solved_all = sum(1 for v in per.values() if min(v) >= 1)
        flips = sum(1 for v in per.values() if (max(v) >= 1) != (min(v) >= 1))
        print(f"pass@{len(names)} {pct(solved_any, len(keys)):.1f}% ({solved_any}), solved in all {solved_all}, "
              f"per-task flips {flips} ({pct(flips, len(keys)):.1f}%)")
        print()
    for n, s in zip(names, sums):
        print(f"## {n}")
        print("domains: " + ", ".join(f"{d} {v[1]:.1f} ({v[0]})" for d, v in s["domains"].items()))
        print("success by steps taken: " + ", ".join(f"{b}: {v[1]:.1f} ({v[0]})" for b, v in s["by_steps_taken"].items()))
        print(f"tool-call error steps {s['err_step_share']:.2f}% ({s['tasks_with_err']} tasks); plan used in "
              f"{s['plan_tasks']} tasks, zoom in {s['zoom_tasks']}; steps median {s['steps_median']}, mean on solved "
              f"{s['steps_solved_mean']:.1f}; forced final steps {s['forced_steps']}; constant-FAIL floor "
              f"{s['constant_fail_floor']:.1f}")
        print(f"tokens: prompt {s['tok_prompt_M']:.1f}M, completion/step {s['tok_completion_per_step']:.0f}")
        if "timing_mean_s" in s:
            t = s["timing_mean_s"]
            print(f"timing (mean s/episode over {s['timing_n']}): " + ", ".join(f"{k} {v:.0f}" for k, v in t.items()))
        if man:
            rows = allrows[n]
            for fld in ("difficulty", "split"):
                g = defaultdict(list)
                for r in rows:
                    g[r.get(fld)].append(r["score"])
                print(f"by {fld}: " + ", ".join(f"{k} {pct(sum(v), len(v)):.1f} ({len(v)})" for k, v in sorted(g.items(), key=lambda x: str(x[0]))))
        print()
    if a.json:
        json.dump({"runs": dict(zip(names, sums))}, open(a.json, "w"), indent=1, default=str)
    if a.rows:
        json.dump(allrows, open(a.rows, "w"), indent=0, default=str)


if __name__ == "__main__":
    main()
