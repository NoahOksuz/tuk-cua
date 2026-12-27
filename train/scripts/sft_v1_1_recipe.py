#!/usr/bin/env python3
"""SFT-v1 full-run recipe on dataset v1.1 (`sft_v1_mix.py build --recipe v1_1`).

Spec: research/dataset_v1_1_composition.md (option b) + research/infeasible_recommendation.md (plan A), user decision
2026-12-06 ~16:25. Pure selection functions over the hash-ordered step pools written by `sft_v1_mix.py pools`; no I/O,
so they are unit-tested in tests/test_sft_v1_1_recipe.py. The pilot recipe in sft_v1_mix.py is untouched.

Buckets (absolute targets, --targets): teacher 7,700 / infeasible 1,000 / twin 1,000 / student_self 2,000 /
grounding 1,300 = 13,000 samples.

* infeasible (plan A): teacher episodes only. Every verified teacher declaration whose answer ends with the marker
  line ([TASK=INFEASIBLE] = last non-empty line; others are dropped with their episode and counted), any one pattern
  capped at 30% of the declarations, then up to 4 search steps per episode (the 2 steps right before the declaration
  first, then spread over the episode); `update_plan` targets whose goals are all "done" are dropped from infeasible
  episodes (the "decision lost" path). Student declarations are never used (their marker comes first).
* twin: teacher episodes; every terminal answer (no marker), then up to 3 other steps per episode (the step before
  the answer first, then spread); student twin answers (weight 0.5) only to fill a shortfall.
* teacher (feasible): student-agreement prefilter as the pilot (all disagreeing steps, 20% hash sample of agreeing
  ones); episode cap 20 (answer / zoom / plan targets first, then disagreeing steps spread over the episode, then
  agreeing ones); family cap 250 (overrides per family); per-domain limit = domain quota minus that domain's
  infeasible + twin samples (only calc binds in practice: it is down-sampled).
* student_self: at most 2 steps per episode, allocated by domain to fill the quota deficits left by the buckets
  above (then by quota share); inside a domain medium/hard tasks and families with student pass < 0.9 first.
* shortfall: whatever is still missing of the agentic total is filled from calc and multi_apps teacher steps that
  only the domain limit had excluded (the caps still hold); a remaining shortfall is reported, not padded.
"""
from __future__ import annotations

import collections
import json
import math

MARK = "[TASK=INFEASIBLE]"
DOMAINS = {"multi_apps": "multi_apps", "calc": "libreoffice_calc", "impress": "libreoffice_impress",
           "writer": "libreoffice_writer", "chrome": "chrome", "os": "os", "vs_code": "vs_code", "gimp": "gimp",
           "vlc": "vlc", "thunderbird": "thunderbird"}
DEFAULT_QUOTAS = "multi_apps=24,calc=19,impress=12,chrome=10,writer=8,os=6.5,vs_code=6,gimp=6,vlc=4.5,thunderbird=4"
DEFAULT_TARGETS = "teacher=7700,infeasible=1000,twin=1000,student_self=2000,grounding=1300"
FILL_DOMAINS = ("libreoffice_calc", "multi_apps")
PRIORITY_KINDS = ("answer", "zoom", "plan")


def parse_kv(text, cast=float):
    out = {}
    for part in (text or "").split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = cast(v)
    return out


def quotas_by_domain(text):
    q = parse_kv(text)
    bad = set(q) - set(DOMAINS)
    assert not bad, f"unknown quota domains {bad} (use {sorted(DOMAINS)})"
    assert abs(sum(q.values()) - 100) < 1e-6, f"domain quotas sum to {sum(q.values())}, not 100"
    return {DOMAINS[k]: v / 100 for k, v in q.items()}


# ----------------------------------------------------------------------------- sample accessors

def calls(s):
    return s["messages"][-1].get("tool_calls") or []


def _args(c):
    a = c["function"].get("arguments") or {}
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            a = {}
    return a if isinstance(a, dict) else {}


def answer_text(s):
    for c in calls(s):
        if c["function"]["name"] == "answer":
            return str(_args(c).get("content", ""))
    return None


def is_declaration(s):
    t = answer_text(s)
    return t is not None and MARK in t


def marker_last(text):
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    return bool(lines) and lines[-1] == MARK


def plan_all_done(s):
    for c in calls(s):
        if c["function"]["name"] == "update_plan":
            goals = _args(c).get("goals") or []
            if goals and all(isinstance(g, dict) and g.get("status") == "done" for g in goals):
                return True
    return False


def ep(s):
    return s["meta"]["episode"]


def step(s):
    return s["meta"].get("step", 0)


def domain(s):
    return s["meta"].get("domain")


def spread(items, k):
    """k items of a step-sorted list, evenly spread over its positions (deterministic)."""
    if k <= 0:
        return []
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[len(items) // 2]]
    idx = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)})
    i = 0
    while len(idx) < k:                      # rounding collisions: add the first unused positions
        if i not in idx:
            idx.append(i)
        i += 1
    return [items[j] for j in sorted(idx)]


def rank_before(steps, anchor_step, n_first):
    """Order the non-anchor steps of an episode: the n_first steps right before the anchor (latest first), then the
    others spread over the episode (so a per-episode cap keeps the end-game first and a spread of the rest)."""
    st = sorted(steps, key=step)
    before = [s for s in st if step(s) < anchor_step]
    first = before[-n_first:][::-1] if n_first else []
    fid = {id(s) for s in first}
    out, left = list(first), [s for s in st if id(s) not in fid]
    while left:                               # repeatedly spread-pick halves -> a coarse-to-fine order
        pick = spread(left, max(1, len(left) // 2))
        pid = {id(s) for s in pick}
        out += pick
        left = [s for s in left if id(s) not in pid]
    return out


# ----------------------------------------------------------------------------- infeasible (plan A)

def pick_infeasible(pool, pattern_of, n, search_per_ep=4, pattern_cap=0.30, plan_filter=True, n_before=2):
    """pool: pool_infeasible samples (hash order). pattern_of: task_id -> pattern. Returns (samples, stats)."""
    st = collections.Counter()
    by_ep = collections.OrderedDict()
    for s in pool:
        if s["meta"]["role"] != "teacher":
            st["student_samples_never_used"] += 1
            if s["meta"].get("is_terminal") and is_declaration(s):
                st["student_declarations_never_used"] += 1
            continue
        by_ep.setdefault(ep(s), []).append(s)
    decls, search = [], {}
    for e, steps in by_ep.items():
        d = [s for s in steps if s["meta"].get("is_terminal") and is_declaration(s)]
        if not d:
            st["teacher_episodes_without_terminal_declaration"] += 1
            continue
        d = max(d, key=step)
        if not marker_last(answer_text(d)):
            st["teacher_declarations_not_marker_last_dropped"] += 1
            continue
        rest = [s for s in steps if s is not d and step(s) < step(d)]
        if plan_filter:
            keep = [s for s in rest if not plan_all_done(s)]
            st["plan_all_done_targets_dropped"] += len(rest) - len(keep)
            rest = keep
        decls.append(d)
        search[e] = rank_before(rest, step(d), n_before)[:search_per_ep]
    # pattern cap: no pattern above pattern_cap of the declarations (drop the last ones in hash order)
    pat = collections.defaultdict(list)
    for d in decls:
        pat[pattern_of.get(d["meta"]["task_id"], "unknown")].append(d)
    if pattern_cap:
        while True:
            tot = sum(len(v) for v in pat.values())
            cap = math.floor(pattern_cap * tot)
            over = [p for p, v in pat.items() if len(v) > cap]
            if not over or tot == 0:
                break
            p = max(over, key=lambda x: len(pat[x]))
            pat[p].pop()
            st["declarations_dropped_by_pattern_cap"] += 1
    keep_eps = {ep(d) for v in pat.values() for d in v}
    decls = [d for d in decls if ep(d) in keep_eps]
    out = decls[:n]
    rank = 0
    while len(out) < n:
        added = 0
        for d in decls:
            r = search.get(ep(d), [])
            if rank < len(r) and len(out) < n:
                out.append(r[rank])
                added += 1
        if not added:
            break
        rank += 1
    st["declarations"] = sum(1 for s in out if is_declaration(s))
    st["search_steps"] = len(out) - st["declarations"]
    st["episodes"] = len({ep(s) for s in out})
    return out, dict(st)


# ----------------------------------------------------------------------------- twins

def pick_twin(pool, n, other_per_ep=3, student_fill=True):
    st = collections.Counter()
    by_ep = collections.OrderedDict()
    for s in pool:
        by_ep.setdefault((s["meta"]["role"], ep(s)), []).append(s)
    term, others, sterm = [], {}, []
    for (role, e), steps in by_ep.items():
        t = [s for s in steps if s["meta"].get("is_terminal") and answer_text(s) is not None]
        if not t:
            st[f"{role}_episodes_without_terminal_answer"] += 1
            continue
        t = max(t, key=step)
        if MARK in answer_text(t):
            st[f"{role}_twin_answers_with_marker_dropped"] += 1
            continue
        if role == "teacher":
            term.append(t)
            others[e] = rank_before([s for s in steps if s is not t], step(t), 1)[:other_per_ep]
        else:
            sterm.append(t)
    out = term[:n]
    rank = 0
    while len(out) < n:
        added = 0
        for t in term:
            r = others.get(ep(t), [])
            if rank < len(r) and len(out) < n:
                out.append(r[rank])
                added += 1
        if not added:
            break
        rank += 1
    if student_fill and len(out) < n:
        add = sterm[:n - len(out)]
        st["student_terminal_answers_filled"] = len(add)
        out += add
    st["teacher_terminal_answers"] = sum(1 for s in out if s["meta"]["role"] == "teacher" and s["meta"].get("is_terminal"))
    st["teacher_other_steps"] = sum(1 for s in out if s["meta"]["role"] == "teacher" and not s["meta"].get("is_terminal"))
    return out, dict(st)


# ----------------------------------------------------------------------------- teacher (feasible)

def prefilter_keep(pool, dec, keep_agree, seed, hfrac, decided_only, allow_unfiltered):
    """Steps the prefilter keeps (pool order), tagging meta.prefilter. Undecided steps: skipped (decided_only), kept
    (allow_unfiltered) or an error (the full build must have every candidate decided)."""
    pf = collections.Counter()
    kept, undecided = [], 0
    for s in pool:
        r = dec.get(s["sample_id"])
        if r is None:
            undecided += 1
            if allow_unfiltered:
                pf["unfiltered_kept"] += 1
                s["meta"]["prefilter"] = "none"
                kept.append(s)
            else:
                pf["skipped_undecided"] += 1
            continue
        pf["decided"] += 1
        if r["agree"]:
            pf["agree"] += 1
            if hfrac(s["sample_id"], seed + 20) < keep_agree:
                pf["agree_kept"] += 1
                s["meta"]["prefilter"] = "agree_kept"
                kept.append(s)
            else:
                pf["agree_dropped"] += 1
        else:
            pf["disagree_kept"] += 1
            s["meta"]["prefilter"] = "disagree"
            kept.append(s)
    if undecided and not (decided_only or allow_unfiltered):
        raise SystemExit(f"{undecided} teacher steps have no prefilter decision: run the prefilter, or pass "
                         f"--decided-only (skip them) / --allow-unfiltered (dry runs only)")
    return kept, pf


def episode_cap(kept, cap):
    """Allowed sample ids after the per-episode cap (answer/zoom/plan first, then disagreeing steps spread over the
    episode, then agreeing ones spread), plus stats."""
    by = collections.defaultdict(list)
    for s in kept:
        by[ep(s)].append(s)
    allowed, st = set(), collections.Counter()
    for e, steps in by.items():
        steps = sorted(steps, key=step)
        if not cap or len(steps) <= cap:
            allowed |= {s["sample_id"] for s in steps}
            continue
        st["episodes_capped"] += 1
        st["steps_dropped_by_episode_cap"] += len(steps) - cap
        prio = [s for s in steps if s["meta"].get("target_kind") in PRIORITY_KINDS]
        dis = [s for s in steps if s["meta"].get("target_kind") not in PRIORITY_KINDS
               and s["meta"].get("prefilter") == "disagree"]
        agr = [s for s in steps if s["meta"].get("target_kind") not in PRIORITY_KINDS
               and s["meta"].get("prefilter") != "disagree"]
        ch = spread(prio, cap)
        ch += spread(dis, cap - len(ch))
        ch += spread(agr, cap - len(ch))
        allowed |= {s["sample_id"] for s in ch}
    return allowed, dict(st)


def pick_teacher(kept, allowed, n, fam_cap, fam_over, dom_limit, fam_count=None, dom_count=None):
    """Walk the prefilter-kept steps in pool order. Returns (picked, leftover_domain_limited, stats); leftover =
    steps that passed every cap except the domain limit (the shortfall fill reads them)."""
    fam_count = fam_count if fam_count is not None else collections.Counter()
    dom_count = dom_count if dom_count is not None else collections.Counter()
    out, left, st = [], [], collections.Counter()
    for s in kept:
        if len(out) >= n:
            break
        if s["sample_id"] not in allowed:
            continue
        f = s["meta"].get("family")
        if fam_count[f] >= fam_over.get(f, fam_cap):
            st["skipped_family_cap"] += 1
            continue
        d = domain(s)
        if d in dom_limit and dom_count[d] >= dom_limit[d]:
            st["skipped_domain_limit"] += 1
            left.append(s)
            continue
        fam_count[f] += 1
        dom_count[d] += 1
        out.append(s)
    return out, left, dict(st)


def fill_from(left, n, fam_cap, fam_over, fam_count, domains=FILL_DOMAINS):
    out = []
    for s in left:
        if len(out) >= n:
            break
        if domain(s) not in domains:
            continue
        f = s["meta"].get("family")
        if fam_count[f] >= fam_over.get(f, fam_cap):
            continue
        fam_count[f] += 1
        out.append(s)
    return out


# ----------------------------------------------------------------------------- student_self

def allocate(n, deficits, quotas, capacity):
    """Per-domain sample counts summing to <= n: deficits first (proportionally if they exceed n), then the rest by
    quota share; never above a domain's capacity."""
    alloc = {d: 0 for d in quotas}
    need = {d: max(0, min(deficits.get(d, 0), capacity.get(d, 0))) for d in quotas}
    tot = sum(need.values())
    if tot > n:
        alloc = {d: int(math.floor(n * need[d] / tot)) for d in quotas}
    else:
        alloc = dict(need)
    rest = n - sum(alloc.values())
    while rest > 0:
        room = {d: capacity.get(d, 0) - alloc[d] for d in quotas if capacity.get(d, 0) - alloc[d] > 0}
        if not room:
            break
        qs = sum(quotas[d] for d in room)
        give = {d: min(room[d], int(math.floor(rest * quotas[d] / qs))) for d in room}
        if not sum(give.values()):                    # rounding: one at a time to the largest quota with room
            d = max(room, key=lambda x: quotas[x])
            give = {d: 1}
        for d, g in give.items():
            alloc[d] += g
        rest = n - sum(alloc.values())
    return alloc


def pick_student(pool, per_ep, alloc, tier):
    """pool in hash order; tier(sample) -> int (lower first); at most per_ep steps per episode."""
    order = sorted(range(len(pool)), key=lambda i: (tier(pool[i]), i))
    per = collections.Counter()
    cnt = collections.Counter()
    out = []
    for i in order:
        s = pool[i]
        d = domain(s)
        if cnt[d] >= alloc.get(d, 0) or per[ep(s)] >= per_ep:
            continue
        per[ep(s)] += 1
        cnt[d] += 1
        out.append(s)
    return out


def student_capacity(pool, per_ep):
    per = collections.Counter(ep(s) for s in pool)
    cap = collections.Counter()
    seen = set()
    for s in pool:
        if ep(s) not in seen:
            seen.add(ep(s))
            cap[domain(s)] += min(per_ep, per[ep(s)])
    return cap


# ----------------------------------------------------------------------------- audit

def audit(mix, pattern_of, infeasible_task):
    """Marker / plan / pattern audit of a built mix (plan A verification list)."""
    a = collections.Counter()
    dec_pat, twin_pat = collections.Counter(), collections.Counter()
    for s in mix:
        k = s["meta"]["kind"]
        if k == "grounding":
            continue
        tid = s["meta"]["task_id"]
        if is_declaration(s):
            a["declaration_targets"] += 1
            a["declaration_targets_marker_last"] += marker_last(answer_text(s))
            a[f"declaration_targets_{s['meta']['role']}"] += 1
            if k != "infeasible":
                a[f"declaration_targets_outside_infeasible_bucket_{k}"] += 1
            if k == "infeasible":
                dec_pat[pattern_of.get(tid, "unknown")] += 1
        if infeasible_task.get(tid) and plan_all_done(s):
            a["plan_all_done_targets_in_infeasible_episodes"] += 1
        if k == "twin" and s["meta"].get("is_terminal") and answer_text(s) is not None:
            twin_pat[pattern_of.get(tid, "unknown")] += 1
    nd = sum(dec_pat.values())
    a = dict(a)
    a["marker_last_share"] = round(a.get("declaration_targets_marker_last", 0) / max(1, a.get("declaration_targets", 0)), 4)
    a["declarations_by_pattern"] = {p: {"n": c, "share": round(c / max(1, nd), 4)} for p, c in dec_pat.most_common()}
    a["max_pattern_share"] = round(max(dec_pat.values()) / nd, 4) if nd else None
    a["twin_terminal_by_pattern"] = dict(twin_pat.most_common())
    a["twin_vs_declarations_by_pattern"] = {p: round(twin_pat.get(p, 0) / dec_pat[p], 3) for p in dec_pat}
    return a
