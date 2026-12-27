"""CPU checks of the SFT-v1 dataset-v1.1 recipe (plan A rules, caps, quotas) and the pools hooks.
python -m pytest -q tests/test_sft_v1_1_recipe.py  (or python tests/test_sft_v1_1_recipe.py)"""
import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import sft_v1_1_recipe as R  # noqa: E402
import sft_v1_mix as M  # noqa: E402

MARK = R.MARK


def S(ep, step, n, name="click_desktop", args=None, role="teacher", kind="gui", terminal=False, dom="vlc",
      fam="f", tid=None, sub="a1", prefilter=None):
    tid = tid or ep.split("/")[-1]
    s = {"sample_id": f"{ep}#{step}", "messages": [{"role": "assistant", "tool_calls": [
        {"function": {"name": name, "arguments": args if args is not None else {"x": 1, "y": 2}}}]}],
         "meta": {"episode": ep, "step": step, "n_steps": n, "role": role, "target_kind": kind, "is_terminal": terminal,
                  "domain": dom, "family": fam, "task_id": tid, "src_sub": sub, "kind": "x"}}
    if prefilter:
        s["meta"]["prefilter"] = prefilter
    return s


def decl_ep(ep, n, text, role="teacher", plan_done_at=None, **kw):
    out = []
    for i in range(1, n):
        if i == plan_done_at:
            out.append(S(ep, i, n, "update_plan", {"goals": [{"title": "a", "status": "done"},
                                                             {"title": "b", "status": "done"}]}, role, "plan", **kw))
        else:
            out.append(S(ep, i, n, role=role, **kw))
    out.append(S(ep, n, n, "answer", {"content": text}, role, "answer", True, **kw))
    return out


def test_marker_last():
    assert R.marker_last("Cannot do it.\n\n" + MARK)
    assert R.marker_last("Cannot.\n" + MARK + "\n  \n")
    assert not R.marker_last(MARK + "\nThe app has no such feature.")
    assert not R.marker_last("no marker")
    assert not R.marker_last("Cannot. " + MARK + " (sorry)")


def test_infeasible_teacher_only_marker_last_plan_filter_search_cap():
    pool = (decl_ep("t/1", 10, "No such feature.\n" + MARK, plan_done_at=8, tid="T1")
            + decl_ep("t/2", 3, MARK + "\nfirst-line marker", tid="T2")              # teacher, marker first: dropped
            + decl_ep("s/3", 6, MARK + "\nstudent", role="student", tid="T3"))     # student: never used
    out, st = R.pick_infeasible(pool, {"T1": "p1", "T2": "p2", "T3": "p3"}, 100, search_per_ep=4, pattern_cap=0)
    assert st["student_declarations_never_used"] == 1
    assert st["teacher_declarations_not_marker_last_dropped"] == 1
    assert st["plan_all_done_targets_dropped"] == 1
    assert all(s["meta"]["role"] == "teacher" and s["meta"]["episode"] == "t/1" for s in out)
    assert st["declarations"] == 1 and st["search_steps"] == 4
    steps = [s["meta"]["step"] for s in out]
    assert steps[0] == 10                      # the declaration first
    assert steps[1:3] == [9, 7]                # then the 2 steps right before it (step 8 = all-done plan, dropped)
    assert 8 not in steps


def test_infeasible_pattern_cap():
    pool, pat = [], {}
    for i in range(10):
        p = "big" if i < 6 else f"p{i}"
        pool += decl_ep(f"t/{i}", 2, "x\n" + MARK, tid=f"T{i}")
        pat[f"T{i}"] = p
    out, st = R.pick_infeasible(pool, pat, 10, search_per_ep=0, pattern_cap=0.30)
    c = collections.Counter(pat[s["meta"]["task_id"]] for s in out if R.is_declaration(s))
    assert c["big"] <= 0.30 * sum(c.values()) + 1e-9, c
    assert st["declarations_dropped_by_pattern_cap"] == 6 - c["big"]


def test_twin_terminal_first_other_cap_and_marker_drop():
    pool = []
    for e in range(3):
        pool += [S(f"t/{e}", i, 8) for i in range(1, 8)] + [S(f"t/{e}", 8, 8, "answer", {"content": "Done."},
                                                             kind="answer", terminal=True)]
    pool += [S("t/x", 1, 2), S("t/x", 2, 2, "answer", {"content": "x\n" + MARK}, kind="answer", terminal=True)]
    pool += [S("s/9", 3, 3, "answer", {"content": "ok"}, role="student", kind="answer", terminal=True)]
    out, st = R.pick_twin(pool, 7, other_per_ep=3, student_fill=True)
    assert st["teacher_twin_answers_with_marker_dropped"] == 1
    assert [s["meta"]["step"] for s in out[:3]] == [8, 8, 8]
    assert [s["meta"]["step"] for s in out[3:6]] == [7, 7, 7]  # the step right before each answer next
    assert len(out) == 7 and not any(s["meta"]["role"] == "student" for s in out)
    out, st = R.pick_twin(pool, 20, other_per_ep=3, student_fill=True)
    per = collections.Counter(s["meta"]["episode"] for s in out if s["meta"]["role"] == "teacher")
    assert max(per.values()) == 4 and st["student_terminal_answers_filled"] == 1


def test_episode_cap_keeps_priority_kinds_and_spreads():
    steps = []
    for i in range(1, 41):
        kind = "answer" if i == 40 else ("plan" if i in (1, 20) else ("zoom" if i == 30 else "gui"))
        steps.append(S("t/1", i, 40, kind=kind, prefilter="disagree" if i % 2 else "agree_kept"))
    allowed, st = R.episode_cap(steps, 20)
    assert len(allowed) == 20 and st["episodes_capped"] == 1 and st["steps_dropped_by_episode_cap"] == 20
    for i in (1, 20, 30, 40):
        assert f"t/1#{i}" in allowed
    got = sorted(int(x.split("#")[1]) for x in allowed)
    dis = [i for i in got if i % 2 and i not in (1, 20, 30, 40)]
    assert len(dis) == 16 and dis[0] <= 5 and dis[-1] >= 35   # disagreeing steps spread over the episode
    allowed, st = R.episode_cap(steps[:10], 20)
    assert len(allowed) == 10 and not st


def test_teacher_family_and_domain_caps_and_fill():
    kept = []
    for e in range(10):
        for i in range(5):
            dom = "libreoffice_calc" if e < 6 else "chrome"
            kept.append(S(f"t/{e}", i, 5, dom=dom, fam="calcfam" if e < 3 else f"fam{e}", prefilter="disagree"))
    allowed = {s["sample_id"] for s in kept}
    fam = collections.Counter()
    out, left, st = R.pick_teacher(kept, allowed, 100, 8, {"fam9": 2}, {"libreoffice_calc": 12}, fam)
    c = collections.Counter(s["meta"]["domain"] for s in out)
    assert c["libreoffice_calc"] == 12
    f = collections.Counter(s["meta"]["family"] for s in out)
    assert f["calcfam"] <= 8 and f["fam9"] == 2
    assert all(s["meta"]["domain"] == "libreoffice_calc" for s in left)
    add = R.fill_from(left, 5, 8, {"fam9": 2}, fam)
    assert len(add) == 5 and all(s["meta"]["domain"] == "libreoffice_calc" for s in add)
    assert collections.Counter(s["meta"]["family"] for s in out + add)["calcfam"] <= 8


def test_prefilter_keep_requires_decisions():
    pool = [S("t/1", i, 3) for i in range(3)]
    dec = {"t/1#0": {"agree": False}, "t/1#1": {"agree": True}}
    kept, pf = R.prefilter_keep(pool, dec, 1.0, 0, lambda k, s: 0.0, True, False)
    assert [s["sample_id"] for s in kept] == ["t/1#0", "t/1#1"] and pf["skipped_undecided"] == 1
    try:
        R.prefilter_keep(pool, dec, 0.2, 0, lambda k, s: 0.5, False, False)
        raise AssertionError("undecided steps must stop the full build")
    except SystemExit:
        pass


def test_allocate_and_student_per_episode():
    quotas = {"a": 0.5, "b": 0.3, "c": 0.2}
    al = R.allocate(100, {"a": 30, "b": 200, "c": -5}, quotas, {"a": 1000, "b": 1000, "c": 1000})
    assert sum(al.values()) == 100 and al["b"] > al["a"] and al["c"] == 0
    al = R.allocate(100, {"a": 10, "b": 10, "c": 0}, quotas, {"a": 1000, "b": 15, "c": 1000})
    assert sum(al.values()) == 100 and al["b"] == 15 and al["a"] >= 10
    pool = [S(f"s/{e}", i, 5, role="student", dom="a") for e in range(5) for i in range(5)]
    out = R.pick_student(pool, 2, {"a": 100}, lambda s: 0)
    assert len(out) == 10 and max(collections.Counter(s["meta"]["episode"] for s in out).values()) == 2
    assert R.student_capacity(pool, 2)["a"] == 10


def test_spread():
    assert R.spread(list(range(10)), 3) == [0, 4, 9] or R.spread(list(range(10)), 3) == [0, 5, 9]
    assert R.spread([1, 2], 5) == [1, 2]
    assert len(R.spread(list(range(7)), 6)) == 6


def test_audit_counts():
    mix = decl_ep("t/1", 3, "x\n" + MARK, tid="T1")
    for s in mix:
        s["meta"]["kind"] = "infeasible"
    bad = S("s/2", 1, 1, "answer", {"content": MARK + "\nfirst"}, role="student", kind="answer", terminal=True,
            tid="T2")
    bad["meta"]["kind"] = "infeasible"
    a = R.audit(mix + [bad], {"T1": "p", "T2": "q"}, {"T1": True, "T2": True})
    assert a["declaration_targets"] == 2 and a["declaration_targets_marker_last"] == 1
    assert a["declaration_targets_student"] == 1 and a["max_pattern_share"] == 0.5


def test_trim_add_slide_and_supersede():
    ep = "p1_teacher/a1/libreoffice_impress/T"
    acts = [("click_desktop", {}), ("write_desktop", {"content": "Q&A"}),
            ("write_desktop", {"content": "Wren Patel - deposit\nRoadmap"}), ("click_desktop", {}),
            ("hotkey_desktop", {"keys": ["ctrl", "a"]}), ("write_desktop", {"content": "Wren Patel - deposit"}),
            ("hotkey_desktop", {"keys": ["ctrl", "s"]}), ("zoom_desktop", {}), ("answer", {"content": "Done"})]
    pool = [S(ep, i + 1, len(acts), n, a, fam="impress_add_slide", terminal=(i == len(acts) - 1))
            for i, (n, a) in enumerate(acts)]
    pool += [S("p1_teacher/impfix_a1/libreoffice_impress/U", i, 20, fam="impress_add_slide", sub="impfix_a1")
             for i in range(1, 21)]
    out, st = M.trim_add_slide(pool)
    kept = sorted(s["meta"]["step"] for s in out if s["meta"]["episode"] == ep)
    assert kept == [1, 2, 3, 7, 9], kept               # prefix to the first body write + last ctrl+s + answer
    assert sum(1 for s in out if s["meta"]["src_sub"] == "impfix_a1") == 20   # re-run demos untouched
    eps = [{"role": "teacher", "sub": "a1", "task_id": "T", "excluded": None, "score": 1.0},
           {"role": "teacher", "sub": "impfix_a1", "task_id": "T", "excluded": None, "score": 1.0},
           {"role": "teacher", "sub": "a1", "task_id": "V", "excluded": None, "score": 1.0},
           {"role": "teacher", "sub": "impfix_a1", "task_id": "V", "excluded": None, "score": 0.0},
           {"role": "student", "sub": "s0", "task_id": "T", "excluded": None, "score": 0.0}]
    M.supersede_by_fix_reruns(eps)
    assert [e["excluded"] for e in eps] == ["superseded_by_fix_rerun", None, None, None, None]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
