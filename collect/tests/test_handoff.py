"""Offline tests for the P3 handoff mode (lib/handoff/, handoff_queue.py, handoff_report.py, cua22_traj/handoff.py).

Run from the orchestrate dir with the OSWorld python (needs openai + PIL and the OSWorld tree for mm_agents.holo):
  OSWORLD_DIR=~/cua22/OSWorld ~/cua22/envs/osworld/bin/python -m unittest tests.test_handoff -v
No GPU, VM or network: the models are FakeClients (vLLM-shaped completions), the VM is OSWorld's FakeEnv fixture.
"""
from __future__ import annotations

import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import warnings

warnings.simplefilter("ignore", ResourceWarning)

ORCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OSW = os.path.abspath(os.path.expanduser(os.environ.get("OSWORLD_DIR", "~/cua22/OSWorld")))
for p in (OSW, os.path.join(OSW, "scripts", "python"), os.path.join(OSW, "tests", "cua22"),
          os.path.join(ORCH, "lib", "handoff"), ORCH):
    if p not in sys.path:
        sys.path.insert(0, p)

from fixtures import Args, FakeClient, FakeEnv, make_png, vllm_completion  # noqa: E402
from PIL import Image  # noqa: E402

import lib_run_single_cua22 as lrs  # noqa: E402
from mm_agents.holo.trace import ImageStore  # noqa: E402
from handoff_agent import HandoffAgent  # noqa: E402
import kpick  # noqa: E402
import run_multienv_handoff as RH  # noqa: E402
from cua22_traj.loader import load_task_dir  # noqa: E402
from cua22_traj import handoff as TH  # noqa: E402

STUDENT = {"model": "sftv1_full", "base_url": "http://127.0.0.1:18086/v1"}
TEACHER = {"model": "holo4-27b", "base_url": "http://127.0.0.1:18082/v1"}


def click(x=100, y=200, el="OK button"):
    return ("click_desktop", {"element": el, "x": x, "y": y, "button": "left"})


def answer(text="Done."):
    return ("answer", {"content": text})


def resp(*calls, model="m"):
    return vllm_completion(content="Doing the next thing.", reasoning="Thinking.\n", tool_calls=calls, model=model)


def make(k, s_script, t_script, tmp, student_answer="handoff", **kw):
    sc, tc = FakeClient(s_script), FakeClient(t_script)
    ag = HandoffAgent(k=k, student=STUDENT, teacher=TEACHER, student_answer=student_answer, student_client=sc,
                      teacher_client=tc, date="2026-12-01", api_retries=2, max_steps=kw.pop("max_steps", 50),
                      final_step_policy="none", infeasible_rule="h_marker_anywhere", **kw)
    return ag, sc, tc


def run_episode(ag, tmp, env=None, max_steps=50):
    env = env or FakeEnv()
    args = Args()
    args.result_dir = tmp
    example = {"id": "t-1", "instruction": "Do the thing.", "evaluator": {"func": "x"}}
    scores = []
    res = lrs.run_single_example_cua22(ag, env, example, max_steps, example["instruction"], args, tmp, scores,
                                       sleep_fn=lambda s: None)
    return res, env


def jl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


class TestHandoffAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_switch_after_k_with_history(self):
        ag, sc, tc = make(2, [resp(click(1, 1)), resp(click(2, 2))], [resp(click(3, 3)), resp(answer())], self.tmp)
        res, env = run_episode(ag, self.tmp)
        self.assertEqual(res, 1)
        self.assertEqual(ag.actors, ["student", "student", "teacher", "teacher"])
        self.assertEqual(ag.handoff_step, 3)
        self.assertEqual(len(sc.requests), 2)
        self.assertEqual(len(tc.requests), 2)
        self.assertTrue(all(r["model"] == "sftv1_full" for r in sc.requests))
        self.assertTrue(all(r["model"] == "holo4-27b" for r in tc.requests))
        # the teacher's first request carries the student's turns (tool-call ids) and 3 observation images
        first_t = tc.requests[0]["messages"]
        ass = [m for m in first_t if m["role"] == "assistant"]
        self.assertEqual(len(ass), 2)
        s_ids = [m["tool_calls"][0]["id"] for m in ag.messages if m["role"] == "assistant"][:2]
        self.assertEqual([m["tool_calls"][0]["id"] for m in ass], s_ids)
        imgs = [c for m in first_t if m["role"] == "user" and isinstance(m["content"], list) for c in m["content"]
                if c.get("type") == "image_url"]
        self.assertEqual(len(imgs), 3)
        self.assertEqual(first_t[0]["content"], sc.requests[0]["messages"][0]["content"])   # same system prompt
        recs = jl(os.path.join(self.tmp, "agent_steps.jsonl"))
        self.assertEqual([r["actor"] for r in recs], ag.actors)
        self.assertEqual([r["request"]["model"] for r in recs], ["sftv1_full"] * 2 + ["holo4-27b"] * 2)
        static = json.load(open(os.path.join(self.tmp, "agent_request_static.json")))
        self.assertEqual(static["model"], "holo4-27b")
        self.assertEqual(static["handoff"]["k"], 2)
        self.assertEqual(env.action_history[-1], "DONE")

    def test_k0_teacher_only(self):
        ag, sc, tc = make(0, [], [resp(click()), resp(answer())], self.tmp)
        res, _ = run_episode(ag, self.tmp)
        self.assertEqual(res, 1)
        self.assertEqual(ag.actors, ["teacher", "teacher"])
        self.assertEqual(len(sc.requests), 0)
        self.assertEqual(ag.handoff_step, 1)

    def test_student_answer_before_k_rolled_back(self):
        ag, sc, tc = make(3, [resp(click(1, 1)), resp(answer("[TASK=INFEASIBLE]"))], [resp(click(5, 5)), resp(answer())],
                          self.tmp)
        res, env = run_episode(ag, self.tmp)
        self.assertEqual(res, 1)
        self.assertEqual(ag.actors, ["student", "teacher", "teacher"])
        self.assertEqual(ag.handoff_step, 2)
        self.assertEqual(len(ag.discarded), 1)
        self.assertNotIn("FAIL", env.action_history)
        recs = jl(os.path.join(self.tmp, "agent_steps.jsonl"))
        self.assertEqual([r["step"] for r in recs], [1, 2, 3])
        disc = jl(os.path.join(self.tmp, "handoff_discarded.jsonl"))
        self.assertEqual(disc[0]["terminal"], "FAIL")
        # teacher step 2 sees the same observation the student answered on, and no trace of the discarded answer
        t0 = tc.requests[0]["messages"]
        self.assertEqual(sum(1 for m in t0 if m["role"] == "assistant"), 1)
        self.assertFalse(any("INFEASIBLE" in json.dumps(m) for m in t0 if m["role"] in ("assistant", "tool")))
        # the trajectory is exactly replayable by the converters
        rec = load_task_dir(self.tmp)
        self.assertTrue(rec["format_verified"], rec["format_detail"])

    def test_student_answer_accept(self):
        ag, sc, tc = make(3, [resp(answer())], [], self.tmp, student_answer="accept")
        res, _ = run_episode(ag, self.tmp)
        self.assertEqual(ag.actors, ["student"])
        self.assertEqual(len(tc.requests), 0)

    def test_step_cap_is_total(self):
        ag, sc, tc = make(2, [resp(click(1, 1)), resp(click(2, 2))], [resp(click(3, 3 + i)) for i in range(3)],
                          self.tmp, max_steps=5)
        res, env = run_episode(ag, self.tmp, max_steps=5)
        self.assertEqual(len(ag.actors), 5)
        self.assertEqual(ag.actors.count("teacher"), 3)
        self.assertEqual(res, 0)

    def test_per_actor_sampling(self):
        s = dict(STUDENT, temperature=1.0)
        sc, tc = FakeClient([resp(click())]), FakeClient([resp(answer())])
        ag = HandoffAgent(k=1, student=s, teacher=dict(TEACHER, top_k=5), student_client=sc, teacher_client=tc,
                          date="2026-12-01", final_step_policy="none")
        run_episode(ag, self.tmp)
        self.assertEqual(sc.requests[0]["temperature"], 1.0)
        self.assertEqual(sc.requests[0]["extra_body"]["top_k"], 20)
        self.assertEqual(tc.requests[0]["temperature"], 0.8)
        self.assertEqual(tc.requests[0]["extra_body"]["top_k"], 5)


class TestOutputsAndConverters(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.d = os.path.join(self.tmp, "results", "h", "pyautogui", "screenshot", "handoff", "chrome", "t-1__h00")
        os.makedirs(self.d)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _episode(self):
        ag, sc, tc = make(2, [resp(click(1, 1)), resp(click(2, 2))], [resp(click(3, 3)), resp(answer())], self.d)
        run_episode(ag, self.d)
        spec = {"k": 2, "student": STUDENT, "teacher": TEACHER,
                "block": {"episode_id": "t-1__h00", "source_task_id": "t-1", "k": 2, "k_mode": "uniform", "T": 9,
                          "split": "train", "source": "v2", "student": STUDENT, "teacher": TEACHER}}
        doc = RH.annotate_outputs(self.d, ag, spec, {"id": "t-1"})
        return ag, doc

    def test_annotate_outputs(self):
        ag, doc = self._episode()
        rows = [r for r in jl(os.path.join(self.d, "traj.jsonl"))]
        self.assertEqual([r["actor"] for r in rows], ["student", "student", "teacher", "teacher"])
        summ = json.load(open(os.path.join(self.d, "summary.json")))
        self.assertEqual(summ["handoff"]["n_teacher_steps"], 2)
        self.assertEqual(doc["k_mode"], "uniform")
        self.assertEqual(doc["result"], 1.0)
        self.assertEqual(doc["source_task_id"], "t-1")

    def test_converter_teacher_only(self):
        self._episode()
        rec = load_task_dir(self.d)
        self.assertTrue(rec["format_verified"], rec["format_detail"])
        TH.annotate(rec)
        self.assertEqual([s["actor"] for s in rec["steps"]], ["student", "student", "teacher", "teacher"])
        self.assertEqual(rec["teacher_model"], "holo4-27b")
        kept, why = TH.select_handoff([rec])
        self.assertEqual(len(kept), 1, why)
        samples = list(TH.iter_sft_holo_handoff(kept))
        self.assertEqual([s["meta"]["step"] for s in samples], [3, 4])
        self.assertTrue(all(s["meta"]["actor"] == "teacher" for s in samples))
        first = samples[0]["messages"]
        self.assertEqual(sum(1 for m in first if m["role"] == "assistant"), 3)   # 2 student turns in history + target
        self.assertEqual(first[-1]["role"], "assistant")
        # the existing (unchanged) converter still works on the dir and gives all 4 steps
        from cua22_traj.sft import iter_sft_holo
        self.assertEqual(len(list(iter_sft_holo([load_task_dir(self.d)]))), 4)

    def test_report(self):
        self._episode()
        import handoff_report
        e, probs = handoff_report.check_episode(self.d)
        self.assertEqual(probs, [])
        self.assertEqual(e["carry"]["student_tool_call_ids_present"], 2)
        self.assertEqual(handoff_report.main([self.tmp, "--quiet"]), 0)


def write_prior(d, sigs_and_shots):
    """Synthetic prior attempt: agent_steps.jsonl with given (tool_call, screenshot index) per step."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "agent_steps.jsonl"), "w") as f:
        for i, (call, shot) in enumerate(sigs_and_shots, 1):
            fn = f"step_{i - 1}.png"
            with open(os.path.join(d, fn), "wb") as g:
                g.write(make_png(shot, size=(320, 180)))
            name, args = call
            rec = {"step": i, "tool_calls": [{"id": f"c{i}", "type": "function",
                                              "function": {"name": name, "arguments": json.dumps(args)}}],
                   "attempts": [{"request_messages": [
                       {"role": "user", "content": [{"type": "text", "text": "<observation>\n"},
                                                    {"type": "image_ref", "file": fn, "sha256": "x"},
                                                    {"type": "text", "text": "\n</observation>"}]}]}]}
            f.write(json.dumps(rec) + "\n")


class TestKPick(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_repeat_third_time_in_window(self):
        A1, A2, A3 = click(500, 300, "a"), click(510, 305, "b"), click(495, 300)   # within 15 units: same action
        write_prior(self.tmp, [(click(1, 1), 0), (A1, 2), (click(900, 900), 2), (A2, 2), (A3, 2), (click(9, 9), 3)])
        self.assertEqual(kpick.first_loop_step(self.tmp), {"step": 5, "kind": "repeat"})

    def test_two_repeats_are_not_a_loop(self):
        write_prior(self.tmp, [(click(5, 5), 0), (click(5, 5), 0), (click(80, 80), 1)])
        self.assertIsNone(kpick.first_loop_step(self.tmp))

    def test_window_is_six_steps(self):
        A = click(500, 300)
        steps = [(A, 0)] + [(click(100 * i, 100), 0) for i in range(1, 4)] + [(A, 0)] + [(click(5, 900), 0), (A, 0)]
        # A at steps 1, 5, 7: steps 1 and 7 are 7 apart -> only 2 in any 6-step window
        write_prior(self.tmp, steps)
        self.assertIsNone(kpick.first_loop_step(self.tmp))
        write_prior(self.tmp, steps[:5] + [(A, 0)])                  # A at 1, 5, 6 -> 3rd time at step 6
        self.assertEqual(kpick.first_loop_step(self.tmp), {"step": 6, "kind": "repeat"})

    def test_tolerance_and_text(self):
        self.assertFalse(kpick.same_action(kpick.action({"tool_calls": [{"function": {"name": "click_desktop", "arguments": json.dumps({"x": 500, "y": 300})}}]}),
                                           kpick.action({"tool_calls": [{"function": {"name": "click_desktop", "arguments": json.dumps({"x": 516, "y": 300})}}]})))
        t = lambda txt: kpick.action({"tool_calls": [{"function": {"name": "type_text", "arguments": json.dumps({"text": txt})}}]})
        self.assertTrue(kpick.same_action(t("abc"), t("abc")))
        self.assertFalse(kpick.same_action(t("abc"), t("abd")))

    def test_same_action_different_screen_is_not_a_loop(self):
        write_prior(self.tmp, [(click(5, 5), 0), (click(5, 5), 1), (click(5, 5), 2), (click(5, 5), 3)])
        self.assertIsNone(kpick.first_loop_step(self.tmp))

    def test_cycle(self):
        A, B = click(100, 100), click(600, 600)
        write_prior(self.tmp, [(click(900, 70), 9), (A, 0), (B, 1), (A, 0), (B, 1), (A, 0)])
        self.assertEqual(kpick.first_loop_step(self.tmp), {"step": 5, "kind": "cycle"})

    def test_clean_teacher_probs(self):
        n, c = 20000, {}
        rng = random.Random(2)
        for _ in range(n):
            m = kpick.draw_k(30, 12, rng, kpick.probs_for(True))["mode"]
            c[m] = c.get(m, 0) + 1
        self.assertAlmostEqual(c["zero"] / n, 0.1, delta=0.012)
        self.assertAlmostEqual(c["uniform"] / n, 0.7, delta=0.015)
        self.assertAlmostEqual(c["loop"] / n, 0.2, delta=0.012)

    def test_near_identical(self):
        a = kpick._Obs(self.tmp)
        img = Image.new("RGB", (320, 180), (100, 100, 100))
        img.save(os.path.join(self.tmp, "a.png"))
        img.putpixel((5, 5), (255, 0, 0))     # a cursor-sized change
        img.save(os.path.join(self.tmp, "b.png"))
        Image.new("RGB", (320, 180), (200, 10, 10)).save(os.path.join(self.tmp, "c.png"))
        self.assertTrue(kpick.near(a.get("a.png"), a.get("b.png")))
        self.assertFalse(kpick.near(a.get("a.png"), a.get("c.png")))

    def test_draw_distribution_and_ranges(self):
        rng = random.Random(1)
        n, c = 20000, {"zero": 0, "uniform": 0, "loop": 0}
        ks = []
        for _ in range(n):
            d = kpick.draw_k(30, 12, rng)
            c[d["mode"]] += 1
            if d["mode"] == "uniform":
                ks.append(d["k"])
            if d["mode"] == "loop":
                self.assertEqual(d["k"], 11)
        self.assertAlmostEqual(c["zero"] / n, 0.3, delta=0.015)
        self.assertAlmostEqual(c["uniform"] / n, 0.5, delta=0.015)
        self.assertAlmostEqual(c["loop"] / n, 0.2, delta=0.015)
        self.assertEqual((min(ks), max(ks)), (2, 15))
        for T in (3, 7):
            got = {kpick.draw_k(T, None, random.Random(s))["k"] for s in range(3000)}
            self.assertEqual(got - {0}, set(range(2, T + 1)))

    def test_fallbacks(self):
        modes = {kpick.draw_k(1, None, random.Random(s))["mode"] for s in range(500)}
        self.assertEqual(modes, {"zero", "uniform_fallback0", "loop_fallback0"})
        d = [kpick.draw_k(10, None, random.Random(s)) for s in range(500)]
        self.assertTrue(any(x["mode"] == "loop_fallback_uniform" and 2 <= x["k"] <= 10 for x in d))
        capped = [kpick.draw_k(50, 49, random.Random(s)) for s in range(500)]
        self.assertTrue(all(x["k"] == 40 for x in capped if x["mode"].startswith("loop")))


class TestQueueBuilder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.tcd = os.path.join(self.tmp, "tasks")
        os.makedirs(os.path.join(self.tcd, "examples", "chrome"))
        for t in ("t-a", "t-b", "t-dev"):
            json.dump({"id": t, "instruction": f"do {t}", "config": [], "evaluator": {"func": "check"}},
                      open(os.path.join(self.tcd, "examples", "chrome", t + ".json"), "w"))
        self.man = os.path.join(self.tmp, "manifest.jsonl")
        with open(self.man, "w") as f:
            for t, s in (("t-a", "train"), ("t-b", "train"), ("t-dev", "dev")):
                f.write(json.dumps({"id": t, "split": s}) + "\n")
        self.prior = os.path.join(self.tmp, "prior")
        write_prior(self.prior, [(click(i, i), i) for i in range(1, 9)])
        self.run = os.path.join(self.tmp, "run_h")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def plan(self, lines):
        p = os.path.join(self.tmp, "plan.jsonl")
        with open(p, "w") as f:
            for ln in lines:
                f.write(json.dumps({"domain": "chrome", "task_config_dir": self.tcd, "split": "train", **ln}) + "\n")
        return p

    def build(self, plan, *extra):
        cmd = [sys.executable, os.path.join(ORCH, "handoff_queue.py"), self.run, plan, "--manifest", self.man,
               "--eval-meta", os.path.join(self.tmp, "none.json"), "--create", "--bs", "2", *extra]
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_build(self):
        p = self.plan([{"task_id": "t-a", "k": 3, "n": 2},
                       {"task_id": "t-b", "k": None, "prior_attempt": self.prior, "n": 3,
                        "student": {"model": "other_lora"}}])
        r = self.build(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        eps = jl(os.path.join(self.run, "episodes.jsonl"))
        self.assertEqual([e["episode_id"] for e in eps],
                         ["t-a__h00", "t-a__h01", "t-b__h00", "t-b__h01", "t-b__h02"])
        self.assertEqual(eps[0]["k"], 3)
        self.assertEqual(eps[2]["T"], 8)
        self.assertEqual(eps[2]["student"], {"model": "other_lora"})
        self.assertNotIn("student", eps[0])          # not pinned: the claiming worker decides the endpoints
        self.assertNotIn("teacher", eps[0])
        cfg = json.load(open(os.path.join(self.run, "handoff_taskcfg", "examples", "chrome", "t-b__h01.json")))
        self.assertEqual(cfg["id"], "t-b")
        self.assertEqual(cfg["cua22_handoff"]["episode_id"], "t-b__h01")
        qs = sorted(x for x in os.listdir(os.path.join(self.run, "queue")) if x.endswith(".opts.json"))
        self.assertEqual(len(qs), 3)
        opts = json.load(open(os.path.join(self.run, "queue", qs[0])))
        self.assertEqual(opts["model"], "handoff")
        self.assertEqual(opts["result_subdir"], "h")
        self.assertTrue(opts["task_config_dir"].endswith("handoff_taskcfg"))
        ea = opts["extra_args"]
        self.assertNotIn("--handoff_student_url", ea)
        self.assertNotIn("--handoff_teacher_url", ea)
        self.assertIn("h_marker_anywhere", ea)
        self.assertEqual(ea[ea.index("--settle_after_reset") + 1], "20")
        # deterministic k draws: a rebuild into a fresh run gives the same k
        k1 = [e["k"] for e in eps]
        shutil.rmtree(self.run)
        self.build(p)
        self.assertEqual([e["k"] for e in jl(os.path.join(self.run, "episodes.jsonl"))], k1)
        # adding to an existing run continues episode numbers and batch names
        r = self.build(self.plan([{"task_id": "t-a", "k": 0}]))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.run, "handoff_taskcfg", "examples", "chrome", "t-a__h02.json")))
        self.assertTrue(os.path.exists(os.path.join(self.run, "queue", "h003.json")))

    def test_duplicate_lines_and_incremental(self):
        prior2 = os.path.join(self.tmp, "prior2")
        write_prior(prior2, [(click(i, i), i) for i in range(1, 5)])
        p = self.plan([{"task_id": "t-b", "k": None, "prior_attempt": self.prior, "clean_teacher": True},
                       {"task_id": "t-b", "k": None, "prior_attempt": prior2},
                       {"task_id": "t-b", "k": None, "prior_attempt": prior2}])
        r = self.build(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        eps = jl(os.path.join(self.run, "episodes.jsonl"))
        self.assertEqual([e["episode_id"] for e in eps], ["t-b__h00", "t-b__h01"])
        self.assertEqual([e["T"] for e in eps], [8, 4])
        self.assertEqual(eps[0]["k_probs"], [0.1, 0.7, 0.2])
        self.assertEqual(eps[1]["k_probs"], [0.3, 0.5, 0.2])
        r = self.build(p)                               # same plan again: everything already queued
        self.assertIn("nothing new", r.stdout)
        self.assertEqual(len(jl(os.path.join(self.run, "episodes.jsonl"))), 2)

    def test_hygiene_refusal(self):
        r = self.build(self.plan([{"task_id": "t-a", "k": 1}, {"task_id": "t-dev", "k": 1}]))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("REFUSED", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.run, "episodes.jsonl")))
        r = self.build(self.plan([{"task_id": "t-a", "k": 1, "split": "dev"}]))
        self.assertIn("REFUSED", r.stderr)
        em = os.path.join(self.tmp, "eval.json")
        json.dump({"chrome": ["t-a"]}, open(em, "w"))
        cmd = [sys.executable, os.path.join(ORCH, "handoff_queue.py"), self.run, self.plan([{"task_id": "t-a", "k": 1}]),
               "--manifest", self.man, "--eval-meta", em, "--create"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertIn("P2 eval set", r.stderr)


class TestRunner(unittest.TestCase):
    """run_multienv_handoff.run_env_tasks end to end with a stub DesktopEnv and fake clients."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_run_env_tasks(self):
        tcd = os.path.join(self.tmp, "tc")
        os.makedirs(os.path.join(tcd, "examples", "chrome"))
        blk = {"episode_id": "t-1__h00", "source_task_id": "t-1", "k": 1, "k_mode": "fixed",
               "student": {"model": "stud"}, "teacher": {"model": "teach"}}
        json.dump({"id": "t-1", "instruction": "Do it.", "evaluator": {"func": "x"}, "cua22_handoff": blk},
                  open(os.path.join(tcd, "examples", "chrome", "t-1__h00.json"), "w"))
        scripts = {"stud": FakeClient([resp(click())]), "teach": FakeClient([resp(answer())])}
        orig_build = RH.build_agent

        def build(args, spec):
            ag = orig_build(args, spec)
            ag._clients = {"student": scripts[spec["student"]["model"]], "teacher": scripts[spec["teacher"]["model"]]}
            ag._client = ag._clients[ag.actor]
            return ag

        de = types.ModuleType("desktop_env.desktop_env")
        de.DesktopEnv = lambda **kw: FakeEnv()
        sys.modules.setdefault("desktop_env", types.ModuleType("desktop_env"))
        saved = sys.modules.get("desktop_env.desktop_env")
        sys.modules["desktop_env.desktop_env"] = de
        RH.build_agent = build
        saved_sleep = lrs.time.sleep
        lrs.time.sleep = lambda s: None
        try:
            args = RH.build_parser().parse_args([
                "--agent", "holo", "--model", "handoff", "--test_config_base_dir", tcd, "--result_dir", self.tmp,
                "--settle_after_reset", "0", "--settle_before_eval", "0", "--sleep_after_execution", "0",
                "--handoff_student_url", "http://s/v1", "--handoff_teacher_url", "http://t/v1"])

            class Q:
                items = [("chrome", "t-1__h00")]

                def get(self, timeout=None):
                    if not self.items:
                        raise Exception("empty")
                    return self.items.pop()
            scores = []
            RH.run_env_tasks(Q(), args, scores)
        finally:
            RH.build_agent = orig_build
            lrs.time.sleep = saved_sleep
            if saved is not None:
                sys.modules["desktop_env.desktop_env"] = saved
            else:
                del sys.modules["desktop_env.desktop_env"]
        d = os.path.join(self.tmp, "pyautogui", "screenshot", "handoff", "chrome", "t-1__h00")
        self.assertEqual(open(os.path.join(d, "result.txt")).read().strip(), "1")
        ho = json.load(open(os.path.join(d, "handoff.json")))
        self.assertEqual(ho["actors"], ["student", "teacher"])
        self.assertEqual(ho["student"], {"model": "stud", "base_url": "http://s/v1"})
        self.assertEqual(ho["teacher"]["model"], "teach")
        self.assertEqual(ho["k_mode"], "fixed")

    def test_spec_defaults_and_override(self):
        args = RH.build_parser().parse_args(["--agent", "holo", "--model", "handoff",
                                             "--handoff_student_url", "http://s/v1", "--handoff_teacher_url", "http://t/v1",
                                             "--handoff_teacher_sampling", '{"temperature": 0.6}'])
        sp = RH.episode_spec(args, {"cua22_handoff": {"k": 4, "student": {"base_url": "http://s2/v1"}}})
        self.assertEqual(sp["k"], 4)
        self.assertEqual(sp["student"], {"model": "sftv1_full", "base_url": "http://s2/v1"})
        self.assertEqual(sp["teacher"], {"model": "holo4-27b", "base_url": "http://t/v1", "temperature": 0.6})
        with self.assertRaises(RuntimeError):
            RH.episode_spec(args, {})
        args.handoff_k = 0
        self.assertEqual(RH.episode_spec(args, {})["k"], 0)

    def test_api_route_guard(self):
        def spec(turl, tmodel):
            args = RH.build_parser().parse_args(["--agent", "holo", "--model", "handoff", "--handoff_k", "2",
                                                 "--handoff_student_url", "http://127.0.0.1:18086/v1",
                                                 "--handoff_teacher_url", turl, "--handoff_teacher_model", tmodel])
            return RH.episode_spec(args, {})
        self.assertEqual(spec("http://127.0.0.1:18087/v1", "holo4-27b")["teacher"]["model"], "holo4-27b")
        self.assertEqual(spec("http://127.0.0.1:18088/v1", "holo4-27b-api")["teacher"]["model"], "holo4-27b-api")
        with self.assertRaisesRegex(RuntimeError, "route refused"):
            spec("http://127.0.0.1:18088/v1", "holo4-27b")       # local name on the API tunnel: would spend credit
        with self.assertRaisesRegex(RuntimeError, "route refused"):
            spec("http://127.0.0.1:18087/v1", "holo4-27b-api")   # API name on the local teacher
        with self.assertRaisesRegex(RuntimeError, "route refused"):
            spec("http://127.0.0.1:18083/v1", "holo4-27b")

    def test_feed_runner_can_load_it(self):
        sys.path.insert(0, os.path.join(ORCH, "lib"))
        import feed_runner
        mod = feed_runner.load_target(os.path.join(ORCH, "lib", "handoff", "run_multienv_handoff.py"))
        for attr in ("run_env_tasks", "test", "main", "lrs", "logger", "processes"):
            self.assertTrue(hasattr(mod, attr), attr)


if __name__ == "__main__":
    unittest.main()
