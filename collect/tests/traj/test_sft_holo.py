"""Holo SFT converter: exact inference format, 3-image window, reasoning handling, step selection."""
import base64
import copy
import json
import os
import subprocess
import sys

from tests.traj.common import HOLO_RUN, ORCH, TmpCase, build_synth_holo_dir, read_jsonl

import cua22_traj as T
from cua22_traj import SFTOptions, Stats, iter_sft_holo
from cua22_traj.store import Store
from cua22_traj.util import iter_image_chunks, jsonable, strip_paths


def dump(o):
    return json.dumps(o)


class SFTBase(TmpCase):
    def setUp(self):
        super().setUp()
        self.sd = os.path.join(self.tmp, "store")
        T.ingest(HOLO_RUN, self.sd, source="osworld-test", split="train")
        self.recs = list(Store(self.sd).iter_records())
        self.by = {(r["task_id"], r["sample_idx"]): r for r in self.recs}

    def rec(self, tid, sample=0):
        return self.by[(tid, sample)]

    def samples(self, recs=None, **kw):
        stats = Stats()
        out = list(iter_sft_holo(self.recs if recs is None else recs, stats=stats, **kw))
        self.stats = stats
        return out

    @staticmethod
    def logged(rec):
        return [r["attempts"][-1]["request_messages"] for r in read_jsonl(os.path.join(rec["task_dir"], "agent_steps.jsonl"))]


class TestExactFormat(SFTBase):
    def test_prompt_equals_logged_request_for_every_trainable_step(self):
        out = self.samples(image_format="ref", allow_tool_error_targets=True, allow_override_targets=True)
        self.assertGreater(len(out), 30)
        by_id = {s["sample_id"]: s for s in out}
        n = 0
        for rec in self.recs:
            logged = self.logged(rec)
            for st in rec["steps"]:
                sid = f"{rec['traj_id']}#{st['step']}"
                if sid not in by_id:
                    continue
                s = by_id[sid]
                self.assertEqual(jsonable(strip_paths(s["messages"][:-1])), logged[st["step"] - 1], sid)
                n += 1
        self.assertEqual(n, len(out))

    def test_target_is_the_history_message_of_the_next_request(self):
        out = self.samples(image_format="ref", allow_tool_error_targets=True)
        by_id = {s["sample_id"]: s for s in out}
        checked = 0
        for rec in self.recs:
            logged = self.logged(rec)
            for st in rec["steps"][:-1]:
                sid = f"{rec['traj_id']}#{st['step']}"
                if sid not in by_id:
                    continue
                s = by_id[sid]
                nxt = logged[st["step"]]  # request of the following step
                self.assertEqual(jsonable(s["messages"][-1]), nxt[len(s["messages"]) - 1], sid)
                checked += 1
        self.assertGreater(checked, 15)

    def test_system_tools_and_template_kwargs(self):
        s = self.samples(image_format="ref")[0]
        rec = self.rec(s["meta"]["task_id"], s["meta"]["sample_idx"])
        self.assertEqual(s["messages"][0], {"role": "system", "content": rec["static"]["system_prompt"]})
        self.assertEqual(s["messages"][1], {"role": "user", "content": rec["instruction"]})
        self.assertEqual(s["tools"], rec["static"]["tools"])
        self.assertEqual(s["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(s["messages"][-1]["role"], "assistant")
        self.assertTrue(s["messages"][2]["content"][0]["text"] == "<observation>\n")

    def test_three_image_window_and_eviction(self):
        out = self.samples()
        self.assertLessEqual(max(s["meta"]["n_images_in_prompt"] for s in out), 3)
        s4 = next(s for s in out if s["sample_id"].endswith("t-done-0001#4"))
        self.assertEqual(s4["meta"]["n_images_in_prompt"], 3)
        texts = [c.get("text") for m in s4["messages"] for c in (m["content"] if isinstance(m["content"], list) else [])]
        self.assertIn("[screenshot evicted]", texts)
        self.assertEqual(sum(1 for m in s4["messages"] for c in (m["content"] if isinstance(m["content"], list) else [])
                             if c.get("type") == "image_url"), 3)
        s1 = next(s for s in out if s["sample_id"].endswith("t-done-0001#1"))
        self.assertEqual(s1["meta"]["n_images_in_prompt"], 1)

    def test_zoom_image_in_tool_message(self):
        out = self.samples()
        s = next(s for s in out if s["sample_id"].endswith("t-zoom-0003#2"))
        tool = [m for m in s["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool), 1)
        self.assertEqual([c["type"] for c in tool[0]["content"]], ["text", "image_url"])
        self.assertEqual(s["meta"]["n_images_in_prompt"], 3)  # obs1, zoom, obs2 -> all within the window

    def test_budget_alert_message_in_prompt(self):
        out = self.samples(image_format="ref", allow_override_targets=True)
        s = next(s for s in out if s["sample_id"].endswith("t-alert-answer-0009#3"))
        self.assertEqual(s["messages"][-2]["content"], "<system_alert>\nMAXIMUM BUDGET REACHED. This is your final turn: call `answer` now and nothing else.\n</system_alert>")
        self.assertEqual(s["meta"]["target_kind"], "answer")

    def test_assistant_content_none_is_preserved(self):
        s = next(s for s in self.samples() if s["sample_id"].endswith("t-done-0001#4"))
        self.assertIsNone(s["messages"][-1]["content"])
        self.assertEqual(s["messages"][-1]["tool_calls"][0]["function"]["name"], "answer")

    def test_synthetic_hand_written_dir(self):
        root = os.path.join(self.tmp, "synth")
        d = build_synth_holo_dir(root, n_steps=5)
        T.ingest(d, os.path.join(self.tmp, "ss"), source="synth", split="train")
        rec = list(Store(os.path.join(self.tmp, "ss")).iter_records())[0]
        out = list(iter_sft_holo([rec], image_format="ref"))
        self.assertEqual(len(out), 5)
        last = out[-1]["messages"]
        roles = [m["role"] for m in last]
        self.assertEqual(roles, ["system", "user"] + ["user", "assistant", "tool"] * 4 + ["user", "assistant"])
        n_img = [sum(1 for _ in iter_image_chunks(o["messages"][:-1])) for o in out]
        self.assertEqual([o["meta"]["n_images_in_prompt"] for o in out], [1, 2, 3, 3, 3])
        self.assertEqual(n_img, [1, 2, 3, 3, 3])


class TestReasoning(SFTBase):
    def test_default_has_no_reasoning_anywhere(self):
        for s in self.samples():
            self.assertNotIn("SECRET-REASONING", dump(s["messages"]))
            self.assertFalse(any("reasoning_content" in m or "reasoning" in m for m in s["messages"]))
            self.assertFalse(s["meta"]["has_reasoning"])

    def test_keep_reasoning_field_only_in_target(self):
        out = self.samples(keep_reasoning=True)
        self.assertTrue(out)
        for s in out:
            hist, tgt = s["messages"][:-1], s["messages"][-1]
            self.assertNotIn("SECRET-REASONING", dump(hist))
            self.assertFalse(any("reasoning_content" in m for m in hist))
            rec = self.rec(s["meta"]["task_id"], s["meta"]["sample_idx"])
            st = next(x for x in rec["steps"] if x["step"] == s["meta"]["step"])
            self.assertEqual(tgt["reasoning_content"], st["reasoning"].strip())
            self.assertEqual(tgt["content"], st["content"])  # content untouched in `field` mode
            self.assertTrue(s["meta"]["has_reasoning"])

    def test_keep_reasoning_think_tags(self):
        out = self.samples(keep_reasoning=True, reasoning_format="think_tags")
        for s in out:
            tgt = s["messages"][-1]
            self.assertNotIn("reasoning_content", tgt)
            self.assertTrue(tgt["content"].startswith("<think>\nSECRET-REASONING-"))
            self.assertIn("\n</think>\n\n", tgt["content"])
            self.assertNotIn("SECRET-REASONING", dump(s["messages"][:-1]))
        ans = next(s for s in out if s["sample_id"].endswith("t-done-0001#4"))  # content None before
        self.assertTrue(ans["messages"][-1]["content"].endswith("</think>\n\n"))

    def test_require_reasoning_drops_steps_without_it(self):
        rec = copy.deepcopy(self.rec("t-done-0001"))
        rec["steps"][1]["reasoning"] = None
        out = self.samples([rec], keep_reasoning=True, require_reasoning=True)
        self.assertEqual(sorted(s["meta"]["step"] for s in out), [1, 3, 4])
        self.assertEqual(self.stats["step_dropped_no_reasoning"], 1)

    def test_reasoning_in_history_is_refused(self):
        rec = copy.deepcopy(self.rec("t-done-0001"))
        rec["steps"][0]["tool_calls"] = copy.deepcopy(rec["steps"][0]["tool_calls"])
        rec["steps"][0]["content"] = "<think>\nLEAK\n</think>\nvisible"
        out = self.samples([rec])
        self.assertEqual(sorted(s["meta"]["step"] for s in out), [1])  # every later prompt carries the leak -> dropped
        self.assertEqual(self.stats["step_dropped_reasoning_in_history"], 3)


class TestImages(SFTBase):
    def first_image(self, s):
        return next(c for c in iter_image_chunks(s["messages"]))

    def test_formats(self):
        rec = self.rec("t-done-0001")
        s = self.samples([rec], image_format="image_url")[0]
        url = self.first_image(s)["image_url"]["url"]
        self.assertTrue(os.path.isabs(url) and os.path.isfile(url))
        s = self.samples([rec], image_format="image_url", image_url_mode="file")[0]
        self.assertTrue(self.first_image(s)["image_url"]["url"].startswith("file:///"))
        s = self.samples([rec], image_format="image")[0]
        c = self.first_image(s)
        self.assertEqual(c["type"], "image")
        self.assertTrue(os.path.isfile(c["image"]))
        s = self.samples([rec], image_format="image_url", image_url_mode="data")[0]
        u = self.first_image(s)["image_url"]["url"]
        self.assertTrue(u.startswith("data:image/png;base64,"))
        with open(url, "rb") as f:
            self.assertEqual(base64.b64decode(u.split(",", 1)[1]), f.read())
        s = self.samples([rec], image_format="ref")[0]
        self.assertEqual(self.first_image(s)["type"], "image_ref")
        self.assertIn("sha256", self.first_image(s))

    def test_bad_option_rejected(self):
        with self.assertRaises(ValueError):
            SFTOptions.from_kwargs(image_format="png")
        with self.assertRaises(TypeError):
            SFTOptions.from_kwargs(nope=1)


class TestTrainability(SFTBase):
    def steps_of(self, tid, **kw):
        return sorted(s["meta"]["step"] for s in self.samples([self.rec(tid)], **kw))

    def test_dropped_by_default(self):
        self.assertEqual(self.steps_of("t-notool-0005"), [3, 4])          # no tool call / length cut
        self.assertEqual(self.stats["step_dropped_no_tool_call"], 2)
        self.assertEqual(self.steps_of("t-toolerr-0004"), [4, 5])         # errored / skipped / invalid JSON
        self.assertEqual(self.steps_of("t-limit-evocua-0007"), [1, 2])    # step-limit override
        self.assertEqual(self.steps_of("t-limit-alert-0008"), [1, 2])

    def test_tool_error_and_override_flags(self):
        self.assertEqual(self.steps_of("t-toolerr-0004", allow_tool_error_targets=True), [1, 2, 3, 4, 5])
        self.assertEqual(self.steps_of("t-limit-evocua-0007", allow_override_targets=True), [1, 2, 3])

    def test_unverified_records_are_skipped(self):
        rec = copy.deepcopy(self.rec("t-done-0001"))
        rec["format_verified"] = False
        self.assertEqual(self.samples([rec]), [])
        self.assertEqual(self.stats["skipped_unverified"], 1)
        self.assertEqual(len(self.samples([rec], allow_unverified=True)), 4)

    def test_other_agent_skipped(self):
        rec = copy.deepcopy(self.rec("t-done-0001"))
        rec["agent"] = "qwen35"
        self.assertEqual(self.samples([rec]), [])
        self.assertEqual(self.stats["skipped_not_holo"], 1)

    def test_fallback_parser_steps_not_targets(self):
        rec = copy.deepcopy(self.rec("t-done-0001"))
        rec["steps"][1]["parse_notes"] = ["tool calls recovered from content by fallback qwen3_coder parser"]
        self.assertEqual(sorted(s["meta"]["step"] for s in self.samples([rec])), [1, 3, 4])

    def test_target_kinds(self):
        rec = self.rec("t-zoom-0003")
        k = {s["meta"]["step"]: s["meta"]["target_kind"] for s in self.samples([rec])}
        self.assertEqual(k, {1: "zoom", 2: "gui", 3: "gui", 4: "gui", 5: "answer"})
        k = {s["meta"]["step"]: s["meta"]["target_kind"] for s in self.samples([self.rec("t-done-0001")])}
        self.assertEqual(k[1], "gui")  # update_plan + click is a gui step
        self.assertEqual({s["meta"]["step"] for s in self.samples([rec], target_kinds=("zoom", "answer"))}, {1, 5})
        self.assertEqual({s["meta"]["step"] for s in self.samples([rec], terminal_only=True)}, {5})
        for s in self.samples([rec]):
            self.assertTrue(s["meta"]["tool_names"])


class TestSelection(SFTBase):
    def steps(self, **kw):
        return [s["meta"]["step"] for s in self.samples([self.rec("t-zoom-0003")], **kw)]

    def test_last_k_stride_max(self):
        self.assertEqual(self.steps(), [1, 2, 3, 4, 5])
        self.assertEqual(self.steps(steps="last_k", last_k=2), [4, 5])
        self.assertEqual(self.steps(steps="stride", stride=2), [1, 3, 5])
        self.assertEqual(self.steps(steps="stride", stride=3), [1, 4, 5])  # terminal kept
        self.assertEqual(self.steps(steps="stride", stride=3, keep_terminal=False), [1, 4])
        a = self.steps(max_samples_per_traj=3, seed=1)
        self.assertEqual(len(a), 3)
        self.assertIn(5, a)  # terminal step survives subsampling
        self.assertEqual(a, self.steps(max_samples_per_traj=3, seed=1))  # deterministic
        self.assertEqual(len(self.steps(max_samples_per_traj=3, seed=1, keep_terminal=False)), 3)

    def test_samples_are_in_trajectory_order(self):
        out = self.samples()
        keyed = [(s["meta"]["traj_id"], s["meta"]["step"]) for s in out]
        for tid in {k[0] for k in keyed}:
            steps = [st for t, st in keyed if t == tid]
            self.assertEqual(steps, sorted(steps))


class TestWeightsAndArguments(SFTBase):
    def test_weights(self):
        out = self.samples([self.rec("t-zoom-0003")], weight_answer=3.0)
        self.assertEqual([s["weight"] for s in out], [1, 1, 1, 1, 3.0])
        out = self.samples([self.rec("t-zoom-0003")], per_traj_normalize=True)
        self.assertAlmostEqual(sum(s["weight"] for s in out), 1.0)
        out = self.samples([self.rec("t-zoom-0003")], weight_fn=lambda rec, st, kind: 0.5 if kind == "gui" else 2.0)
        self.assertEqual([s["weight"] for s in out], [2.0, 0.5, 0.5, 0.5, 2.0])
        self.assertTrue(all("_w" not in s for s in out))

    def test_arguments_dict(self):
        out = self.samples([self.rec("t-done-0001")], arguments_format="dict")
        s = out[-1]
        calls = [tc for m in s["messages"] if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
        self.assertTrue(calls and all(isinstance(tc["function"]["arguments"], dict) for tc in calls))
        raw = self.samples([self.rec("t-done-0001")])[-1]
        self.assertTrue(all(isinstance(tc["function"]["arguments"], str)
                            for m in raw["messages"] if m["role"] == "assistant" for tc in m.get("tool_calls", [])))

    def test_unparseable_arguments_dropped_in_dict_mode(self):
        out = self.samples([self.rec("t-toolerr-0004")], arguments_format="dict", allow_tool_error_targets=True)
        # the malformed-JSON call (step 3) can never be rendered by a chat template; later prompts contain it
        self.assertEqual(sorted(s["meta"]["step"] for s in out), [1, 2])
        self.assertEqual(self.stats["step_dropped_bad_arguments"], 3)


class TestCli(SFTBase):
    def test_sft_holo_cli(self):
        env = dict(os.environ, PYTHONPATH=ORCH)
        out = os.path.join(self.tmp, "o.jsonl")
        r = subprocess.run([sys.executable, "-m", "cua22_traj", "sft-holo", "--store", self.sd, "--out", out,
                            "--keep-reasoning", "--image-format", "image", "--steps", "last_k", "--last-k", "2"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = read_jsonl(out)
        self.assertTrue(rows)
        self.assertIn("kept", r.stderr)
        self.assertTrue(all(row["meta"]["success"] for row in rows))  # default filter = rejection sampling
        self.assertTrue(all(row["messages"][-1].get("reasoning_content") for row in rows))
        self.assertEqual(max(sum(1 for _ in iter_image_chunks(row["messages"])) for row in rows), 3)
        # --ids replaces the inline filter; --no-filter converts failures too
        ids = os.path.join(self.tmp, "ids.txt")
        with open(ids, "w") as f:
            f.write("traj_run_holo/holo4-27b/os/t-done-0001/s1\n")
        r = subprocess.run([sys.executable, "-m", "cua22_traj", "sft-holo", "--store", self.sd, "--out", out,
                            "--ids", ids], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual({row["meta"]["sample_idx"] for row in read_jsonl(out)}, {1})
        r = subprocess.run([sys.executable, "-m", "cua22_traj", "sft-holo", "--store", self.sd, "--out", out,
                            "--no-filter"], capture_output=True, text=True, env=env)
        rows = read_jsonl(out)
        self.assertFalse(all(row["meta"]["success"] for row in rows))
