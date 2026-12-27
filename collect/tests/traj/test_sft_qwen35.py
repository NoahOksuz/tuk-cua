"""Qwen3.5 control SFT converter."""
import copy
import json
import os
import subprocess
import sys
import unittest

from tests.traj.common import ORCH, QWEN_RUN, TmpCase, read_jsonl

import cua22_traj as T
from cua22_traj import Stats, iter_sft_qwen35
from cua22_traj import qwen35 as Q
from cua22_traj.store import Store
from cua22_traj.util import iter_image_chunks, jsonable, strip_paths


class QBase(TmpCase):
    def setUp(self):
        super().setUp()
        self.sd = os.path.join(self.tmp, "store")
        T.ingest(QWEN_RUN, self.sd, source="osworld-test", split="train")
        self.recs = list(Store(self.sd).iter_records())
        self.by = {r["task_id"]: r for r in self.recs}

    def samples(self, recs=None, **kw):
        self.stats = Stats()
        return list(iter_sft_qwen35(self.recs if recs is None else recs, stats=self.stats, **kw))


class TestQwenSamples(QBase):
    def test_prompt_equals_logged_request(self):
        out = self.samples(image_format="ref")
        self.assertEqual(len(out), 7)  # 5 + 2 trainable of 3 (the unparseable step is not a target)
        by_id = {s["sample_id"]: s for s in out}
        for rec in self.recs:
            raw = read_jsonl(os.path.join(rec["task_dir"], "agent_steps.jsonl"))
            for st in rec["steps"]:
                sid = f"{rec['traj_id']}#{st['step']}"
                if sid in by_id:
                    self.assertEqual(jsonable(strip_paths(by_id[sid]["messages"][:-1])),
                                     raw[st["step"] - 1]["attempts"][0]["request_messages"], sid)

    def test_structure_and_target(self):
        out = self.samples()
        s = next(s for s in out if s["sample_id"].endswith("q-done-0001#2"))
        self.assertIsNone(s["tools"])
        self.assertEqual(s["messages"][0]["role"], "system")
        self.assertIn("computer_use", s["messages"][0]["content"][0]["text"])
        tgt = s["messages"][-1]
        self.assertEqual(tgt["role"], "assistant")
        self.assertTrue(tgt["content"][0]["text"].startswith("<think>\n\n</think>\n\nAction: click settings\n<tool_call>"))
        self.assertEqual((s["meta"]["agent"], s["meta"]["target_kind"], s["meta"]["action"]), ("qwen35", "gui", "left_click"))
        last = next(s for s in out if s["sample_id"].endswith("q-done-0001#5"))
        self.assertEqual((last["meta"]["target_kind"], last["meta"]["action"]), ("answer", "terminate"))

    def test_folded_screenshots_and_image_window(self):
        out = self.samples()
        s5 = next(s for s in out if s["sample_id"].endswith("q-done-0001#5"))
        txt = json.dumps(s5["messages"])
        self.assertIn("This screenshot has been collapsed.", txt)
        self.assertLessEqual(s5["meta"]["n_images_in_prompt"], 2)  # image_max=2 in the fixture agent
        imgs = list(iter_image_chunks(s5["messages"]))
        self.assertEqual(len(imgs), s5["meta"]["n_images_in_prompt"])
        self.assertTrue(all(c.get("transform") for c in imgs))     # smart_resize note carried along

    def test_reasoning_options(self):
        for s in self.samples():
            self.assertNotIn("SECRET-QWEN", json.dumps(s["messages"]))
        for s in self.samples(keep_reasoning=True):
            self.assertNotIn("SECRET-QWEN", json.dumps(s["messages"][:-1]))
            tgt = s["messages"][-1]
            self.assertTrue(tgt["reasoning_content"].startswith("SECRET-QWEN-REASONING-"))
            self.assertTrue(tgt["content"][0]["text"].startswith("Action:"))
        for s in self.samples(keep_reasoning=True, reasoning_format="think_tags"):
            tgt = s["messages"][-1]
            self.assertNotIn("reasoning_content", tgt)
            self.assertTrue(tgt["content"][0]["text"].startswith("<think>\nSECRET-QWEN-REASONING-"))
            self.assertIn("\n</think>\n\nAction:", tgt["content"][0]["text"])
        s = self.samples(empty_think_prefix=False)[0]
        self.assertTrue(s["messages"][-1]["content"][0]["text"].startswith("Action:"))

    def test_run_that_kept_reasoning_in_history_is_stripped(self):
        rec = copy.deepcopy(self.by["q-done-0001"])
        for st in rec["steps"]:  # as if history_reasoning=keep had been used
            st["returned_to_agent"] = f"<think>\nLEAK {st['step']}\n</think>\n\n{st['content']}"
        out = self.samples([rec])
        self.assertTrue(out)
        self.assertNotIn("LEAK", json.dumps([m for s in out for m in s["messages"][:-1]]))
        out = self.samples([rec], strip_history_think=False)
        # only step 1 has no history; every later prompt would carry the leak -> refused, not silently trained on
        self.assertEqual([s["meta"]["step"] for s in out], [1])
        self.assertEqual(self.stats["step_dropped_reasoning_in_history"], 4)

    def test_unparseable_step_not_a_target_and_terminal_only(self):
        self.assertEqual(sorted(s["meta"]["step"] for s in self.samples([self.by["q-bad-0002"]])), [2, 3])
        self.assertEqual(self.stats["step_dropped_no_tool_call"], 1)
        self.assertEqual([s["meta"]["step"] for s in self.samples([self.by["q-done-0001"]], terminal_only=True)], [5])

    def test_other_agent_skipped(self):
        rec = copy.deepcopy(self.by["q-done-0001"])
        rec["agent"] = "holo"
        self.assertEqual(self.samples([rec]), [])

    def test_cli_and_materialize(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("PIL not available")
        env = dict(os.environ, PYTHONPATH=ORCH)
        out = os.path.join(self.tmp, "q.jsonl")
        img = os.path.join(self.tmp, "img")
        r = subprocess.run([sys.executable, "-m", "cua22_traj", "sft-qwen35", "--store", self.sd, "--out", out,
                            "--no-filter", "--materialize-images", img, "--image-format", "image"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        stats = json.loads(r.stderr.split("sft: ")[1].splitlines()[0])
        self.assertEqual(stats.get("materialized_sha_differs", 0), 0)  # byte-identical to the images the model saw
        self.assertGreater(stats["materialized_sha_ok"], 0)
        rows = read_jsonl(out)
        for row in rows:
            for c in iter_image_chunks(row["messages"]):
                self.assertTrue(c["image"].startswith(img))
                self.assertTrue(os.path.isfile(c["image"]))
                self.assertNotIn("transform", c)


class TestSmartResize(unittest.TestCase):
    def test_matches_osworld_numbers(self):
        self.assertEqual(Q.smart_resize(1080, 1920), (1088, 1920))
        self.assertEqual(Q.smart_resize(1200, 1920), (1216, 1920))
        h, w = Q.smart_resize(4000, 6000)
        self.assertEqual((h % 32, w % 32), (0, 0))
        self.assertLessEqual(h * w, 16 * 16 * 4 * 12800)
        with self.assertRaises(ValueError):
            Q.smart_resize(1, 100)
