"""Offline tests for run_multienv_holo.py: argument wiring, agent construction and resume."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import fixtures  # noqa: E402,F401  (puts the OSWorld root on sys.path)

sys.path.insert(0, os.path.join(fixtures.ROOT, "scripts", "python"))
import run_multienv_holo as R  # noqa: E402
import lib_run_single_cua22 as lrs  # noqa: E402

META = {"chrome": ["c1", "c2", "c3"], "gimp": ["g1", "g2"], "os": ["o1"]}


def touch(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


class TestResume(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.base = os.path.join(self.tmp, "pyautogui", "screenshot", "holo4-27b")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_fresh_dir(self):
        self.assertEqual(lrs.get_unfinished("pyautogui", "holo4-27b", "screenshot", self.tmp, META), META)
        self.assertIsNone(lrs.get_result("pyautogui", "holo4-27b", "screenshot", self.tmp))

    def test_partial_results_are_cleaned_and_rerun(self):
        touch(os.path.join(self.base, "chrome", "c1", "result.txt"), "1.0\n")
        touch(os.path.join(self.base, "chrome", "c1", "traj.jsonl"))
        touch(os.path.join(self.base, "gimp", "g2", "result.txt"), "0.0\n")
        # interrupted task: files and a subdirectory, no result.txt
        touch(os.path.join(self.base, "chrome", "c2", "traj.jsonl"), "{}\n")
        touch(os.path.join(self.base, "chrome", "c2", "agent_steps.jsonl"), "{}\n")
        touch(os.path.join(self.base, "chrome", "c2", "sub", "x.png"))
        touch(os.path.join(self.base, "args.json"), "{}")  # stray file at the model level
        left = lrs.get_unfinished("pyautogui", "holo4-27b", "screenshot", self.tmp, META)
        self.assertEqual(left, {"chrome": ["c2", "c3"], "gimp": ["g1"], "os": ["o1"]})
        self.assertEqual(META["chrome"], ["c1", "c2", "c3"])  # input not mutated
        self.assertEqual(os.listdir(os.path.join(self.base, "chrome", "c2")), [])
        self.assertEqual(sorted(os.listdir(os.path.join(self.base, "chrome", "c1"))), ["result.txt", "traj.jsonl"])
        self.assertEqual(sorted(lrs.get_result("pyautogui", "holo4-27b", "screenshot", self.tmp)), [0.0, 1.0])

    def test_main_resumes_only_unfinished(self):
        touch(os.path.join(self.base, "chrome", "c1", "result.txt"), "1\n")
        touch(os.path.join(self.base, "os", "o1", "result.txt"), "0\n")
        meta_path = os.path.join(self.tmp, "meta.json")
        with open(meta_path, "w") as f:
            json.dump(META, f)
        seen = {}
        cwd = os.getcwd()
        os.chdir(self.tmp)  # setup_logging writes ./logs
        try:
            with mock.patch.object(R, "test", side_effect=lambda args, left: seen.update(args=args, left=left)), \
                    mock.patch.object(R.signal, "signal"):
                R.main(["--agent", "holo", "--model", "holo4-27b", "--result_dir", self.tmp,
                        "--test_all_meta_path", meta_path])
        finally:
            os.chdir(cwd)
            import logging
            for h in list(logging.getLogger().handlers):
                if isinstance(h, logging.FileHandler) and self.tmp in getattr(h, "baseFilename", ""):
                    logging.getLogger().removeHandler(h)
                    h.close()
        self.assertEqual(seen["left"], {"chrome": ["c2", "c3"], "gimp": ["g1", "g2"], "os": []})
        with open(os.path.join(self.base, "args.json")) as f:
            saved = json.load(f)
        self.assertEqual((saved["agent"], saved["max_steps"], saved["sleep_after_execution"]), ("holo", 50, 5.0))


class TestBuildAgent(unittest.TestCase):
    def parse(self, *extra):
        return R.build_parser().parse_args(["--model", "m", *extra])

    def test_holo_defaults(self):
        a = R.build_agent(self.parse("--agent", "holo"))
        self.assertEqual((a.temperature, a.top_p, a.top_k, a.max_tokens), (0.8, 0.95, 20, 8192))
        self.assertEqual((a.max_images, a.max_steps, a.final_step_policy, a.infeasible_rule),
                         (3, 50, "evocua_fail", "h_marker"))
        self.assertTrue(a.enable_thinking)
        self.assertEqual(a.password, "password")

    def test_qwen_defaults(self):
        a = R.build_agent(self.parse("--agent", "qwen35"))
        self.assertEqual((a.temperature, a.top_p, a.top_k, a.max_tokens), (0.6, 0.95, 20, 16384))
        self.assertEqual((a.history_reasoning, a.final_step_policy, a.image_max), ("drop", "evocua_fail", 20))
        self.assertTrue(a.enable_thinking)

    def test_overrides(self):
        a = R.build_agent(self.parse("--agent", "holo", "--temperature", "0", "--top_k", "-1",
                                     "--final_step_policy", "none", "--enable_zoom", "false",
                                     "--enable_thinking", "false", "--max_steps", "15"))
        self.assertEqual((a.temperature, a.top_k, a.final_step_policy, a.enable_zoom, a.enable_thinking, a.max_steps),
                         (0.0, None, "none", False, False, 15))
        self.assertNotIn("zoom_desktop", a.tool_names)
        with self.assertRaises(SystemExit):
            R.build_agent(self.parse("--agent", "qwen35", "--final_step_policy", "alert_only"))


if __name__ == "__main__":
    unittest.main()
