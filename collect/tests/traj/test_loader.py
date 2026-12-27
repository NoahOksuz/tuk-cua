"""load_task_dir / reward_from_task_dir / rebuild-vs-logged verification."""
import copy
import glob
import json
import os
import shutil
import unittest

from tests.traj.common import (HOLO_RUN, QWEN_RUN, TmpCase, build_synth_holo_dir, holo_task, qwen_task,
                               read_jsonl, write_jsonl)

import cua22_traj as T
from cua22_traj import holo as H
from cua22_traj import qwen35 as Q
from cua22_traj.util import jsonable, strip_paths


def put(path, text):
    with open(path, "w") as f:
        f.write(text)


def all_fixture_dirs():
    out = []
    for run in (HOLO_RUN, QWEN_RUN):
        for p in glob.glob(os.path.join(run, "results", "**", "agent_steps.jsonl"), recursive=True):
            out.append(os.path.dirname(p))
    return sorted(out)


class TestReward(TmpCase):
    def test_statuses(self):
        d = os.path.join(self.tmp, "t")
        os.makedirs(d)
        self.assertEqual(T.reward_from_task_dir(d), (None, "incomplete"))
        put(os.path.join(d, "result.txt"), "")
        self.assertEqual(T.reward_from_task_dir(d), (None, "incomplete"))  # being written
        put(os.path.join(d, "result.txt"), "0.5\n")
        self.assertEqual(T.reward_from_task_dir(d), (0.5, "ok"))
        put(os.path.join(d, "result.txt"), "garbage")
        self.assertEqual(T.reward_from_task_dir(d), (0.0, "bad_result"))
        self.assertEqual(T.reward_from_task_dir(os.path.join(self.tmp, "nope")), (None, "incomplete"))

    def test_fixtures(self):
        self.assertEqual(T.reward_from_task_dir(holo_task("os", "t-done-0001")), (1.0, "ok"))
        self.assertEqual(T.reward_from_task_dir(holo_task("libreoffice_calc", "t-failed-0010")), (0.0, "ok"))
        self.assertEqual(T.reward_from_task_dir(holo_task("libreoffice_calc", "t-inflight-0011")), (None, "incomplete"))


class TestVerifyAllFixtures(unittest.TestCase):
    """The core promise: rebuilding each request from the compact turn data equals the logged request."""

    def test_every_fixture_step_rebuilds_exactly(self):
        dirs = all_fixture_dirs()
        self.assertGreaterEqual(len(dirs), 15)
        n_steps = 0
        for d in dirs:
            with self.subTest(d=os.path.basename(d)):
                rec = T.load_task_dir(d)
                self.assertTrue(rec["format_verified"], rec["format_detail"])
                self.assertEqual(rec["format_mismatch_steps"], [])
                raw = read_jsonl(os.path.join(d, "agent_steps.jsonl"))
                static = rec["static"]
                rebuild = (H.rebuild_holo_requests if rec["agent"] == "holo" else Q.rebuild_qwen_requests)
                for st, req, r in zip(rec["steps"], rebuild(static, rec["instruction"], rec["steps"]), raw):
                    self.assertEqual(jsonable(req), r["attempts"][-1]["request_messages"], f"step {st['step']}")
                    n_steps += 1
        self.assertGreater(n_steps, 50)

    def test_with_paths_only_adds_path_key(self):
        rec = T.load_task_dir(holo_task("chrome", "t-zoom-0003"))
        a = list(H.rebuild_holo_requests(rec["static"], rec["instruction"], rec["steps"], with_paths=True))
        b = list(H.rebuild_holo_requests(rec["static"], rec["instruction"], rec["steps"], with_paths=False))
        for x, y in zip(a, b):
            self.assertEqual(strip_paths(x), y)
        paths = [c["path"] for m in a[-1] for c in (m["content"] if isinstance(m["content"], list) else [])
                 if c.get("type") == "image_ref"]
        self.assertTrue(paths and all(os.path.isfile(p) for p in paths))

    def test_tampered_log_is_detected(self):
        src = holo_task("os", "t-done-0001")
        for what in ("tool_text", "evicted", "system"):
            with self.subTest(what=what):
                dst = os.path.join(self._tmp(), "t")
                shutil.copytree(src, dst)
                rows = read_jsonl(os.path.join(dst, "agent_steps.jsonl"))
                at = 3 if what == "evicted" else 2   # eviction first shows in step 4's request
                req = rows[at]["attempts"][-1]["request_messages"]
                if what == "tool_text":
                    next(m for m in req if m["role"] == "tool")["content"] = "TAMPERED"
                elif what == "evicted":
                    for m in req:
                        if isinstance(m["content"], list):
                            for c in m["content"]:
                                if c.get("text") == "[screenshot evicted]":
                                    c["text"] = "[evicted]"
                else:
                    req[0]["content"] += " x"
                write_jsonl(os.path.join(dst, "agent_steps.jsonl"), rows)
                rec = T.load_task_dir(dst)
                self.assertFalse(rec["format_verified"])
                self.assertIn(at + 1, rec["format_mismatch_steps"])
                self.assertIn(f"step {at + 1}", rec["format_detail"])

    def _tmp(self):
        import tempfile
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        return d


class TestHoloFixtureContents(unittest.TestCase):
    def rec(self, domain, tid, sample=None):
        return T.load_task_dir(holo_task(domain, tid, sample))

    def test_success_done(self):
        r = self.rec("os", "t-done-0001")
        o = r["outcome"]
        self.assertEqual((r["agent"], r["teacher_model"], r["domain"], r["task_id"]), ("holo", "holo4-27b", "os", "t-done-0001"))
        self.assertEqual((o["success"], o["result"], o["terminal"], o["n_steps"], o["max_steps"]), (True, 1.0, "DONE", 4, 50))
        self.assertTrue(r["complete"])
        self.assertEqual(r["instruction"], "Save the report as report.txt.")
        self.assertEqual(r["tokens"]["model_calls"], 4)
        self.assertEqual(r["steps"][0]["tool_calls"][0]["function"]["name"], "update_plan")
        self.assertEqual(r["steps"][-1]["terminal"], "DONE")
        self.assertIsNone(r["steps"][-1]["content"])  # answer-only step: content None, kept as logged
        self.assertTrue(r["static_id"] and r["static"]["tools"])
        self.assertNotIn("base_url", r["static"])

    def test_infeasible(self):
        r = self.rec("os", "t-infeasible-0002")
        self.assertTrue(r["outcome"]["infeasible_task"])
        self.assertEqual((r["outcome"]["terminal"], r["outcome"]["success"]), ("FAIL", True))

    def test_zoom_tool_result_has_image_and_window_counts_it(self):
        r = self.rec("chrome", "t-zoom-0003")
        tr = r["steps"][0]["calls"][0]["tool_result"]
        self.assertEqual([c["type"] for c in tr], ["text", "image_ref"])
        self.assertTrue(os.path.isfile(tr[1]["path"]))
        reqs = list(H.rebuild_holo_requests(r["static"], r["instruction"], r["steps"]))
        # step 4: obs1, zoom1, obs2, obs3, obs4 exist -> only the newest 3 images stay
        imgs = [c for m in reqs[3] for c in (m["content"] if isinstance(m["content"], list) else []) if c["type"] == "image_ref"]
        self.assertEqual(len(imgs), 3)
        evicted = [c for m in reqs[3] for c in (m["content"] if isinstance(m["content"], list) else [])
                   if c.get("text") == "[screenshot evicted]"]
        self.assertGreaterEqual(len(evicted), 2)  # the first observation and the zoom crop

    def test_tool_errors(self):
        r = self.rec("chrome", "t-toolerr-0004")
        q = r["quality"]
        self.assertEqual((q["n_tool_error_steps"], q["n_invalid_json_steps"]), (3, 1))
        st = r["steps"]
        self.assertEqual([c["status"] for c in st[1]["calls"]], ["error", "skipped"])
        self.assertTrue(r["format_verified"])

    def test_no_tool_call_and_length(self):
        r = self.rec("gimp", "t-notool-0005")
        self.assertEqual((r["quality"]["n_no_tool_call_steps"], r["quality"]["n_length_steps"]), (2, 1))
        self.assertEqual(r["steps"][0]["tool_calls"], [])
        self.assertEqual(r["steps"][1]["content"], "I think I should click the button now.")
        reqs = list(H.rebuild_holo_requests(r["static"], r["instruction"], r["steps"]))
        # no-tool-call assistant turn: content only, no `tool_calls` key; length cut with None content -> ""
        asst = [m for m in reqs[3] if m["role"] == "assistant"]
        self.assertEqual(asst[0], {"role": "assistant", "content": ""})
        self.assertEqual(asst[1], {"role": "assistant", "content": "I think I should click the button now."})

    def test_malformed_retries(self):
        r = self.rec("gimp", "t-retry-0006")
        self.assertEqual([s["n_attempts"] for s in r["steps"]], [2, 1])
        self.assertEqual(r["quality"]["n_retry_steps"], 1)
        self.assertEqual(r["steps"][0]["tool_calls"][0]["function"]["name"], "click_desktop")  # last attempt wins
        self.assertEqual(r["tokens"]["model_calls"], 3)

    def test_step_limit_override_evocua_policy(self):
        r = self.rec("vlc", "t-limit-evocua-0007")
        o = r["outcome"]
        self.assertTrue(o["final_step_override"] and o["hit_step_limit"])
        self.assertEqual((o["terminal"], o["terminal_by_model"], o["success"]), ("FAIL", None, False))
        self.assertEqual(r["steps"][-1]["final_step_override"]["policy"], "evocua_fail")

    def test_budget_alert_policy(self):
        r = self.rec("vlc", "t-limit-alert-0008")
        self.assertEqual([s["budget_alert"] for s in r["steps"]], [False, False, True])
        last = list(H.rebuild_holo_requests(r["static"], r["instruction"], r["steps"]))[-1][-1]
        self.assertEqual(last, {"role": "user", "content": H.ALERT_TEXT})
        r2 = self.rec("vlc", "t-alert-answer-0009")
        self.assertTrue(r2["outcome"]["success"] and not r2["outcome"]["final_step_override"])
        self.assertEqual(r2["outcome"]["terminal_by_model"], "DONE")

    def test_failed_and_inflight(self):
        f = self.rec("libreoffice_calc", "t-failed-0010")
        self.assertEqual((f["complete"], f["outcome"]["success"], f["outcome"]["result"]), (True, False, 0.0))
        i = self.rec("libreoffice_calc", "t-inflight-0011")
        self.assertEqual((i["complete"], i["outcome"]["result"], i["outcome"]["success"], i["outcome"]["result_status"]),
                         (False, None, False, "incomplete"))
        self.assertTrue(i["format_verified"])  # the steps that were logged still verify

    def test_loop_stats(self):
        r = self.rec("os", "t-loop-0012")
        q = r["quality"]
        self.assertEqual((q["max_repeat_run"], q["max_same_obs_action_run"], q["loop_detected"]), (5, 5, True))
        ok = self.rec("os", "t-done-0001")["quality"]
        self.assertFalse(ok["loop_detected"])

    def test_sample_dir_and_meta(self):
        r = T.load_task_dir(holo_task("os", "t-done-0001", "s1"),
                            meta={"source": "x", "split": "train", "run": "r", "sample_idx": 1, "machine": "laptop"})
        self.assertEqual((r["traj_id"], r["source"], r["split"], r["machine"]), ("r/holo4-27b/os/t-done-0001/s1", "x", "train", "laptop"))
        self.assertFalse(r["outcome"]["success"])
        self.assertEqual(T.load_task_dir(holo_task("os", "t-done-0001"), meta={"run": "r"})["traj_id"], "r/holo4-27b/os/t-done-0001")

    def test_threshold_and_no_reasoning(self):
        r = T.load_task_dir(holo_task("os", "t-done-0001"), success_threshold=2.0, keep_reasoning=False)
        self.assertFalse(r["outcome"]["success"])
        self.assertTrue(all(s["reasoning"] is None for s in r["steps"]))


class TestQwenFixtureContents(unittest.TestCase):
    def test_qwen_record(self):
        r = T.load_task_dir(qwen_task("chrome", "q-done-0001"))
        self.assertEqual((r["agent"], r["format_verified"], r["outcome"]["terminal"], r["outcome"]["success"]),
                         ("qwen35", True, "DONE", True))
        self.assertEqual(r["static"]["config"]["image_max"], 2)
        self.assertTrue(r["steps"][0]["returned_to_agent"].startswith("Action:"))
        self.assertIn("transform", r["steps"][2]["obs"])  # derived (smart_resize) image
        reqs = list(Q.rebuild_qwen_requests(r["static"], r["instruction"], r["steps"]))
        # folded first screenshot became the collapsed text, assistant turns carry the empty think prefix
        txt = json.dumps(reqs[3])
        self.assertIn("This screenshot has been collapsed.", json.dumps(reqs[3]) + json.dumps(reqs[4]))
        self.assertIn("<think>\\n\\n</think>\\n\\nAction: click the menu", txt)

    def test_qwen_unparseable_step(self):
        r = T.load_task_dir(qwen_task("os", "q-bad-0002"))
        self.assertEqual(r["quality"]["n_no_tool_call_steps"], 1)
        self.assertFalse(r["outcome"]["success"])


class TestSyntheticDir(TmpCase):
    """A hand-written result dir (not produced by the agent code) rebuilds exactly."""

    def test_synthetic_verifies_and_evicts(self):
        d = build_synth_holo_dir(self.tmp, n_steps=6)
        r = T.load_task_dir(d)
        self.assertTrue(r["format_verified"], r["format_detail"])
        self.assertEqual(r["outcome"]["n_steps"], 6)
        reqs = list(H.rebuild_holo_requests(r["static"], r["instruction"], r["steps"]))
        n_img = [sum(1 for m in q if isinstance(m["content"], list) for c in m["content"] if c["type"] == "image_ref") for q in reqs]
        self.assertEqual(n_img, [1, 2, 3, 3, 3, 3])

    def test_truncated_tail_line_is_tolerated(self):
        d = build_synth_holo_dir(self.tmp, n_steps=3, result=None)
        with open(os.path.join(d, "agent_steps.jsonl"), "a") as f:
            f.write('{"step": 4, "attempts": [{"request_mess')  # killed mid-write
        r = T.load_task_dir(d)
        self.assertFalse(r["complete"])
        self.assertTrue(r["log"]["truncated_tail"])
        self.assertEqual(len(r["steps"]), 3)
        self.assertTrue(r["format_verified"])

    def test_no_log_returns_none(self):
        d = os.path.join(self.tmp, "empty")
        os.makedirs(d)
        put(os.path.join(d, "result.txt"), "1.0")
        self.assertIsNone(T.load_task_dir(d))

    def test_missing_static_is_unverified_not_a_crash(self):
        d = build_synth_holo_dir(self.tmp, n_steps=2)
        os.remove(os.path.join(d, "agent_request_static.json"))
        r = T.load_task_dir(d)
        self.assertFalse(r["format_verified"])


if __name__ == "__main__":
    unittest.main()
