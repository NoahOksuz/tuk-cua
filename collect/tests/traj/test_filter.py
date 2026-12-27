"""Rejection-sampling filter."""
import json
import os
import subprocess
import sys

from tests.traj.common import HOLO_RUN, ORCH, QWEN_RUN, TmpCase

import cua22_traj as T
from cua22_traj import FilterOptions, filter_store, select_records
from cua22_traj.filt import header
from cua22_traj.store import Store


def slurp(path):
    with open(path) as f:
        return f.read()


class FilterBase(TmpCase):
    def setUp(self):
        super().setUp()
        self.sd = os.path.join(self.tmp, "store")
        T.ingest(HOLO_RUN, self.sd, source="osworld-test", split="test", include_incomplete=True)
        T.ingest(QWEN_RUN, self.sd, source="osworld-test", split="test")
        self.heads = [header(r) for r in Store(self.sd).iter_records(resolve_static=False)]

    def sel(self, **kw):
        kept, reasons = select_records(self.heads, **kw)
        return {r["task_id"] + (f"/s{r['sample_idx']}" if r["sample_idx"] else "") for r in kept}, dict(reasons)


class TestSelect(FilterBase):
    def test_default_keeps_clean_successes(self):
        kept, why = self.sel()
        self.assertEqual(kept, {"t-done-0001", "t-infeasible-0002", "t-zoom-0003", "t-retry-0006",
                                "t-alert-answer-0009", "q-done-0001"})
        # t-toolerr is a success with parse (invalid JSON) errors; t-notool has no-tool-call steps; t-loop loops
        self.assertEqual(why["parse_errors"], 2)
        self.assertEqual(why["loop"], 1)
        self.assertEqual(why["incomplete"], 1)
        self.assertGreaterEqual(why["not_success"], 5)

    def test_success_only_off_and_threshold(self):
        kept, _ = self.sel(success_only=False, max_parse_errors=None, drop_loops=False, drop_final_override=False)
        self.assertEqual(len(kept), 14)  # all but the in-flight dir
        kept, _ = self.sel(success_threshold=1.5)
        self.assertEqual(kept, set())

    def test_parse_and_tool_error_options(self):
        kept, _ = self.sel(max_parse_errors=None)
        self.assertIn("t-toolerr-0004", kept) and self.assertIn("t-notool-0005", kept)
        kept, _ = self.sel(max_parse_errors=1)
        self.assertIn("t-toolerr-0004", kept)           # 1 invalid-JSON step
        self.assertNotIn("t-notool-0005", kept)         # 2 bad steps
        kept, why = self.sel(max_parse_errors=None, max_tool_errors=0)
        self.assertNotIn("t-toolerr-0004", kept)
        self.assertEqual(why["tool_errors"], 1)

    def test_step_caps(self):
        kept, why = self.sel(max_steps=2)
        self.assertEqual(kept, {"t-infeasible-0002", "t-retry-0006"})
        self.assertGreater(why["too_long"], 0)
        kept, why = self.sel(min_steps=4)
        self.assertEqual(kept, {"t-zoom-0003", "t-done-0001", "q-done-0001"})
        self.assertIn("too_short", why)

    def test_loops_and_thresholds(self):
        kept, _ = self.sel(drop_loops=False, max_parse_errors=None)
        self.assertIn("t-loop-0012", kept)
        kept, _ = self.sel(loop_repeat=6, loop_cycle=99, loop_stuck=6)  # loop has run length 5
        self.assertIn("t-loop-0012", kept)

    def test_final_override_and_alert(self):
        kept, _ = self.sel(success_only=False, drop_final_override=True, max_parse_errors=None, drop_loops=False)
        self.assertNotIn("t-limit-evocua-0007", kept)
        self.assertNotIn("t-limit-alert-0008", kept)
        self.assertIn("t-alert-answer-0009", kept)
        kept, _ = self.sel(success_only=False, drop_final_override=False, max_parse_errors=None, drop_loops=False)
        self.assertIn("t-limit-evocua-0007", kept)

    def test_infeasible_modes(self):
        self.assertNotIn("t-infeasible-0002", self.sel(infeasible="drop")[0])
        self.assertEqual({t for t in self.sel(infeasible="only")[0]}, {"t-infeasible-0002"})
        self.assertIn("t-infeasible-0002", self.sel(infeasible="keep")[0])

    def test_unverified_dropped(self):
        heads = [dict(h) for h in self.heads]
        for h in heads:
            if h["task_id"] == "t-done-0001":
                h["format_verified"] = False
        kept, reasons = select_records(heads)
        self.assertNotIn("t-done-0001", {r["task_id"] for r in kept})
        self.assertGreaterEqual(reasons["unverified"], 1)
        kept, _ = select_records(heads, require_verified=False)
        self.assertIn("t-done-0001", {r["task_id"] for r in kept})

    def test_dedupe_per_task_keeps_best(self):
        heads = [dict(h) for h in self.heads]
        base = next(h for h in heads if h["task_id"] == "t-done-0001" and h["sample_idx"] == 0)
        ok2 = json.loads(json.dumps(base))
        ok2.update(traj_id=base["traj_id"] + "/s9", sample_idx=9)
        ok2["outcome"]["n_steps"] = 2  # shorter success of the same task
        heads.append(ok2)
        kept, reasons = select_records(heads, dedupe_per_task=1)
        got = [r for r in kept if r["task_id"] == "t-done-0001"]
        self.assertEqual([r["sample_idx"] for r in got], [9])
        self.assertEqual(reasons["dedupe"], 1)
        kept, _ = select_records(heads, dedupe_per_task=2)
        self.assertEqual(len([r for r in kept if r["task_id"] == "t-done-0001"]), 2)

    def test_failed_sample_of_same_task_is_dropped_by_success_only(self):
        kept, why = self.sel()
        self.assertNotIn("t-done-0001/s1", kept)
        kept2, _ = self.sel(success_only=False)
        self.assertIn("t-done-0001/s1", kept2)

    def test_domain_cap_round_robin_and_deterministic(self):
        a, _ = self.sel(success_only=False, max_parse_errors=None, drop_loops=False, drop_final_override=False,
                        max_per_domain=1, seed=3)
        b, _ = self.sel(success_only=False, max_parse_errors=None, drop_loops=False, drop_final_override=False,
                        max_per_domain=1, seed=3)
        self.assertEqual(a, b)
        doms = {}
        for r in select_records(self.heads, success_only=False, max_parse_errors=None, drop_loops=False,
                                drop_final_override=False, max_per_domain=1)[0]:
            doms[r["domain"]] = doms.get(r["domain"], 0) + 1
        self.assertTrue(all(v == 1 for v in doms.values()))

    def test_domain_agent_source_filters(self):
        kept, _ = self.sel(domains=["os"], agents=["holo"])
        self.assertEqual(kept, {"t-done-0001", "t-infeasible-0002"})
        self.assertEqual(self.sel(exclude_domains=["os", "chrome", "vlc", "gimp"])[0], set())
        self.assertEqual(self.sel(sources=["other"])[0], set())
        self.assertEqual(self.sel(splits=["test"], agents=["qwen35"])[0], {"q-done-0001"})

    def test_unknown_option_rejected(self):
        with self.assertRaises(TypeError):
            select_records(self.heads, bogus=1)

    def test_require_answer(self):
        kept, why = self.sel(require_answer=True, success_only=False, max_parse_errors=None, drop_loops=False,
                             drop_final_override=False)
        self.assertNotIn("t-limit-evocua-0007", kept)


class TestFilterStore(FilterBase):
    def test_ids_txt_and_json(self):
        p = os.path.join(self.tmp, "ids.txt")
        st = filter_store(self.sd, p)
        ids = slurp(p).split()
        self.assertEqual((st["n_kept"], len(ids), st["n_in"]), (6, 6, 15))
        pj = os.path.join(self.tmp, "ids.json")
        filter_store(self.sd, pj, max_steps=2)
        d = json.loads(slurp(pj))
        self.assertEqual(len(d["ids"]), 2)
        self.assertEqual(d["options"]["max_steps"], 2)

    def test_filtered_store(self):
        out = os.path.join(self.tmp, "kept_store")
        st = filter_store(self.sd, out)
        s2 = Store(out)
        recs = list(s2.iter_records())
        self.assertEqual(len(recs), st["n_kept"])
        self.assertTrue(all(r["outcome"]["success"] for r in recs))
        self.assertTrue(all(r["static"] for r in recs))
        for r in recs:  # image paths still resolve (they point into the source store / result dirs)
            for s in r["steps"]:
                if s["obs"]:
                    self.assertTrue(os.path.isfile(s["obs"]["path"]))

    def test_cli_filter(self):
        env = dict(os.environ, PYTHONPATH=ORCH)
        p = os.path.join(self.tmp, "cli_ids.txt")
        out = subprocess.run([sys.executable, "-m", "cua22_traj", "filter", "--store", self.sd, "--out", p,
                              "--strict", "--max-steps", "3", "--infeasible", "drop"], capture_output=True, text=True, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)
        ids = slurp(p).split()
        self.assertTrue(all("infeasible" not in i for i in ids))
        self.assertTrue(ids)
        self.assertEqual(json.loads(out.stdout)["n_kept"], len(ids))
