"""ingest: discovery, run metadata, idempotence/incremental, split map, image copying, legacy dirs."""
import json
import os
import shutil
import subprocess
import sys

from tests.traj.common import (HOLO_RUN, LEGACY_RUN, ORCH, QWEN_RUN, TmpCase, build_synth_holo_dir, holo_task,
                               read_jsonl)

import cua22_traj as T
from cua22_traj.store import Store, discover_task_dirs, find_run_dir, sample_idx_of


class TestDiscovery(TmpCase):
    def test_discover_run_results_and_task_dir(self):
        runs = discover_task_dirs(HOLO_RUN)
        self.assertEqual(len(runs), 13)  # 12 + the s1 sample of t-done
        self.assertEqual(discover_task_dirs(os.path.join(HOLO_RUN, "results")), runs)
        one = holo_task("os", "t-done-0001")
        self.assertEqual(discover_task_dirs(one), [one])
        self.assertEqual(find_run_dir(one), HOLO_RUN)
        self.assertEqual(sample_idx_of(holo_task("os", "t-done-0001", "s1")), 1)
        self.assertEqual(sample_idx_of(one), 0)


class TestIngest(TmpCase):
    def ingest(self, path=HOLO_RUN, **kw):
        kw.setdefault("source", "osworld-test")
        kw.setdefault("split", "test")
        return T.ingest(path, os.path.join(self.tmp, "store"), **kw)

    def recs(self):
        return list(Store(os.path.join(self.tmp, "store")).iter_records())

    def test_run_dir_counts_and_run_metadata(self):
        st = self.ingest()
        self.assertEqual((st["scanned"], st["ingested"], st["skipped_incomplete"], st["verified_ok"], st["verified_bad"]),
                         (13, 12, 1, 12, 0))
        self.assertEqual(st["errors"], [])
        by = {r["traj_id"]: r for r in self.recs()}
        r = by["traj_run_holo/holo4-27b/os/t-done-0001"]
        self.assertEqual((r["machine"], r["batch"], r["batch_vms"], r["sample_idx"], r["run"]), ("server", "b00", 4, 0, "traj_run_holo"))
        self.assertEqual((r["source"], r["split"], r["teacher_model"]), ("osworld-test", "test", "holo4-27b"))
        r2 = by["traj_run_holo/holo4-27b/vlc/t-limit-evocua-0007"]
        self.assertEqual((r2["machine"], r2["batch"], r2["batch_vms"]), ("laptop", "b01", 5))
        s1 = by["traj_run_holo/holo4-27b/os/t-done-0001/s1"]
        self.assertEqual((s1["sample_idx"], s1["outcome"]["success"]), (1, False))
        self.assertTrue(all("static" not in x or x["static"] for x in self.recs()))

    def test_store_files_and_static_dedup(self):
        self.ingest()
        sd = os.path.join(self.tmp, "store")
        self.assertTrue(all(os.path.exists(os.path.join(sd, f)) for f in ("manifest.json", "index.json", "trajectories.jsonl")))
        with open(os.path.join(sd, "trajectories.jsonl")) as f:
            lines = [json.loads(l) for l in f]
        self.assertEqual(len(lines), 12)
        self.assertTrue(all("static" not in l and l["static_id"] for l in lines))
        statics = os.listdir(os.path.join(sd, "statics"))
        self.assertLessEqual(len(statics), 4)  # system prompts differ only by max_steps / alert variant
        self.assertLess(len(statics), len(lines))
        st = Store(sd)
        r = next(st.iter_records())
        self.assertEqual(r["static"]["agent"], "holo")

    def test_idempotent_and_incremental(self):
        self.ingest()
        again = self.ingest()
        self.assertEqual((again["ingested"], again["updated"], again["unchanged"]), (0, 0, 12))
        # a new task dir appears later (new run copy) -> only it is added
        run = self.copy_fixture(HOLO_RUN, "run_copy")
        first = self.ingest(run)
        self.assertEqual(first["ingested"], 12)
        extra = build_synth_holo_dir(os.path.join(run, "results"), task_id="late-1", domain="os")
        inc = self.ingest(run)
        self.assertEqual((inc["ingested"], inc["unchanged"]), (1, 12))
        self.assertEqual(len(self.recs()), 12 + 12 + 1)

    def test_changed_dir_replaces_not_duplicates(self):
        run = self.copy_fixture(HOLO_RUN, "run_copy")
        self.ingest(run)
        td = holo_task("os", "t-done-0001").replace(HOLO_RUN, run)
        with open(os.path.join(td, "result.txt"), "w") as f:
            f.write("0.0\n")
        st = self.ingest(run)
        self.assertEqual((st["ingested"], st["updated"], st["unchanged"]), (0, 1, 11))
        recs = [r for r in self.recs() if r["task_id"] == "t-done-0001" and r["sample_idx"] == 0]
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["outcome"]["result"], 0.0)
        self.assertEqual(len(self.recs()), 12)

    def test_inflight_later_completes(self):
        run = self.copy_fixture(HOLO_RUN, "run_copy")
        st = self.ingest(run)
        self.assertEqual(st["skipped_incomplete"], 1)
        inc = self.ingest(run, include_incomplete=True)
        self.assertEqual(inc["ingested"], 1)
        r = next(r for r in self.recs() if r["task_id"] == "t-inflight-0011")
        self.assertFalse(r["complete"])

    def test_split_map_and_overrides(self):
        sm = {"t-done-0001": "train", "chrome/t-zoom-0003": "dev"}
        self.ingest(split="test", split_map=sm, teacher_model="teacher-x", run_name="myrun")
        by = {r["task_id"] + str(r["sample_idx"]): r for r in self.recs()}
        self.assertEqual(by["t-done-00010"]["split"], "train")
        self.assertEqual(by["t-zoom-00030"]["split"], "dev")
        self.assertEqual(by["t-infeasible-00020"]["split"], "test")
        self.assertEqual(by["t-done-00010"]["teacher_model"], "teacher-x")
        self.assertTrue(by["t-done-00010"]["traj_id"].startswith("myrun/"))

    def test_resplit_updates_records(self):
        self.ingest(split="a")
        st = self.ingest(split="b")
        self.assertEqual(st["updated"], 12)
        self.assertEqual({r["split"] for r in self.recs()}, {"b"})

    def test_single_task_dir_and_results_root(self):
        st = self.ingest(holo_task("os", "t-done-0001"))
        self.assertEqual(st["ingested"], 1)
        r = self.recs()[0]
        self.assertEqual((r["run"], r["machine"]), ("traj_run_holo", "server"))  # run found by walking up
        st = self.ingest(os.path.join(QWEN_RUN, "results"))
        self.assertEqual(st["ingested"], 2)

    def test_copy_images_content_addressed(self):
        self.ingest(copy_images=True)
        sd = os.path.join(self.tmp, "store")
        pngs = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(sd, "images")) for f in fs]
        raw = read_jsonl(os.path.join(sd, "trajectories.jsonl"))
        shas = {ref["store_sha256"] for rec in raw for st in rec["steps"] for ref in
                ([st["obs"]] if st["obs"] else []) + [x for c in st["calls"] if isinstance(c.get("tool_result"), list)
                                                      for x in c["tool_result"] if x.get("type") == "image_ref"]}
        self.assertEqual(len(pngs), len(shas))  # one file per distinct content (the fake screens repeat across tasks)
        self.assertGreaterEqual(len(pngs), 3)
        ref = raw[0]["steps"][0]["obs"]
        self.assertFalse(os.path.isabs(ref["path"]))  # stored relative to the store ...
        r = next(Store(sd).iter_records())
        self.assertTrue(os.path.isabs(r["steps"][0]["obs"]["path"]))  # ... resolved on read
        self.assertTrue(os.path.isfile(r["steps"][0]["obs"]["path"]))
        self.assertTrue(r["steps"][0]["obs"]["path"].startswith(sd))

    def test_copy_images_hardlink_and_symlink(self):
        for mode in ("hardlink", "symlink"):
            d = os.path.join(self.tmp, f"s_{mode}")
            T.ingest(holo_task("os", "t-done-0001"), d, copy_images=mode)
            r = next(Store(d).iter_records())
            self.assertTrue(os.path.isfile(r["steps"][0]["obs"]["path"]))
            if mode == "symlink":
                self.assertTrue(os.path.islink(r["steps"][0]["obs"]["path"]))

    def test_qwen_images_copied_by_raw_sha(self):
        d = os.path.join(self.tmp, "sq")
        T.ingest(QWEN_RUN, d, copy_images=True)
        for r in Store(d).iter_records():
            for s in r["steps"]:
                if s["obs"]:
                    self.assertTrue(os.path.isfile(s["obs"]["path"]))

    def test_legacy_dirs(self):
        st = self.ingest(LEGACY_RUN)
        self.assertEqual((st["ingested"], st["skipped_legacy"]), (0, 1))
        st = self.ingest(LEGACY_RUN, include_legacy=True)
        self.assertEqual(st["ingested"], 1)
        r = self.recs()[0]
        self.assertEqual((r["agent"], r["steps"], r["format_verified"], r["outcome"]["success"], r["outcome"]["n_steps"]),
                         ("legacy", [], False, True, 2))

    def test_broken_dir_does_not_stop_ingest(self):
        run = self.copy_fixture(HOLO_RUN, "run_copy")
        bad = holo_task("os", "t-done-0001").replace(HOLO_RUN, run)
        with open(os.path.join(bad, "agent_steps.jsonl"), "w") as f:
            f.write("not json at all\n{\n")
        st = self.ingest(run)
        self.assertEqual(st["errors"], [])  # tolerated as a corrupt log, record flagged
        r = next(r for r in self.recs() if r["task_id"] == "t-done-0001" and r["sample_idx"] == 0)
        self.assertEqual(r["steps"], [])
        self.assertFalse(r["format_verified"] and r["steps"])

    def test_cli_ingest_stats_roundtrip(self):
        sd = os.path.join(self.tmp, "cli_store")
        env = dict(os.environ, PYTHONPATH=ORCH)
        out = subprocess.run([sys.executable, "-m", "cua22_traj", "ingest", HOLO_RUN, "--store", sd, "--source", "s",
                              "--split", "train"], capture_output=True, text=True, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout)["ingested"], 12)
        out = subprocess.run([sys.executable, "-m", "cua22_traj", "stats", "--store", sd, "--json"],
                             capture_output=True, text=True, env=env)
        st = json.loads(out.stdout)
        self.assertEqual((st["n_records"], st["n_format_verified"], st["by_split"]), (12, 12, {"train": 12}))
