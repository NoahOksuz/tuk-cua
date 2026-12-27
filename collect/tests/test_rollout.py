"""Rollout service on top of the queue, with the FAKE runner / docker / ssh (no VMs, no GPU, no real server).

    python -m unittest tests.test_rollout        (from the orchestrate dir; ~1 minute)

Two daemon workers (a "server" and a "laptop" on the fake ssh) serve one queue run; the fake runner copies a real-shaped
Holo result dir (tests/fixtures/traj_run_holo, produced by the real HoloAgent with a fake client) into every task dir, so
`include="trajectory"` returns genuine cua22.traj/1 records.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ORCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ORCH not in sys.path:
    sys.path.insert(0, ORCH)

from rollout import RolloutService  # noqa: E402
from rollout.client import RolloutClient  # noqa: E402
from rollout.http_api import serve  # noqa: E402

FIXTURE = os.path.join(ORCH, "tests", "fixtures", "traj_run_holo", "results", "pyautogui", "screenshot",
                       "holo4-27b", "os", "t-done-0001")


def wait_until(fn, timeout=60.0, poll=0.3):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(poll)
    return None


class RolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T = tempfile.mkdtemp(prefix="cua22roll.")
        T = cls.T
        cls.runs = os.path.join(T, "runs")
        mark = os.path.join(T, "failmarks")
        os.makedirs(mark)
        memlog = os.path.join(T, "memwatch.log")
        with open(memlog, "w") as f:
            for i in range(20):
                f.write(f"10:00:{i:02d} avail_MB=12000 disk_free_GB=70 si=1 so=0\n")
        env = dict(os.environ)
        env.update(
            CUA22_TEST="1", FAKE_DOCKER_DIR=os.path.join(T, "docker"), DOCKER=os.path.join(ORCH, "tests", "fake_docker.sh"),
            CUA22_RUNS=cls.runs, CUA22_SRV_RUNS=cls.runs, CUA22_LOCAL_RUNS=os.path.join(T, "laptop_runs"),
            CUA22_LOCKDIR=os.path.join(T, "locks"), CUA22_RUNNER=os.path.join(ORCH, "tests", "fake_runner.sh"),
            CUA22_SSH=os.path.join(ORCH, "tests", "fake_ssh.sh"), CUA22_SRV="fake", CUA22_SRV_PREFIX="",
            CUA22_VMHOST=os.path.join(T, "vmhost"), CUA22_ORCH_SRV=ORCH, CUA22_LEGACY_RE="/no/such/legacy/worker$",
            CUA22_TICK="1", CUA22_HEARTBEAT_EVERY="2", CUA22_SYNC_EVERY="2", CUA22_SYNC_MIN_AGE="2",
            CUA22_KILL_GRACE="10", FAKE_TASK_SECS="1", MEMWATCH_LOG=memlog, FAKE_FIXTURE_DIR=FIXTURE,
            FAKE_FAIL_ONCE_IDS="flaky", FAKE_FAIL_MARK_DIR=mark,
            # fake tasks take 1 s: since 0c14d3b a batch that finishes nothing that fast counts as a worker CRASH and is re-claimed
            # by the worker itself, so the service never sees the failure it should retry (test_3 got retries=0)
            CUA22_MIN_CRASH_SECS="0")
        os.makedirs(env["CUA22_LOCKDIR"])
        os.makedirs(os.path.join(T, "docker", "c"))
        cls.env = env
        cls.svc = RolloutService("rollout", runs_dir=cls.runs, preset="fakeP", max_retries=1)
        cls.logs = {}
        cls.workers = []
        for role, script, vms in (("server", "worker_server.sh", "2"), ("laptop", "worker_laptop.sh", "2")):
            e = dict(env, CUA22_ROLE=role)
            log = open(os.path.join(T, f"worker_{role}.log"), "w")
            cls.logs[role] = log
            cls.workers.append(subprocess.Popen(
                ["bash", os.path.join(ORCH, script), "rollout", "fakeP", vms, "--daemon", "--no-vllm-check",
                 "--no-foreign-guard", "--poll", "1"], env=e, stdout=log, stderr=subprocess.STDOUT))
        assert wait_until(lambda: len(cls.svc.pool()["machines"]) == 2, 30), "workers did not register"

    @classmethod
    def tearDownClass(cls):
        for w in cls.workers:
            w.send_signal(signal.SIGTERM)
        for w in cls.workers:
            try:
                w.wait(timeout=60)
            except subprocess.TimeoutExpired:
                w.kill()
        for f in cls.logs.values():
            f.close()
        if not os.environ.get("KEEP"):
            shutil.rmtree(cls.T, ignore_errors=True)

    # ------------------------------------------------------------------------------------------------ tests
    def test_1_job_with_samples_runs_on_both_machines(self):
        tasks = [f"chrome/rt{i:02d}" for i in range(4)]
        job = self.svc.submit(tasks, samples=2, policy={"model": "student-v1", "temperature": 1.0, "max_steps": 12},
                              batch_size=1, tag="t1")
        st = self.svc.wait(job, timeout=90)
        self.assertEqual(st["state"], "done", st)
        self.assertEqual(st["counts"], {"done": 8})
        self.assertEqual(st["total"], 8)
        res = self.svc.results(job, include="reward")
        self.assertEqual(len(res["items"]), 8)
        self.assertTrue(all(it["reward"] == 1.0 and it["success"] for it in res["items"]))
        self.assertEqual({it["sample"] for it in res["items"]}, {0, 1})
        # result dirs: results/<job>/s<k>/pyautogui/screenshot/<model>/<domain>/<task>
        for it in res["items"]:
            self.assertTrue(os.path.isfile(os.path.join(it["task_dir"], "result.txt")), it["task_dir"])
            self.assertIn(f"/{job}/s{it['sample']}/pyautogui/screenshot/student-v1/chrome/", it["task_dir"])
        # both machines took batches, and the policy flags reached the runner via opts.extra_args
        machines = set()
        # a task's result.txt (what wait() sees) lands a moment before the worker writes the batch's done marker
        self.assertTrue(wait_until(lambda: all(self.svc.run.read_done(b) for b in self.svc._spec(job)["batches"]), 30))
        for b in self.svc._spec(job)["batches"]:
            d = self.svc.run.read_done(b)
            machines.add(d["machine"])
            opts = self.svc.run.batch_opts(b)
            self.assertEqual(opts["model"], "student-v1")
            self.assertEqual(opts["extra_args"][:2], ["--model", "student-v1"])
            self.assertIn("--temperature", opts["extra_args"])
        self.assertEqual(machines, {"server", "laptop"}, "both machines should have served this job")
        # cursor semantics
        again = self.svc.results(job, since=res["next"])
        self.assertEqual(again["items"], [])
        part = self.svc.results(job, since=5)
        self.assertEqual(len(part["items"]), 3)

    def test_2_trajectory_records(self):
        job = self.svc.submit(["os/rt-traj"], samples=2, batch_size=1)
        self.svc.wait(job, timeout=60)
        items = list(self.svc.iter_finished(job, include="trajectory", poll=0.5, timeout=60))
        self.assertEqual(len(items), 2)
        for it in items:
            tr = it["trajectory"]
            self.assertEqual(tr["schema"], "cua22.traj/1")
            self.assertTrue(tr["format_verified"], tr.get("format_detail"))
            self.assertIn(tr["sample_idx"], (0, 1))
            self.assertEqual(tr["source"], "rollout")
            self.assertGreater(len(tr["steps"]), 0)

    def test_3_retry_of_a_task_that_failed_once(self):
        job = self.svc.submit(["gimp/flaky", "gimp/solid"], samples=1, batch_size=1)
        st = self.svc.wait(job, timeout=90)
        self.assertEqual(st["state"], "done", st)
        self.assertEqual(st["counts"], {"done": 2})
        self.assertEqual(st["retries"], 1, "the flaky task needed exactly one re-queue")
        self.assertTrue(any(b.split("_")[-1].startswith("r") for b in self.svc._spec(job)["batches"]))

    def test_4_cancel_withdraws_unclaimed_batches(self):
        # more work than the 4 VMs can start at once; slow tasks keep the workers busy
        env_slow = self.svc.submit([f"os/c{i:02d}" for i in range(16)], samples=1, batch_size=1, tag="cancel-me",
                                   extra_args=["--fake-slow"])
        time.sleep(1.0)
        out = self.svc.cancel(env_slow)
        self.assertGreater(out["withdrawn_batches"], 0)
        st = self.svc.wait(env_slow, timeout=60)
        self.assertEqual(st["state"], "cancelled", st)
        self.assertLess(st["counts"].get("done", 0), 16)

    def test_5_pool_scale_and_drain(self):
        p = self.svc.pool()
        self.assertEqual(set(p["machines"]), {"server", "laptop"})
        job = self.svc.submit([f"os/p{i:02d}" for i in range(12)], samples=1, batch_size=2)
        self.assertTrue(wait_until(lambda: self.svc.pool()["running_batches"] >= 1, 30))
        self.svc.scale("laptop", 0, drain=True)
        ok = wait_until(lambda: self.svc.pool()["machines"]["laptop"]["phase"] == "parked", 60)
        self.assertTrue(ok, self.svc.pool())
        self.assertEqual(self.svc.pool()["machines"]["laptop"]["vms"], 0)
        # the server alone finishes the job
        st = self.svc.wait(job, timeout=120)
        self.assertEqual(st["state"], "done", st)
        self.svc.resume({"server": "auto", "laptop": 2})
        self.assertEqual(self.svc.pool()["ctl"]["laptop_vms"], "2")

    def test_6_http_api_and_client(self):
        httpd = serve(self.svc, "127.0.0.1", 0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            c = RolloutClient(f"http://127.0.0.1:{port}")
            self.assertIn("machines", c.pool())
            job = c.submit(["chrome/h1", "chrome/h2"], samples=2, policy={"model": "student-v2"}, batch_size=2)
            st = c.wait(job, timeout=90)
            self.assertEqual(st["state"], "done", st)
            got = list(c.iter_finished(job, poll=1.0))
            self.assertEqual(len(got), 4)
            self.assertEqual({g["sample"] for g in got}, {0, 1})
            with self.assertRaises(RuntimeError):
                c.submit(["chrome/h3"], policy={"bogus": 1})
            with self.assertRaises(RuntimeError):
                c.status("j000")
            self.assertEqual(len(c._req("GET", "/v1/rollouts")["jobs"]) >= 5, True)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_7_bad_requests(self):
        from rollout import RolloutError
        with self.assertRaises(RolloutError):
            self.svc.submit([], samples=1)
        with self.assertRaises(RolloutError):
            self.svc.submit(["chrome/a", "chrome/a"], samples=1)
        with self.assertRaises(RolloutError):
            self.svc.submit(["bare-id"], samples=1)
        with self.assertRaises(RolloutError):
            self.svc.submit(["chrome/x"], policy={"temperature": 1.0, "rm_rf": True})

    def test_8_profiles_and_step_caps(self):
        """configs/rollout_profiles.json: the default profile (student_triage) adds the fast reset-side settle with no cap;
        teacher_collect also batches the tasks per step cap min(50, 3*est_steps+10); explicit max_steps or another profile switch the cap off.
        A separate run that no worker serves, so nothing is executed."""
        import rollout_profiles
        est = {"e10": 10, "e12": 12, "e14": 14}
        svc = RolloutService("rollout_caps", runs_dir=self.runs, preset="fakeP", est_steps=est)

        def opts_of(job):
            out = {}
            for b in svc._spec(job)["batches"]:
                o = json.load(open(os.path.join(self.runs, "rollout_caps", "queue", b + ".opts.json")))
                m = json.load(open(os.path.join(self.runs, "rollout_caps", "queue", b + ".json")))
                for ids in m.values():
                    for i in ids:
                        out[i] = o["extra_args"]
            return out

        def flag(args, f):
            return args[len(args) - 1 - args[::-1].index(f) + 1]   # last occurrence wins, like argparse

        # default (user decision 2026-12-04): student_triage = fast settle, NO step cap
        prof = rollout_profiles.get(None)
        self.assertEqual(prof["name"], "student_triage")
        self.assertFalse(prof.get("step_cap"))
        job = svc.submit(["chrome/e10", "os/e14"], samples=1)
        self.assertEqual(svc._spec(job)["profile"], "student_triage")
        self.assertEqual(svc._spec(job)["step_caps"], {})
        for a in opts_of(job).values():
            self.assertNotIn("--max_steps", a)
            self.assertEqual(flag(a, "--settle_after_reset"), "20")
        # teacher_collect: same settle + per-task cap min(50, 3*est_steps+10)
        job = svc.submit(["chrome/e10", "chrome/e12", "os/e14", "os/unknown"], samples=2, batch_size=8, profile="teacher_collect")
        spec = svc._spec(job)
        self.assertEqual(spec["profile"], "teacher_collect")
        self.assertEqual(spec["step_caps"], {"e10": 40, "e12": 46, "e14": 50, "unknown": 50})
        o = opts_of(job)
        self.assertEqual({i: flag(a, "--max_steps") for i, a in o.items()}, {"e10": "40", "e12": "46", "e14": "50", "unknown": "50"})
        for a in o.values():
            self.assertEqual((flag(a, "--settle_after_reset"), flag(a, "--settle_before_eval"), flag(a, "--sleep_after_execution")),
                             ("20", "10", "5"))
        self.assertEqual(len(spec["batches"]), 6, "3 cap groups x 2 samples")
        # explicit max_steps wins: no per-task cap
        job = svc.submit(["chrome/e10", "os/e14"], samples=1, policy={"max_steps": 30})
        self.assertEqual(svc._spec(job)["step_caps"], {})
        self.assertEqual({flag(a, "--max_steps") for a in opts_of(job).values()}, {"30"})
        # OSWorld eval profile: standard settle, 50 steps for every task
        job = svc.submit(["chrome/e10", "os/e14"], samples=1, profile="osworld_eval")
        for a in opts_of(job).values():
            self.assertEqual((flag(a, "--settle_after_reset"), flag(a, "--settle_before_eval"), flag(a, "--max_steps")),
                             ("60", "20", "50"))
        # no profile at all: plain runner defaults
        job = svc.submit(["chrome/e10"], samples=1, profile="none")
        self.assertNotIn("--settle_after_reset", list(opts_of(job).values())[0])
        with self.assertRaises(Exception):
            svc.submit(["chrome/e10"], samples=1, profile="no_such_profile")
        for j in svc.jobs():
            svc.cancel(j)
        prof = rollout_profiles.get("teacher_collect")
        self.assertEqual(rollout_profiles.step_cap(prof, None), 50)
        self.assertEqual(rollout_profiles.step_cap(prof, 3), 19)


if __name__ == "__main__":
    unittest.main()
