"""Unit tests of lib/orch.py (queue bookkeeping): legacy line parsing, batch filtering, finalize keeping batch opts,
status on a legacy EvoCUA-style run. Pure filesystem, no workers."""
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout

ORCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ORCH, "lib"))
import orch  # noqa: E402


def run_cli(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = orch.main(list(argv))
    return rc, buf.getvalue()


def touch_result(runs, run, sub, model, domain, tid, score="1.0", age=0):
    d = os.path.join(runs, run, "results", sub, "pyautogui", "screenshot", model, domain, tid) if sub else \
        os.path.join(runs, run, "results", "pyautogui", "screenshot", model, domain, tid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "result.txt"), "w") as f:
        f.write(score + "\n")
    if age:
        t = time.time() - age
        os.utime(os.path.join(d, "result.txt"), (t, t))


class OrchTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="cua22orchpy.")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_parse_kv_new_and_legacy(self):
        self.assertEqual(orch.parse_kv("rc=0 status=ok machine=laptop vms=5 secs=3")["vms"], "5")
        legacy_done = orch.parse_kv("rc=0 laptop 2026-12-01_22:23:05 vms=5")
        self.assertEqual((legacy_done["machine"], legacy_done["vms"], legacy_done["ts"]),
                         ("laptop", "5", "2026-12-01_22:23:05"))
        self.assertEqual(orch.parse_kv("laptop-2026-12-01_20:03:24 vms=5")["machine"], "laptop")
        self.assertEqual(orch.parse_kv("server 2026-12-01_18:23:19")["machine"], "server")
        self.assertEqual(orch.parse_kv("rc=0 2026-12-01_22:00:31 vms=4").get("machine"), None)

    def test_plan_batches_shuffle_taper(self):
        tasks = [("d", f"t{i:02d}") for i in range(14)]
        a = orch.plan_batches(tasks, 4, 3, False)
        b = orch.plan_batches(tasks, 4, 3, False)
        self.assertEqual(a, b)
        self.assertNotEqual(a, orch.plan_batches(tasks, 4, 4, False))
        self.assertEqual([len(x) for x in orch.plan_batches(tasks, 4, None, True)], [4, 2, 2, 2, 2, 2])
        self.assertEqual(sorted(t for x in a for t in x), tasks)

    def test_filter_batch_with_sub_dirs(self):
        batch = os.path.join(self.d, "b.json")
        json.dump({"chrome": ["a", "b"], "os": ["c"]}, open(batch, "w"))
        fin = os.path.join(self.d, "fin.txt")
        open(fin, "w").write("\n".join([
            "./pyautogui/screenshot/M/chrome/a/result.txt",            # sample '' (no sub)
            "./j1/s1/pyautogui/screenshot/M/chrome/b/result.txt",      # other sub
            "./j1/s0/pyautogui/screenshot/M/os/c/result.txt",
            "./pyautogui/screenshot/OTHER/os/c/result.txt"]))
        out = os.path.join(self.d, "todo.json")
        rc, txt = run_cli("filter-batch", "--batch", batch, "--finished", fin, "--preset", "M", "--out", out)
        self.assertEqual((rc, txt.strip()), (0, "todo=2 finished=1 total=3"))
        self.assertEqual(json.load(open(out)), {"chrome": ["b"], "os": ["c"]})
        rc, txt = run_cli("filter-batch", "--batch", batch, "--finished", fin, "--preset", "M", "--sub", "j1/s0", "--out", out)
        self.assertEqual(txt.strip(), "todo=2 finished=1 total=3")
        self.assertEqual(json.load(open(out)), {"chrome": ["a", "b"]})
        rc, txt = run_cli("filter-batch", "--batch", batch, "--finished", fin, "--preset", "M", "--sub", "j1/s1", "--out", out)
        self.assertEqual(json.load(open(out)), {"chrome": ["a"], "os": ["c"]})

    def test_finalize_keeps_opts_of_the_original_batch(self):
        runs = self.d
        run = orch.Run("rr", runs)
        orch.ensure_run_dirs(run)
        open(run.p("ctl", "preset"), "w").write("holo-3.1-4b\n")
        opts = {"result_subdir": "j9/s1", "model": "student-v3", "extra_args": ["--model", "student-v3", "--temperature", "1.0"]}
        orch.write_json_atomic(run.p("queue", "p5_j9_000.opts.json"), opts)
        orch.write_json_atomic(run.p("queue", "p5_j9_000.json"), {"os": ["x", "y"]})
        os.makedirs(run.p("claims", "p5_j9_000"))
        open(run.p("claims", "p5_j9_000", "owner"), "w").write("server 2026-12-02_00:00:00 vms=3\n")
        open(run.p("done", "p5_j9_000"), "w").write("rc=0 status=partial machine=server vms=3 missing=1\n")
        touch_result(runs, "rr", "j9/s1", "student-v3", "os", "x")            # y is missing
        rc, out = run_cli("finalize", "rr", "--runs", runs, "--batch-size", "4")
        self.assertEqual(rc, 0, out)
        names = [b for b in run.batches() if b.startswith("r1_")]
        self.assertEqual(len(names), 1, names)
        self.assertEqual(run.batch_opts(names[0]), opts, "retry batch must keep model/extra_args/result_subdir")
        self.assertEqual(run.batch_tasks(names[0]), [("os", "y")])
        self.assertEqual(run.retries(), {"j9/s1|os|y": 1})
        # idempotent: queued retry batch covers the task
        rc, out = run_cli("finalize", "rr", "--runs", runs)
        self.assertIn("0 to re-queue", out)

    def test_status_on_a_legacy_run(self):
        runs = self.d
        run = orch.Run("legacy", runs)
        for sub in ("queue", "claims", "done"):
            os.makedirs(run.p(sub))
        orch.write_json_atomic(run.p("queue", "b00.json"), {"os": ["a", "b"]})
        orch.write_json_atomic(run.p("queue", "b01.json"), {"os": ["c"]})
        orch.write_json_atomic(run.p("queue", "b02.json"), {"os": ["d"]})
        os.makedirs(run.p("claims", "b00")); open(run.p("claims", "b00", "owner"), "w").write("server 2026-12-01_18:23:19\n")
        open(run.p("done", "b00"), "w").write("rc=0 2026-12-01_19:17:44 vms=4\n")
        os.makedirs(run.p("claims", "b01")); open(run.p("claims", "b01", "owner"), "w").write("laptop-2026-12-01_20:03:24 vms=5\n")
        old = time.time() - 7200
        os.utime(run.p("claims", "b01"), (old, old))
        touch_result(runs, "legacy", "", "EvoCUA", "os", "a", "0.0", age=3000)
        touch_result(runs, "legacy", "", "EvoCUA", "os", "b", "1.0", age=100)
        rc, out = run_cli("status", "legacy", "--runs", runs)
        self.assertEqual(rc, 0)
        self.assertIn("2/4 done", out)
        self.assertIn("1 done, 1 running, 0 stale, 1 queued", out, "legacy claims have no heartbeat: running, not stale")
        self.assertRegex(out, r"b00\s+done\s+server\s+4")
        rc, js = run_cli("status", "legacy", "--runs", runs, "--json")
        self.assertEqual(json.loads(js)["tasks_finished"], 2)


if __name__ == "__main__":
    unittest.main()
