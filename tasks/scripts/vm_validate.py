#!/usr/bin/env python
"""VM validation of generated tasks: for each task

    env.reset(task)          -> run the task's `config` setup in a fresh VM snapshot
    score0 = env.evaluate()  -> must be 0   (checker fails on the initial state)
    setup(vm_oracle)         -> run the oracle (file pushes / LO round-trip / HTTP posts / pyautogui)
    score1 = env.evaluate()  -> must be 1   (checker passes after the oracle)

Run with the OSWorld python (envs/osworld) from anywhere; the script chdirs into the OSWorld
clone (the docker provider resolves ./docker_vm_data relative to cwd) and registers the cua22_*
metrics on desktop_env.evaluators.metrics before creating DesktopEnv. Nothing in the OSWorld
clone is modified.

  # real run (starts docker VMs!)
  ~/cua22/envs/osworld/bin/python ~/cua22/build/tasks/scripts/vm_validate.py \
      --root ~/cua22/data/tasks/v1 --select per-family:1 --num-envs 2 \
      --out ~/cua22/data/tasks/v1/vm_validation/run1

  # no-VM rehearsal: same control flow against a mock env (offline getters + metric checks,
  # schema checks of setup / getter / metric names against the OSWorld sources)
  ~/cua22/envs/tasks/bin/python scripts/vm_validate.py --root ... --mock

  --open-timeout caps each 'open' setup step client-side (default 120 s, OSWorld waits 1810 s).
  --skip-ok-from <results.jsonl> skips families that already passed in an earlier run.
  --select: subset name from the manifest (dev_50, dev_100, train_100, train_500), "all",
            "per-family:N", or "ids:<id1>,<id2>".  Results are appended to <out>/results.jsonl
            and finished task ids are skipped on restart (resumable).
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from cua22tasks import layout  # noqa: E402


# ---------------------------------------------------------------------- task selection

def select(root, how):
    man = layout.read_manifest(root)
    if how == "all":
        return man
    if how.startswith("per-family:"):
        n = int(how.split(":")[1])
        c, out = collections.Counter(), []
        for e in sorted(man, key=lambda e: (e["family"], e["split"] != "dev", e["id"])):
            if c[e["family"]] < n:
                out.append(e)
                c[e["family"]] += 1
        return out
    if how.startswith("ids:"):
        ids = set(how[4:].split(","))
        return [e for e in man if e["id"] in ids]
    return [e for e in man if how in e.get("subsets", [])]


def load_task(root, e):
    d = os.path.join(root, e["task_dir"])
    with open(os.path.join(d, "task.json")) as f:
        task = json.load(f)
    with open(os.path.join(d, "oracle.json")) as f:
        orc = json.load(f)
    return task, orc


# ---------------------------------------------------------------------- mock env (no VM)

class SchemaIndex:
    """Names that exist in the OSWorld sources (parsed with ast, nothing imported)."""

    def __init__(self, osworld):
        def defs(paths, prefix="", suffix=""):
            out = set()
            for p in paths:
                with open(p) as f:
                    tree = ast.parse(f.read())
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef) and node.name.startswith(prefix) and node.name.endswith(suffix):
                        out.add(node.name[len(prefix):len(node.name) - len(suffix)] if suffix else node.name[len(prefix):])
            return out
        ev = os.path.join(osworld, "desktop_env", "evaluators")
        self.setup_types = defs([os.path.join(osworld, "desktop_env", "controllers", "setup.py")], "_", "_setup")
        self.getters = defs(glob.glob(os.path.join(ev, "getters", "*.py")), "get_")
        self.metrics = defs(glob.glob(os.path.join(ev, "metrics", "*.py")))
        from cua22tasks import metrics_ext
        self.metrics |= {n for n in metrics_ext.__all__ if n.startswith("cua22_")}
        self.metrics.add("infeasible")  # defined in metrics/__init__.py

    def check_steps(self, steps, where):
        errs = []
        for s in steps or []:
            if s.get("type") not in self.setup_types:
                errs.append(f"{where}: unknown setup type {s.get('type')}")
            if s.get("type") == "upload_file":
                for fl in s["parameters"]["files"]:
                    if not os.path.isabs(fl["local_path"]) or not os.path.exists(fl["local_path"]):
                        errs.append(f"{where}: upload source missing {fl['local_path']}")
        return errs

    def check_evaluator(self, ev):
        errs = self.check_steps(ev.get("postconfig"), "postconfig")
        funcs = ev["func"] if isinstance(ev["func"], list) else [ev["func"]]
        for f in funcs:
            if f not in self.metrics:
                errs.append(f"unknown metric {f}")
        for key in ("result", "expected"):
            cfgs = ev.get(key)
            cfgs = cfgs if isinstance(cfgs, list) else [cfgs]
            for c in cfgs:
                if c and c.get("type") not in self.getters:
                    errs.append(f"unknown getter get_{c.get('type')}")
                if c and c.get("type") == "local_file" and not os.path.exists(c["path"]):
                    errs.append(f"local_file missing {c['path']}")
        return errs


class MockSetup:
    def __init__(self, env):
        self.env = env

    def setup(self, steps, use_proxy=False):
        self.env.schema_errors += self.env.schema.check_steps(steps, "setup")
        if steps is self.env.orc["vm_oracle"]:
            self.env.state = dict(self.env.orc["initial"])
            self.env.state.update(self.env.orc["oracle"])
        return True


class MockEnv:
    """Same calls as DesktopEnv (reset / evaluate / setup_controller.setup / close)."""

    def __init__(self, schema, metrics, orc_lookup):
        self.schema, self.metrics, self.orc_lookup = schema, metrics, orc_lookup
        self.setup_controller = MockSetup(self)
        self.schema_errors = []
        self.action_history = []

    def reset(self, task_config=None):
        self.task = task_config
        self.orc = self.orc_lookup(task_config["id"])
        self.state = dict(self.orc["initial"])
        self.action_history = []
        self.schema_errors = self.schema.check_steps(task_config.get("config"), "config")
        self.schema_errors += self.schema.check_evaluator(task_config["evaluator"])
        # the config must upload every initial-state file the checker can see
        uploaded = {fl["path"] for s in task_config.get("config", []) if s["type"] == "upload_file"
                    for fl in s["parameters"]["files"]}
        created = set(task_config.get("cua22", {}).get("created_in_vm", []))
        for vp in self.orc["initial"]:
            if not vp.startswith("__virtual__/") and vp not in uploaded and vp not in created and not vp.endswith("state.json"):
                self.schema_errors.append(f"initial file not uploaded by config: {vp}")
        return {}

    def evaluate(self):
        from cua22tasks import offline
        declared = bool(self.action_history) and self.action_history[-1] == "FAIL"
        return offline.evaluate(self.task["evaluator"], self.state, self.metrics, declared_infeasible=declared)

    def close(self):
        pass


# ---------------------------------------------------------------------- worker

class _CappedRequests:
    """Stand-in for the `requests` module inside desktop_env.controllers.setup: identical except
    that POST /setup/open_file gets a client-side timeout of `cap` seconds instead of 1810 s.
    The guest server waits up to 30 min for the document's window title, so a modal dialog
    (e.g. LibreOffice document recovery) otherwise burns 30 min per task. The VM is reverted
    before the next task, so the abandoned server-side wait does no harm."""

    def __init__(self, real, cap):
        self._real, self._cap = real, cap

    def __getattr__(self, name):
        return getattr(self._real, name)

    def post(self, url, *args, **kwargs):
        if str(url).endswith("/setup/open_file"):
            kwargs["timeout"] = min(kwargs.get("timeout") or self._cap, self._cap)
        return self._real.post(url, *args, **kwargs)


def cap_open_file_timeout(cap):
    """Patch the in-process module object only; no OSWorld file is modified."""
    import requests
    import desktop_env.controllers.setup as osw_setup
    if not isinstance(osw_setup.requests, _CappedRequests):
        osw_setup.requests = _CappedRequests(requests, cap)


def make_env(a):
    if a.mock:
        from cua22tasks import offline
        metrics = offline.load_osworld_metrics(a.osworld)
        schema = SchemaIndex(a.osworld)
        cache = {}

        def lookup(tid):
            return cache[tid]
        env = MockEnv(schema, metrics, lookup)
        env._orc_cache = cache
        return env
    os.chdir(a.osworld)
    sys.path.insert(0, a.osworld)
    import logging
    logging.basicConfig(filename=os.path.join(a.out, f"worker_{os.getpid()}.log"), level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from cua22tasks import metrics_ext
    metrics_ext.register()
    cap_open_file_timeout(a.open_timeout)
    from desktop_env.desktop_env import DesktopEnv
    return DesktopEnv(provider_name=a.provider, path_to_vm=a.path_to_vm, action_space="pyautogui",
                      headless=True, os_type="Ubuntu", require_a11y_tree=False,
                      screen_size=(1920, 1080), cache_dir=os.path.join(a.out, "cache"))


def run_one(env, a, e):
    task, orc = load_task(a.root, e)
    if a.mock:
        env._orc_cache[task["id"]] = orc
    rec = {"id": task["id"], "family": e["family"], "split": e["split"], "vm_oracle_kind": e["vm_oracle_kind"]}
    t0 = time.time()
    try:
        env.reset(task_config=task)
        rec["t_reset"] = round(time.time() - t0, 1)
        if not a.mock:
            time.sleep(a.settle)
        rec["score_initial"] = float(env.evaluate())
        t1 = time.time()
        meta = task.get("cua22", {})
        if meta.get("infeasible"):
            # the "oracle" of an infeasible task is declaring it: last action FAIL
            env.action_history.append("FAIL")
            rec["score_oracle"] = float(env.evaluate())
            env.action_history.pop()
        else:
            if not env.setup_controller.setup(orc["vm_oracle"]):
                raise RuntimeError("oracle setup returned False")
            if not a.mock:
                time.sleep(a.oracle_settle)
            rec["score_oracle"] = float(env.evaluate())
            if meta.get("twin_of"):  # a feasible twin must score 0 if the agent declares infeasibility
                env.action_history.append("FAIL")
                rec["score_declared"] = float(env.evaluate())
                env.action_history.pop()
        rec["t_oracle_eval"] = round(time.time() - t1, 1)
    except Exception as ex:
        rec["error"] = f"{type(ex).__name__}: {ex}"[:500]
        rec["trace"] = traceback.format_exc()[-1500:]
        if not a.mock:
            try:
                shot = env.controller.get_screenshot()
                if shot:
                    os.makedirs(os.path.join(a.out, "shots"), exist_ok=True)
                    with open(os.path.join(a.out, "shots", task["id"] + ".png"), "wb") as f:
                        f.write(shot)
            except Exception:
                pass
    if a.mock and env.schema_errors:
        rec["schema_errors"] = env.schema_errors
    rec["ok"] = (rec.get("score_initial") == 0.0 and rec.get("score_oracle") == 1.0 and "error" not in rec
                 and not rec.get("schema_errors") and rec.get("score_declared", 0.0) == 0.0)
    rec["t_total"] = round(time.time() - t0, 1)
    return rec


def worker(a, entries, q):
    env = None
    try:
        env = make_env(a)
        for e in entries:
            q.put(run_one(env, a, e))
    except Exception:
        q.put({"fatal": traceback.format_exc()[-2000:]})
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--osworld", default=os.path.expanduser("~/cua22/OSWorld"))
    ap.add_argument("--select", default="per-family:1")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--provider", default="docker")
    ap.add_argument("--path-to-vm", default=None)
    ap.add_argument("--settle", type=float, default=5.0, help="seconds after setup before the first evaluate")
    ap.add_argument("--oracle-settle", type=float, default=5.0, help="seconds after the oracle before evaluate")
    ap.add_argument("--open-timeout", type=float, default=120.0,
                    help="client-side cap (s) on setup 'open' steps; OSWorld's default is 1810 s")
    ap.add_argument("--families", default="", help="comma list: keep only these families (after --select)")
    ap.add_argument("--skip-ok-from", default="", help="results.jsonl of an earlier run: skip tasks that were ok there")
    ap.add_argument("--out", default="")
    ap.add_argument("--mock", action="store_true", help="no VM: rehearse against a mock env")
    ap.add_argument("--dry-run", action="store_true", help="only print the plan")
    a = ap.parse_args()
    a.root = os.path.abspath(os.path.expanduser(a.root))
    a.osworld = os.path.abspath(os.path.expanduser(a.osworld))
    a.out = os.path.abspath(os.path.expanduser(a.out or os.path.join(a.root, "vm_validation", "mock" if a.mock else "run")))
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(res_path):
        with open(res_path) as f:
            done = {json.loads(l)["id"] for l in f if l.strip() and "id" in json.loads(l)}
    entries = [e for e in select(a.root, a.select) if e["id"] not in done]
    if a.families:
        keep = set(a.families.split(","))
        entries = [e for e in entries if e["family"] in keep]
    if a.skip_ok_from:
        with open(os.path.expanduser(a.skip_ok_from)) as f:
            ok_fams = {r["family"] for r in map(json.loads, filter(str.strip, f)) if r.get("ok")}
        entries = [e for e in entries if e["family"] not in ok_fams]
    kinds = collections.Counter(e["vm_oracle_kind"] for e in entries)
    est = {"file": 150, "lo_roundtrip": 200, "http": 170, "gui": 190, "mixed": 200, "declare": 110}
    secs = sum(est.get(e["vm_oracle_kind"], 200) for e in entries) / max(1, a.num_envs)
    print(json.dumps({"tasks": len(entries), "already_done": len(done), "families": len({e["family"] for e in entries}),
                      "oracle_kinds": kinds, "num_envs": a.num_envs, "mock": a.mock,
                      "estimated_wall_min": round(secs / 60, 1) if not a.mock else 0}, default=str))
    if a.dry_run or not entries:
        return
    n = max(1, min(a.num_envs, len(entries)))
    shards = [entries[i::n] for i in range(n)]
    q = mp.Queue()
    procs = [mp.Process(target=worker, args=(a, s, q)) for s in shards]
    for p in procs:
        p.start()
    live, recs = n, []
    with open(res_path, "a") as f:
        while live:
            r = q.get()
            if r is None:
                live -= 1
                continue
            if "fatal" in r:
                print("FATAL worker:", r["fatal"])
                continue
            recs.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            flag = "OK  " if r["ok"] else "FAIL"
            print(f"{flag} {r['family']:30s} {r['id'][:8]} init={r.get('score_initial')} oracle={r.get('score_oracle')} "
                  f"{r.get('t_total')}s {r.get('error', '')[:120]} {'; '.join(r.get('schema_errors', [])[:2])}", flush=True)
    for p in procs:
        p.join()
    fam = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        fam[r["family"]][0] += r["ok"]
        fam[r["family"]][1] += 1
    summary = {"tasks": len(recs), "ok": sum(r["ok"] for r in recs),
               "failed_families": {k: f"{v[0]}/{v[1]}" for k, v in sorted(fam.items()) if v[0] < v[1]},
               "mean_task_s": round(sum(r["t_total"] for r in recs) / max(1, len(recs)), 1)}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
