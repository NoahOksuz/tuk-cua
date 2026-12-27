"""Rollout service (skeleton): N tasks x K samples on the shared VM pool, results as rewards / trajectories.

Everything is derived from the filesystem of ONE queue run (default ``rollout``, on the server), so the service
process is stateless and crash-safe: restart it and every job is still there. It does not start VMs itself; the
normal queue workers do (``worker_server.sh rollout <preset> --daemon`` and ``worker_laptop.sh ...``). A job is
turned into queue batches ``p<prio>_<job>_<NNN>`` with a sidecar ``queue/<batch>.opts.json``::

    {"result_subdir": "<job>/s<k>",            # results/<job>/s<k>/pyautogui/screenshot/<model>/<domain>/<task>/
     "model": "<served model name>",           # result dir key; defaults to the run's preset
     "extra_args": ["--model", ..., "--temperature", ...]}   # appended to the runner command line

Rollout profile (configs/rollout_profiles.json, 2026-12-04): every job runs under one profile (default: the config's
default_profile, "train": fast reset-side settle + per-task step cap). Its runner flags come before the policy flags and
the job's extra_args (so those override them). A step-cap profile batches the tasks per cap and adds ``--max_steps <cap>``
to each batch; an explicit policy max_steps or --max_steps in extra_args switches the cap off. profile=None in the
constructor = the config default; profile="none" = no profile flags at all (plain runner defaults).

Rollout identity: ``<job>/<domain>/<task_id>/s<k>``. Interface doc: docs/ROLLOUT_SERVICE.md.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ORCH = os.path.dirname(_HERE)
for _p in (os.path.join(_ORCH, "lib"), _ORCH):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import orch  # noqa: E402  (lib/orch.py)
import rollout_profiles  # noqa: E402  (lib/rollout_profiles.py: runner settle flags + per-task step cap, configs/)

try:  # trajectory records are optional: reward-only use needs nothing but the filesystem
    import cua22_traj  # noqa: E402
except Exception:  # pragma: no cover
    cua22_traj = None

# policy -> runner flags. Only these are accepted from a client (the runner has many more switches).
POLICY_FLAGS = {
    "temperature": "--temperature", "top_p": "--top_p", "top_k": "--top_k", "max_tokens": "--max_tokens",
    "enable_thinking": "--enable_thinking", "reasoning_effort": "--reasoning_effort", "max_steps": "--max_steps",
    "base_url": "--base_url", "final_step_policy": "--final_step_policy", "max_images": "--max_images",
    "presence_penalty": "--presence_penalty",
}
MACHINES = ("server", "laptop")


class RolloutError(Exception):
    pass


def _now() -> float:
    return time.time()


def _wjson(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    orch.write_json_atomic(path, obj)


def parse_task(t: Any, index: Optional[Dict[str, str]] = None) -> Tuple[str, str]:
    """'domain/task_id' | {'domain':..,'id'|'task_id':..} | bare id (needs a task index) -> (domain, id)."""
    if isinstance(t, dict):
        d = t.get("domain")
        i = t.get("id") or t.get("task_id")
        if d and i:
            return str(d), str(i)
        t = i or ""
    t = str(t)
    if "/" in t:
        d, i = t.split("/", 1)
        return d, i
    if index and t in index:
        return index[t], t
    raise RolloutError(f"cannot resolve task '{t}': give 'domain/task_id' or load a task index")


def load_task_index(meta_paths: Iterable[str]) -> Dict[str, str]:
    idx: Dict[str, str] = {}
    for p in meta_paths:
        m = orch.read_json(p, {}) or {}
        for d, ids in m.items():
            for i in ids:
                idx[i] = d
    return idx


class RolloutService:
    def __init__(self, run: str = "rollout", runs_dir: Optional[str] = None, preset: Optional[str] = None,
                 max_retries: int = 1, task_index: Optional[Dict[str, str]] = None, profile: Optional[str] = None,
                 est_steps: Optional[Dict[str, int]] = None):
        self.run = orch.Run(run, runs_dir)
        self.profile = profile          # default profile for submit(); None = the config's default_profile
        self.est_steps = est_steps      # task id -> est_steps override (default: the profile's manifests)
        orch.ensure_run_dirs(self.run)
        os.makedirs(self.run.p("jobs"), exist_ok=True)
        self.max_retries = max_retries
        self.task_index = task_index or {}
        self._lock = threading.RLock()          # maintain()/submit()/cancel() mutate spec.json; HTTP threads share one service
        cur = self.run.preset
        if preset:
            if cur and cur != preset:
                raise RolloutError(f"run '{run}' is bound to preset '{cur}', not '{preset}'")
            if not cur:
                with open(self.run.p("ctl", "preset"), "w", encoding="utf-8") as f:
                    f.write(preset + "\n")
        if not os.path.exists(self.run.p("run.json")):
            orch.write_json_atomic(self.run.p("run.json"), {"run": run, "kind": "rollout", "preset": preset,
                                                            "created": time.strftime("%F_%T")})
        self.preset = self.run.preset

    # ------------------------------------------------------------------------------ jobs
    def _job_dir(self, job: str) -> str:
        return self.run.p("jobs", job)

    def _spec(self, job: str) -> Dict[str, Any]:
        spec = orch.read_json(os.path.join(self._job_dir(job), "spec.json"))
        if spec is None:
            raise RolloutError(f"unknown job '{job}'")
        return spec

    def jobs(self) -> List[str]:
        return sorted(os.path.basename(d) for d in glob.glob(self.run.p("jobs", "j*")))

    @staticmethod
    def policy_args(policy: Dict[str, Any]) -> List[str]:
        args: List[str] = []
        for k, v in (policy or {}).items():
            if k in ("model", "name"):
                continue
            if k not in POLICY_FLAGS:
                raise RolloutError(f"unsupported policy field '{k}' (allowed: model, {', '.join(sorted(POLICY_FLAGS))})")
            if v is None:
                continue
            args += [POLICY_FLAGS[k], str(v).lower() if isinstance(v, bool) else str(v)]
        return args

    def submit(self, tasks: List[Any], samples: int = 1, policy: Optional[Dict[str, Any]] = None,
               priority: int = 5, batch_size: Optional[int] = None, tag: str = "",
               task_config_dir: Optional[str] = None, extra_args: Optional[List[str]] = None,
               profile: Optional[str] = None) -> str:
        """Queue tasks x samples. Returns the job id immediately; results are read with status()/results()/wait()."""
        with self._lock:
            return self._submit(tasks, samples, policy, priority, batch_size, tag, task_config_dir, extra_args, profile)

    def _profile(self, name: Optional[str]) -> Optional[Dict[str, Any]]:
        name = name or self.profile
        if name == "none":
            return None
        try:
            return rollout_profiles.get(name)
        except rollout_profiles.ProfileError as e:
            raise RolloutError(str(e)) from None

    def _submit(self, tasks, samples, policy, priority, batch_size, tag, task_config_dir, extra_args, profile=None) -> str:
        if not tasks or samples < 1:
            raise RolloutError("need at least one task and samples >= 1")
        if not 0 <= priority <= 9:
            raise RolloutError("priority must be 0 (first) .. 9 (last)")
        parsed = [parse_task(t, self.task_index) for t in tasks]
        if len(set(parsed)) != len(parsed):
            raise RolloutError("duplicate tasks in one job (use samples=K for repeats)")
        policy = dict(policy or {})
        model = policy.get("model") or self.preset
        if not model:
            raise RolloutError("no model: set policy.model or bind a preset to the run")
        bs = batch_size or self._default_batch_size(len(parsed) * samples)
        job = f"j{int(_now() * 1000):013d}"
        jd = self._job_dir(job)
        prof = self._profile(profile)
        extra = []
        if policy.get("model"):
            extra += ["--model", str(policy["model"])]
        extra += rollout_profiles.extra_args(prof) if prof else []
        extra += self.policy_args(policy)
        extra += list(extra_args or [])
        caps: Dict[str, int] = {}
        if prof and prof.get("step_cap") and policy.get("max_steps") is None and not rollout_profiles.has_max_steps(extra):
            caps = rollout_profiles.caps_for(prof, sorted({i for _, i in parsed}), self.est_steps)
        spec = {"job": job, "created": _now(), "tag": tag, "tasks": [f"{d}/{i}" for d, i in parsed],
                "samples": samples, "policy": policy, "model": model, "priority": priority, "batch_size": bs,
                "extra_args": extra, "task_config_dir": task_config_dir or "", "batches": [], "retries": {}, "cancelled": False,
                "profile": prof["name"] if prof else "none", "step_caps": caps}
        _wjson(os.path.join(jd, "spec.json"), spec)
        self._enqueue(spec, [(d, i, k) for k in range(samples) for d, i in parsed], first=True)
        return job

    def _default_batch_size(self, n_rollouts: int) -> int:
        vms = 0
        for m in self._worker_states().values():
            try:
                vms += int(m.get("vms", 0))
            except ValueError:
                pass
        vms = vms or 8
        return max(1, min(8, -(-n_rollouts // vms)))

    def _enqueue(self, spec: Dict[str, Any], rollouts: List[Tuple[str, str, int]], first: bool,
                 name_prefix: str = "") -> List[str]:
        """Batches are per sample index (one result dir per batch). Order: task-chunk major, sample minor, so the K
        samples of a task finish about together (a GRPO group is complete early). With per-task step caps
        (spec["step_caps"]) the rollouts are grouped per cap first (largest cap first): one --max_steps per batch."""
        job, bs = spec["job"], spec["batch_size"]
        caps = spec.get("step_caps") or {}
        by_cap: Dict[Optional[int], List[Tuple[str, str, int]]] = {}
        for d, i, s in rollouts:
            by_cap.setdefault(caps.get(i), []).append((d, i, s))
        names: List[str] = []
        seq = len(spec["batches"])
        for cap in sorted(by_cap, key=lambda c: -(c or 10 ** 6)):
            extra = list(spec["extra_args"]) + (["--max_steps", str(cap)] if cap else [])
            by_k: Dict[int, List[Tuple[str, str]]] = {}
            for d, i, s in by_cap[cap]:
                by_k.setdefault(s, []).append((d, i))
            n_chunks = max(-(-len(v) // bs) for v in by_k.values())
            for c in range(n_chunks):
                for s in sorted(by_k):
                    chunk = by_k[s][c * bs:(c + 1) * bs]
                    if not chunk:
                        continue
                    b = f"p{spec['priority']}_{job}_{name_prefix}{seq:03d}"
                    seq += 1
                    opts = {"result_subdir": f"{job}/s{s}", "model": spec["model"], "extra_args": extra}
                    if spec.get("task_config_dir"):
                        opts["task_config_dir"] = spec["task_config_dir"]   # a box gets a synced copy; local roles pass it through
                    orch.write_json_atomic(self.run.p("queue", f"{b}.opts.json"), opts)
                    orch.write_json_atomic(self.run.p("queue", f"{b}.json"), orch.as_meta(chunk))  # batch file last
                    names.append(b)
        spec["batches"] = spec["batches"] + names
        _wjson(os.path.join(self._job_dir(job), "spec.json"), spec)
        self._event(f"submit {job} rollouts={len(rollouts)} batches={len(names)} tag={spec.get('tag', '')}")
        return names

    # ------------------------------------------------------------------------------ rollout state
    def _task_dir(self, spec: Dict[str, Any], d: str, i: str, k: int) -> str:
        return self.run.p("results", spec["job"], f"s{k}", orch.MODEL_SUBPATH, spec["model"], d, i)

    def _batch_of(self, spec: Dict[str, Any]) -> Dict[Tuple[str, str, int], str]:
        out: Dict[Tuple[str, str, int], str] = {}
        for b in spec["batches"]:
            sub = self.run.batch_sub(b)
            try:
                k = int(sub.rsplit("/s", 1)[1])
            except (IndexError, ValueError):
                continue
            for d, i in self.run.batch_tasks(b):
                out[(d, i, k)] = b          # later (retry) batches win
        return out

    def _rollouts(self, job: str) -> List[Dict[str, Any]]:
        spec = self._spec(job)
        b_of = self._batch_of(spec)
        rows = []
        for k in range(spec["samples"]):
            for t in spec["tasks"]:
                d, i = t.split("/", 1)
                td = self._task_dir(spec, d, i, k)
                rid = f"{job}/{d}/{i}/s{k}"
                row: Dict[str, Any] = {"rollout_id": rid, "job": job, "domain": d, "task_id": i, "sample": k,
                                       "task_dir": td, "batch": b_of.get((d, i, k)), "reward": None, "mtime": None}
                rf = os.path.join(td, "result.txt")
                if os.path.isfile(rf):
                    reward, st = (None, "bad_result")
                    if cua22_traj is not None:
                        reward, st = cua22_traj.reward_from_task_dir(td)
                    else:
                        try:
                            reward, st = float(orch.read_text(rf).strip()), "ok"
                        except ValueError:
                            pass
                    row.update(state="done" if st == "ok" else "failed", reward=reward, reward_status=st,
                               mtime=os.stat(rf).st_mtime)
                else:
                    row["state"] = self._pending_state(spec, row)
                rows.append(row)
        return rows

    def _pending_state(self, spec: Dict[str, Any], row: Dict[str, Any]) -> str:
        b = row["batch"]
        if b is not None:
            if self.run.read_done(b):
                return "failed"                   # batch finished but this task has no result.txt
            if os.path.isdir(self.run.p("claims", b)):
                return "running"                  # claimed: a cancelled job still lets this batch finish
        if spec.get("cancelled"):
            return "cancelled"
        if b is not None and not os.path.isfile(self.run.p("queue", f"{b}.json")):
            return "cancelled"
        return "queued"

    def status(self, job: str, detail: bool = False) -> Dict[str, Any]:
        self.maintain(job)
        spec = self._spec(job)
        rows = self._rollouts(job)
        counts: Dict[str, int] = {}
        for r in rows:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        total = len(rows)
        open_n = counts.get("queued", 0) + counts.get("running", 0)
        state = "done" if open_n == 0 else ("running" if counts.get("running") or counts.get("done") else "queued")
        if spec.get("cancelled") and open_n == 0:
            state = "cancelled"
        rewards = [r["reward"] for r in rows if r["state"] == "done" and r["reward"] is not None]
        out = {"job": job, "state": state, "tag": spec.get("tag", ""), "total": total, "counts": counts,
               "mean_reward": (sum(rewards) / len(rewards)) if rewards else None, "model": spec["model"],
               "samples": spec["samples"], "priority": spec["priority"], "created": spec["created"],
               "batches": len(spec["batches"]), "retries": sum(spec.get("retries", {}).values())}
        if detail:
            out["rollouts"] = [{k: v for k, v in r.items() if k != "mtime"} for r in rows]
        return out

    def results(self, job: str, since: int = 0, include: str = "reward", success_threshold: float = 1.0
                ) -> Dict[str, Any]:
        """Finished rollouts in completion order. ``since`` is the cursor returned as ``next`` by the previous call.
        include: 'reward' (cheap: reward + steps/terminal from summary.json), 'trajectory' (compact cua22.traj/1
        record, steps included -- verified request rebuild happens in the store, not here), 'path' (task_dir only)."""
        done = sorted((r for r in self._rollouts(job) if r["state"] in ("done", "failed") and r["mtime"]),
                      key=lambda r: (r["mtime"], r["rollout_id"]))
        page = done[since:]
        out = []
        for r in page:
            item = {k: v for k, v in r.items() if k not in ("mtime",)}
            item["finished_at"] = r["mtime"]
            if include in ("reward", "trajectory"):
                summ = orch.read_json(os.path.join(r["task_dir"], "summary.json"), {}) or {}
                item.update(steps=summ.get("steps"), terminal=summ.get("terminal"),
                            infeasible=summ.get("infeasible_task"), success=(r["reward"] is not None and
                                                                             r["reward"] >= success_threshold))
            if include == "trajectory":
                if cua22_traj is None:
                    raise RolloutError("cua22_traj is not importable; use include='reward'")
                item["trajectory"] = cua22_traj.load_task_dir(
                    r["task_dir"], meta={"run": self.run.name, "sample_idx": r["sample"], "source": "rollout",
                                         "split": "train", "job": job}, success_threshold=success_threshold)
            out.append(item)
        return {"job": job, "items": out, "next": since + len(out)}

    def wait(self, job: str, timeout: float = 600.0, poll: float = 2.0) -> Dict[str, Any]:
        end = _now() + timeout
        while True:
            st = self.status(job)
            if st["state"] in ("done", "cancelled") or _now() >= end:
                return st
            time.sleep(poll)

    def iter_finished(self, job: str, include: str = "reward", poll: float = 2.0, timeout: Optional[float] = None):
        """Generator: yields each rollout as soon as it finishes (what an async trainer wants)."""
        cursor, end = 0, (_now() + timeout) if timeout else None
        while True:
            res = self.results(job, cursor, include)
            for it in res["items"]:
                yield it
            cursor = res["next"]
            st = self.status(job)
            if st["state"] in ("done", "cancelled") and cursor >= st["total"] - st["counts"].get("cancelled", 0):
                return
            if end and _now() >= end:
                return
            time.sleep(poll)

    # ------------------------------------------------------------------------------ maintenance / retries / cancel
    def maintain(self, job: Optional[str] = None) -> None:
        with self._lock:
            self._maintain(job)

    def _maintain(self, job: Optional[str] = None) -> None:
        """Re-queue rollouts whose batch ended without a result (runner crash, drained VM host that never came back).
        At most ``max_retries`` times per rollout; after that they stay `failed` with reward None."""
        for j in ([job] if job else self.jobs()):
            spec = self._spec(j)
            if spec.get("cancelled"):
                continue
            todo: List[Tuple[str, str, int]] = []
            for r in self._rollouts(j):
                if r["state"] != "failed" or r.get("reward_status") in ("ok", "bad_result"):
                    continue
                key = r["rollout_id"]
                if spec["retries"].get(key, 0) < self.max_retries:
                    spec["retries"][key] = spec["retries"].get(key, 0) + 1
                    todo.append((r["domain"], r["task_id"], r["sample"]))
            if todo:
                self._enqueue(spec, todo, first=False, name_prefix="r")
                self._event(f"retry {j}: {len(todo)} rollout(s) re-queued")

    def cancel(self, job: str) -> Dict[str, Any]:
        """Withdraw the job's batches that nobody has claimed yet. Batches that already run continue (their results
        are still readable); the worker ignores a claim whose batch file vanished."""
        with self._lock:
            return self._cancel(job)

    def _cancel(self, job: str) -> Dict[str, Any]:
        spec = self._spec(job)
        spec["cancelled"] = True
        _wjson(os.path.join(self._job_dir(job), "spec.json"), spec)
        removed = 0
        for b in spec["batches"]:
            if os.path.isdir(self.run.p("claims", b)):
                continue
            for suf in (".json", ".opts.json"):
                try:
                    os.remove(self.run.p("queue", b + suf))
                    removed += suf == ".json"
                except OSError:
                    pass
        self._event(f"cancel {job}: withdrew {removed} unclaimed batch(es)")
        return {"job": job, "withdrawn_batches": removed}

    # ------------------------------------------------------------------------------ pool control
    def _worker_states(self) -> Dict[str, Dict[str, str]]:
        out = {}
        for f in glob.glob(self.run.p("workers", "*.state")):
            st = orch.parse_kv(orch.read_text(f))
            try:
                st["age"] = f"{_now() - os.stat(f).st_mtime:.0f}"
            except OSError:
                pass
            out[os.path.basename(f)[:-6]] = st
        return out

    def pool(self) -> Dict[str, Any]:
        ctl = {os.path.basename(f): orch.read_text(f).strip() for f in glob.glob(self.run.p("ctl", "*"))}
        batches = self.run.batches()
        claimed = [b for b in batches if os.path.isdir(self.run.p("claims", b)) and not self.run.read_done(b)]
        queued = [b for b in batches if not os.path.isdir(self.run.p("claims", b))]
        machines = {}
        for m, st in self._worker_states().items():
            machines[m] = {"phase": st.get("phase"), "vms": int(st.get("vms") or 0), "batch": st.get("batch") or None,
                           "desired": ctl.get(f"{m}_vms"), "state_age_s": float(st.get("age", 0) or 0)}
        return {"run": self.run.name, "preset": self.preset, "machines": machines,
                "total_vms": sum(m["vms"] for m in machines.values()), "queued_batches": len(queued),
                "running_batches": len(claimed), "ctl": ctl}

    def scale(self, machine: str, vms: Any, drain: bool = False) -> Dict[str, Any]:
        """Set a machine's desired VM count (int | 'auto' | 0 | 'exit'). Applied at its next batch boundary, or right
        now with drain=True (running batch released, finished tasks kept)."""
        if str(vms) not in ("auto", "exit") and not str(vms).isdigit():
            raise RolloutError("vms must be an integer, 'auto' or 'exit'")
        self._ctl(f"{machine}_vms", str(vms))
        if drain:
            self._ctl(f"{machine}_drain", f"{int(_now())}-svc")
        self._event(f"scale {machine}={vms} drain={drain}")
        return self.pool()

    def machines(self) -> List[str]:
        """Machines of this run: server/laptop plus every host that has a ctl/<m>_vms file or a worker state (e.g. gcp)."""
        found = set(MACHINES)
        for f in glob.glob(self.run.p("ctl", "*_vms")):
            found.add(os.path.basename(f)[:-4])
        found.update(self._worker_states().keys())
        return sorted(found)

    def pause(self, drain: bool = False, machines: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Stop starting new batches (e.g. around a weight swap on the shared vLLM). drain=True also releases running
        batches now so no rollout is in flight during the swap."""
        self._saved = getattr(self, "_saved", {})
        for m in (machines or self.machines()):
            self._saved[m] = orch.read_text(self.run.p("ctl", f"{m}_vms")).strip() or None
            self.scale(m, 0, drain=drain)
        return self.pool()

    def resume(self, vms: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Undo pause(): ``vms`` = {machine: N}, default = the values saved by pause() (fallback: server auto, laptop 5)."""
        saved = getattr(self, "_saved", {})
        for m in sorted(set(self.machines()) | set(saved)):
            v = (vms or {}).get(m, saved.get(m) or ("auto" if m == "server" else 5))
            self.scale(m, v)
        return self.pool()

    def _ctl(self, name: str, value: str) -> None:
        os.makedirs(self.run.p("ctl"), exist_ok=True)
        tmp = self.run.p("ctl", f".{name}.tmp{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(value + "\n")
        os.replace(tmp, self.run.p("ctl", name))

    def _event(self, msg: str) -> None:
        try:
            with open(self.run.p("events.log"), "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%F_%T')} rollout-service {msg}\n")
        except OSError:
            pass
