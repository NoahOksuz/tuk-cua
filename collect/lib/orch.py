#!/usr/bin/env python3
"""cua22 queue bookkeeping: make_queue / status / finalize / batch filtering (stdlib only).

Run layout (same on the queue host = the server, ``~/cua22/runs/<run>/``)::

    run.json            run config written by make-queue (preset is bound by the first worker)
    meta.json           copy of the task list (OSWorld format: {domain: [task ids]})
    queue/<b>.json      one batch = a meta fragment (the runner takes it as --test_all_meta_path)
    queue/<b>.opts.json optional sidecar: {"result_subdir": "s1", "extra_args": [...]}
    claims/<b>/owner    atomic mkdir claim; owner = "<machine> <ts> vms=N pid=P"
    claims/<b>/heartbeat   touched by the owning worker every ~30 s
    done/<b>            one line of key=value ("rc=0 machine=laptop vms=5 secs=... finished=.. missing=..")
    results/[<sub>/]pyautogui/screenshot/<preset>/<domain>/<task>/result.txt   (+ agent_steps.jsonl ...)
    ctl/<machine>_vms   desired VM count (int | auto | exit), read at each batch boundary
    ctl/<machine>_drain nonce; a change makes that machine's worker release its current batch now
    workers/<machine>.state   heartbeat/state written by the workers
    events.log          append-only audit trail
    retries.json        {"<sub>|<domain>|<id>": n} written by finalize

Legacy EvoCUA runs (done lines like ``rc=0 laptop 2026-.. vms=4``) are read tolerantly.
Nothing here ever writes to a run except make-queue / finalize / add_batches.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

DEFAULT_RUNS = os.environ.get("CUA22_RUNS") or os.path.join(os.path.expanduser("~"), "cua22", "runs")
MODEL_SUBPATH = os.path.join("pyautogui", "screenshot")
STALE_HEARTBEAT_S = 900

Task = Tuple[str, str]  # (domain, task_id)


# ------------------------------------------------------------------------------- small helpers
def now() -> float:
    return time.time()


def fmt_ts(t: Optional[float]) -> str:
    return "-" if not t else time.strftime("%m-%d %H:%M:%S", time.localtime(t))


def fmt_dur(s: Optional[float]) -> str:
    if s is None:
        return "-"
    s = int(s)
    if s < 0:
        s = 0
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


def read_text(path: str, default: str = "") -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return default


def read_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json_atomic(path: str, obj: Any) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def parse_kv(line: str) -> Dict[str, str]:
    """Tolerant parser for owner/done/state lines.

    "rc=0 machine=laptop vms=5" -> {...}; legacy "rc=0 laptop 2026-12-01_22:23:05 vms=5" -> machine=laptop,
    ts=...; legacy owner "laptop-2026-12-01_20:03:24 vms=5" / "server 2026-12-01_18:23:19".
    """
    out: Dict[str, str] = {}
    free: List[str] = []
    for tok in line.replace("\n", " ").split():
        if "=" in tok and not tok.startswith("="):
            k, v = tok.split("=", 1)
            out[k] = v
        else:
            free.append(tok)
    for tok in free:
        m = re.match(r"^(server|laptop[0-9]*|[a-z][a-z0-9_]*?)-(\d{4}-\d\d-\d\d_[\d:]+)$", tok)
        if m and "machine" not in out:
            out["machine"] = m.group(1)
            out.setdefault("ts", m.group(2))
        elif re.match(r"^\d{4}-\d\d-\d\d_[\d:]+$", tok):
            out.setdefault("ts", tok)
        elif re.match(r"^[a-z][a-z0-9_]*$", tok) and "machine" not in out:
            out["machine"] = tok
    return out


def ts_to_epoch(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    try:
        return time.mktime(time.strptime(ts, "%Y-%m-%d_%H:%M:%S"))
    except ValueError:
        return None


def task_key(sub: str, domain: str, tid: str) -> str:
    return f"{sub}|{domain}|{tid}"


# ------------------------------------------------------------------------------- run access
class Run:
    def __init__(self, name: str, runs_dir: Optional[str] = None):
        self.name = name
        self.runs_dir = runs_dir or DEFAULT_RUNS
        self.dir = os.path.join(self.runs_dir, name)

    def p(self, *parts: str) -> str:
        return os.path.join(self.dir, *parts)

    def exists(self) -> bool:
        return os.path.isdir(self.dir)

    @property
    def cfg(self) -> Dict[str, Any]:
        return read_json(self.p("run.json"), {}) or {}

    @property
    def preset(self) -> Optional[str]:
        p = read_text(self.p("ctl", "preset")).strip()
        return p or self.cfg.get("preset") or None

    def batches(self) -> List[str]:
        return sorted(os.path.basename(f)[:-5] for f in glob.glob(self.p("queue", "*.json"))
                      if not f.endswith(".opts.json"))

    def batch_tasks(self, b: str) -> List[Task]:
        meta = read_json(self.p("queue", f"{b}.json"), {}) or {}
        return [(d, i) for d, ids in meta.items() for i in ids]

    def batch_opts(self, b: str) -> Dict[str, Any]:
        return read_json(self.p("queue", f"{b}.opts.json"), {}) or {}

    def batch_sub(self, b: str) -> str:
        return str(self.batch_opts(b).get("result_subdir", "") or "")

    def batch_model(self, b: str) -> Optional[str]:
        return self.batch_opts(b).get("model") or self.preset

    def model_dirs(self, sub: str = "") -> List[str]:
        base = self.p("results", sub, MODEL_SUBPATH) if sub else self.p("results", MODEL_SUBPATH)
        try:
            return sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
        except OSError:
            return []

    def task_dir(self, sub: str, domain: str, tid: str, preset: Optional[str] = None) -> Optional[str]:
        base = self.p("results", sub) if sub else self.p("results")
        cands = [preset] if preset else []
        cands += [m for m in self.model_dirs(sub) if m not in cands]
        for m in cands:
            d = os.path.join(base, MODEL_SUBPATH, m, domain, tid)
            if os.path.isdir(d):
                return d
        return None

    def result_of(self, sub: str, domain: str, tid: str, preset: Optional[str] = None
                  ) -> Optional[Tuple[Optional[float], float]]:
        """(score or None if unparsable, mtime of result.txt) if the task has a result.txt, else None."""
        base = self.p("results", sub) if sub else self.p("results")
        cands = [preset] if preset else []
        cands += [m for m in self.model_dirs(sub) if m not in cands]
        for m in cands:
            f = os.path.join(base, MODEL_SUBPATH, m, domain, tid, "result.txt")
            try:
                st = os.stat(f)
            except OSError:
                continue
            try:
                score: Optional[float] = float(read_text(f).strip())
            except ValueError:
                score = None
            return score, st.st_mtime
        return None

    def read_done(self, b: str) -> Optional[Dict[str, str]]:
        f = self.p("done", b)
        if not os.path.isfile(f):
            return None
        d = parse_kv(read_text(f))
        d["_mtime"] = str(os.stat(f).st_mtime)
        return d

    def read_owner(self, b: str) -> Optional[Dict[str, str]]:
        d = self.p("claims", b)
        if not os.path.isdir(d):
            return None
        o = parse_kv(read_text(os.path.join(d, "owner")))
        try:
            o["_claim_mtime"] = str(os.stat(d).st_mtime)
        except OSError:
            pass
        hb = os.path.join(d, "heartbeat")
        try:
            o["_heartbeat"] = str(os.stat(hb).st_mtime)
        except OSError:
            pass
        return o

    def retries(self) -> Dict[str, int]:
        return read_json(self.p("retries.json"), {}) or {}


# ------------------------------------------------------------------------------- make-queue
def load_meta(path: str) -> Dict[str, List[str]]:
    meta = read_json(path)
    if not isinstance(meta, dict) or not all(isinstance(v, list) for v in meta.values()):
        raise SystemExit(f"{path}: expected OSWorld meta format {{domain: [task ids]}}")
    return meta


def flat_tasks(meta: Dict[str, List[str]]) -> List[Task]:
    out: List[Task] = []
    seen = set()
    for d, ids in meta.items():
        for i in ids:
            if (d, i) in seen:
                raise SystemExit(f"duplicate task {d}/{i} in meta")
            seen.add((d, i))
            out.append((d, i))
    return out


def chunk(tasks: List[Task], size: int) -> List[List[Task]]:
    return [tasks[i:i + size] for i in range(0, len(tasks), size)]


def as_meta(tasks: Iterable[Task]) -> Dict[str, List[str]]:
    m: Dict[str, List[str]] = {}
    for d, i in tasks:
        m.setdefault(d, []).append(i)
    return m


def plan_batches(tasks: List[Task], batch_size: int, shuffle: Optional[int], taper: bool) -> List[List[Task]]:
    tasks = list(tasks)
    if shuffle is not None:
        tasks.sort()
        random.Random(shuffle).shuffle(tasks)
    if not taper or len(tasks) <= 2 * batch_size:
        return chunk(tasks, batch_size)
    tail_n = 2 * batch_size
    head, tail = tasks[:-tail_n], tasks[-tail_n:]
    small = max(1, -(-batch_size // 3))
    return chunk(head, batch_size) + chunk(tail, small)


def write_batches(run: Run, plans: List[List[Task]], prefix: str, width: int, opts: Optional[Dict[str, Any]] = None,
                  start: int = 0) -> List[str]:
    names = []
    for n, plan in enumerate(plans, start=start):
        b = f"{prefix}{n:0{width}d}"
        write_json_atomic(run.p("queue", f"{b}.json"), as_meta(plan))
        if opts:
            write_json_atomic(run.p("queue", f"{b}.opts.json"), opts)
        names.append(b)
    return names


def ensure_run_dirs(run: Run) -> None:
    for sub in ("queue", "claims", "done", "results", "logs", "ctl", "workers"):
        os.makedirs(run.p(sub), exist_ok=True)


def add_batches(run: Run, tasks: List[Task], batch_size: int, prefix: str, opts: Optional[Dict[str, Any]] = None,
                shuffle: Optional[int] = None, taper: bool = False, width: int = 3) -> List[str]:
    """Append batches to an existing run (used by finalize and by the rollout service).

    Batch files are written to queue/ last so a worker never sees a half-written batch (os.replace is atomic).
    """
    ensure_run_dirs(run)
    return write_batches(run, plan_batches(tasks, batch_size, shuffle, taper), prefix, width, opts)


def cmd_make_queue(a: argparse.Namespace) -> int:
    run = Run(a.run, a.runs)
    if os.path.isdir(run.p("queue")) and glob.glob(run.p("queue", "*.json")) and not a.force:
        print(f"ERROR: {run.dir}/queue already has batches (use --force to wipe queue/claims/done, results stay)",
              file=sys.stderr)
        return 2
    meta = load_meta(a.meta)
    tasks = flat_tasks(meta)
    if not tasks:
        print("ERROR: empty task list", file=sys.stderr)
        return 2
    if a.batch_size < 1:
        print("ERROR: batch_size must be >= 1", file=sys.stderr)
        return 2
    if a.force:
        for sub in ("queue", "claims", "done"):
            for f in glob.glob(run.p(sub, "*")):
                if os.path.isdir(f):
                    for g in glob.glob(os.path.join(f, "*")):
                        os.remove(g)
                    os.rmdir(f)
                else:
                    os.remove(f)
    ensure_run_dirs(run)
    shuffle = None if str(a.shuffle).lower() == "none" else int(a.shuffle)
    all_names: List[str] = []
    n_batches_by_sample: List[int] = []
    k = max(1, a.samples)
    plans = plan_batches(tasks, a.batch_size, shuffle, a.taper)
    width = max(3, len(str(len(plans) * k)))
    counter = 0
    for s in range(k):
        sub = f"s{s}" if k > 1 else ""
        opts = {"result_subdir": sub} if sub else None
        # same task order for every sample so the sample-s batches line up across machines
        names = write_batches(run, plans, "b", width, opts, start=counter)
        counter += len(plans)
        all_names += names
        n_batches_by_sample.append(len(names))
    if not os.path.exists(run.p("meta.json")):
        write_json_atomic(run.p("meta.json"), meta)
    cfg = {"run": a.run, "created": time.strftime("%F_%T"), "meta_source": os.path.abspath(a.meta),
           "n_tasks": len(tasks), "samples": k, "batch_size": a.batch_size, "n_batches": len(all_names),
           "shuffle": a.shuffle, "taper": bool(a.taper), "preset": a.preset or None}
    old = run.cfg
    if old.get("preset") and not a.preset:
        cfg["preset"] = old["preset"]
    write_json_atomic(run.p("run.json"), cfg)
    if a.preset:
        with open(run.p("ctl", "preset"), "w", encoding="utf-8") as f:
            f.write(a.preset + "\n")
    if a.task_config_dir:
        with open(run.p("ctl", "task_config_dir"), "w", encoding="utf-8") as f:
            f.write(os.path.abspath(a.task_config_dir) + "\n")
    with open(run.p("events.log"), "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%F_%T')} orch make-queue run={a.run} tasks={len(tasks)} samples={k} "
                f"batches={len(all_names)} batch_size={a.batch_size}\n")
    sizes = sorted({len(p) for p in plans})
    print(f"run {a.run}: {len(tasks)} tasks x {k} sample(s) -> {len(all_names)} batches "
          f"(batch sizes {sizes}) in {run.dir}/queue")
    return 0


# ------------------------------------------------------------------------------- filter-batch (worker helper)
def cmd_filter_batch(a: argparse.Namespace) -> int:
    """Write the not-yet-finished part of a batch. Reads finished result.txt paths (one per line, as printed by
    `find . -name result.txt` in results/) from --finished (file, or '-' for stdin).

    stdout: "todo=N finished=M total=T"; exit code 10 when nothing is left to run.
    """
    batch = read_json(a.batch, {}) or {}
    raw = sys.stdin.read() if a.finished == "-" else read_text(a.finished)
    sub = (a.sub or "").strip("/")
    want_prefix = ("./" + sub + "/" if sub else "./") + MODEL_SUBPATH + "/" + a.preset + "/"
    done = set()
    for line in raw.splitlines():
        line = line.strip()
        if not line.endswith("/result.txt"):
            continue
        if not line.startswith("./"):
            line = "./" + line
        if not line.startswith(want_prefix):
            continue
        rest = line[len(want_prefix):-len("/result.txt")].split("/")
        if len(rest) == 2:
            done.add((rest[0], rest[1]))
    todo: Dict[str, List[str]] = {}
    total = fin = 0
    for d, ids in batch.items():
        for i in ids:
            total += 1
            if (d, i) in done:
                fin += 1
            else:
                todo.setdefault(d, []).append(i)
    write_json_atomic(a.out, todo)
    print(f"todo={total - fin} finished={fin} total={total}")
    return 10 if total - fin == 0 else 0


def cmd_opt_get(a: argparse.Namespace) -> int:
    o = read_json(a.file, {}) or {}
    v = o.get(a.key, a.default)
    if isinstance(v, list):
        print("\n".join(str(x) for x in v))
    elif v is not None:
        print(v)
    return 0


def cmd_count_done(a: argparse.Namespace) -> int:
    """count tasks of a batch json that have a result.txt under results_root[/sub]/pyautogui/screenshot/<preset>."""
    batch = read_json(a.batch, {}) or {}
    base = os.path.join(a.results, a.sub) if a.sub else a.results
    tot = fin = 0
    for d, ids in batch.items():
        for i in ids:
            tot += 1
            if os.path.isfile(os.path.join(base, MODEL_SUBPATH, a.preset, d, i, "result.txt")):
                fin += 1
    print(f"finished={fin} total={tot}")
    return 0


# ------------------------------------------------------------------------------- status
def collect(run: Run) -> Dict[str, Any]:
    t_now = now()
    cfg = run.cfg
    preset = run.preset
    batches = run.batches()
    meta = read_json(run.p("meta.json"), None)
    info: Dict[str, Any] = {"run": run.name, "preset": preset, "now": t_now, "cfg": cfg}
    rows = []
    tasks_all: Dict[str, Dict[str, Any]] = {}
    for b in batches:
        sub = run.batch_sub(b)
        bmodel = run.batch_model(b)
        tasks = run.batch_tasks(b)
        owner = run.read_owner(b)
        done = run.read_done(b)
        fin = 0
        scores = []
        for d, i in tasks:
            key = task_key(sub, d, i)
            r = run.result_of(sub, d, i, bmodel)
            t = tasks_all.setdefault(key, {"sub": sub, "domain": d, "id": i, "batch": b, "machine": None,
                                           "result": None, "mtime": None})
            t["batch"] = b  # last batch wins (retry batches come later)
            if owner:
                t["machine"] = owner.get("machine")
            if r is not None:
                fin += 1
                t["result"] = r[0] if r[0] is not None else 0.0
                t["mtime"] = r[1]
                scores.append(t["result"])
        state = "queued"
        hb_age = None
        any_age = None
        if done:
            state = "done"
        elif owner:
            hb = owner.get("_heartbeat")          # legacy (pre-orchestrate) claims have no heartbeat file: never "stale"
            hb_age = t_now - float(hb) if hb else None
            any_age = t_now - float(hb or owner.get("_claim_mtime") or t_now)
            state = "stale" if (hb_age is not None and hb_age > STALE_HEARTBEAT_S) else "running"
        rows.append({"batch": b, "state": state, "sub": sub, "tasks": len(tasks), "finished": fin,
                     "machine": (done or {}).get("machine") or (owner or {}).get("machine"),
                     "vms": (done or {}).get("vms") or (owner or {}).get("vms"), "owner": owner, "done": done,
                     "hb_age": hb_age, "any_age": any_age, "mean_score": (sum(scores) / len(scores)) if scores else None})
    info["batches"] = rows
    info["tasks"] = tasks_all
    # tasks expected from meta that no batch contains (should not happen)
    info["meta_tasks"] = sum(len(v) for v in meta.values()) if isinstance(meta, dict) else None
    # worker states
    workers = {}
    for f in glob.glob(run.p("workers", "*.state")):
        m = os.path.basename(f)[:-6]
        st = parse_kv(read_text(f))
        try:
            st["_age"] = str(t_now - os.stat(f).st_mtime)
        except OSError:
            pass
        workers[m] = st
    info["workers"] = workers
    ctl = {}
    for f in glob.glob(run.p("ctl", "*")):
        if os.path.isfile(f):
            ctl[os.path.basename(f)] = read_text(f).strip()
    info["ctl"] = ctl
    return info


def rate_per_hour(mtimes: List[float], t_now: float, window_s: float, t_start: Optional[float]) -> Optional[float]:
    if not mtimes:
        return 0.0 if t_start else None
    lo = t_now - window_s
    n = sum(1 for m in mtimes if m >= lo)
    span = window_s
    if t_start and t_now - t_start < window_s:
        span = max(t_now - t_start, 60.0)
    return n / (span / 3600.0)


def cmd_status(a: argparse.Namespace) -> int:
    run = Run(a.run, a.runs)
    if not run.exists():
        print(f"ERROR: no such run dir {run.dir}", file=sys.stderr)
        return 2
    info = collect(run)
    if a.json:
        out = {k: v for k, v in info.items() if k != "tasks"}
        out["tasks_finished"] = sum(1 for t in info["tasks"].values() if t["mtime"])
        print(json.dumps(out, indent=1, default=str))
        return 0
    t_now = info["now"]
    tasks = list(info["tasks"].values())
    n_tasks = len(tasks)
    fin = [t for t in tasks if t["mtime"]]
    scores = [t["result"] for t in fin]
    rows = info["batches"]
    cfg = info["cfg"]
    claims = [r for r in rows if r["owner"]]
    starts = [float(r["owner"]["_claim_mtime"]) for r in claims if r["owner"].get("_claim_mtime")]
    t_start = min(starts) if starts else None
    mt = sorted(t["mtime"] for t in fin)
    r60 = rate_per_hour(mt, t_now, 3600, t_start)
    r180 = rate_per_hour(mt, t_now, 3 * 3600, t_start)
    r_all = (len(mt) / ((t_now - t_start) / 3600.0)) if (t_start and mt and t_now - t_start > 300) else None
    remaining = n_tasks - len(fin)
    best = r60 if r60 else (r180 if r180 else r_all)
    eta = (remaining / best * 3600.0) if best and best > 0 else None

    print(f"run {a.run}  preset={info['preset'] or '?'}  tasks={n_tasks}"
          f"  batches={len(rows)} (size {cfg.get('batch_size', '?')}, samples {cfg.get('samples', 1)})")
    mean = (sum(scores) / len(scores)) if scores else None
    print(f"progress: {len(fin)}/{n_tasks} done ({100.0 * len(fin) / max(n_tasks, 1):.1f}%), "
          f"mean score {('%.3f' % mean) if mean is not None else '-'} (n={len(scores)})"
          f"   remaining {remaining}")
    states = {}
    for r in rows:
        states[r["state"]] = states.get(r["state"], 0) + 1
    print("batches: " + ", ".join(f"{states.get(s, 0)} {s}" for s in ("done", "running", "stale", "queued")))
    print(f"rate: {_f(r60)} tasks/h (last 60m)  {_f(r180)} (last 3h)  {_f(r_all)} (since first claim)   "
          f"ETA {fmt_dur(eta)}")
    # machines
    print()
    print(f"{'machine':8} {'worker':10} {'vms':>4} {'ctl':>6} {'batch':>6} {'in-batch':>9} {'age':>6}   "
          f"{'done':>5} {'t/h 60m':>8} {'avg vms':>8} {'min/task/vm':>11}")
    machines = sorted(set(list(info["workers"].keys()) + [t["machine"] for t in tasks if t["machine"]] +
                          [r["machine"] for r in rows if r["machine"]]))
    for m in machines:
        w = info["workers"].get(m, {})
        age = float(w["_age"]) if "_age" in w else None
        phase = w.get("phase", "-")
        if age is not None and age > 180 and phase not in ("exited", "-"):
            phase += "?"
        ctlv = info["ctl"].get(f"{m}_vms", "-")
        cur = next((r for r in rows if r["state"] in ("running", "stale") and r["machine"] == m), None)
        inb = f"{cur['finished']}/{cur['tasks']}" if cur else "-"
        mt_m = sorted(t["mtime"] for t in fin if t["machine"] == m)
        done_m = len(mt_m)
        r60m = rate_per_hour(mt_m, t_now, 3600, t_start)
        dones = [r for r in rows if r["state"] == "done" and r["machine"] == m and r["done"]]
        wv = ws = tt = 0.0
        for r in dones:
            try:
                v = float(r["done"].get("vms", 0))
                s = float(r["done"].get("secs", 0))
                n = float(r["done"].get("finished", r["tasks"]))
            except ValueError:
                continue
            if s > 0 and v > 0:
                wv += v * s
                ws += s
                tt += n
        avg_vms = (wv / ws) if ws else None
        mpt = (wv / 60.0 / tt) if tt else None  # VM-minutes per finished task
        print(f"{m:8} {phase:10} {w.get('vms', '-'):>4} {ctlv:>6} {w.get('batch', '-'):>6} {inb:>9} "
              f"{fmt_dur(age):>6}   {done_m:>5} {_f(r60m):>8} {_f(avg_vms):>8} {_f(mpt):>11}")
    if not machines:
        print("(no worker has claimed anything yet)")
    # batches table
    print()
    show = [r for r in rows if r["state"] in ("running", "stale")]
    recent_done = sorted([r for r in rows if r["state"] == "done"],
                         key=lambda r: float(r["done"].get("_mtime", 0)))[-a.recent:]
    nq = [r for r in rows if r["state"] == "queued"]
    print(f"{'batch':8} {'state':8} {'machine':8} {'vms':>4} {'tasks':>9} {'time':>8} {'rc':>3}  note")
    for r in recent_done + show:
        d = r["done"] or {}
        note = ""
        if r["state"] == "stale":
            note = f"no heartbeat for {fmt_dur(r['hb_age'])} (worker dead? finalize --release-stale)"
        if d.get("missing") not in (None, "0"):
            note = f"missing={d.get('missing')} (finalize will re-run)"
        if d.get("status") and d.get("status") != "ok":
            note = (note + " " + d["status"]).strip()
        secs = d.get("secs")
        if r["state"] == "running" and r["owner"] and r["owner"].get("_claim_mtime"):
            secs = t_now - float(r["owner"]["_claim_mtime"])
        print(f"{r['batch']:8} {r['state']:8} {str(r['machine'] or '-'):8} {str(r['vms'] or '-'):>4} "
              f"{str(r['finished']) + '/' + str(r['tasks']):>9} {fmt_dur(float(secs)) if secs else '-':>8} "
              f"{d.get('rc', '-'):>3}  {note}")
    if nq:
        print(f"... {len(nq)} queued: {nq[0]['batch']}..{nq[-1]['batch']}")
    # domains
    if a.domains:
        by: Dict[str, List[float]] = {}
        tot: Dict[str, int] = {}
        for t in tasks:
            tot[t["domain"]] = tot.get(t["domain"], 0) + 1
            if t["mtime"]:
                by.setdefault(t["domain"], []).append(t["result"])
        print()
        for d in sorted(tot):
            sc = by.get(d, [])
            print(f"  {d:22} {len(sc):>4}/{tot[d]:<4} mean {(sum(sc) / len(sc)) if sc else float('nan'):.3f}")
    ctl = info["ctl"]
    extra = {k: v for k, v in ctl.items() if k not in ("preset",) and not k.endswith("_vms")}
    if extra:
        print("\nctl: " + ", ".join(f"{k}={v}" for k, v in sorted(extra.items())))
    return 0


def _f(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.1f}"


# ------------------------------------------------------------------------------- finalize
def cmd_finalize(a: argparse.Namespace) -> int:
    """Re-queue every task that has no result.txt.

    * batches that are `done` but still miss tasks, and queued batches that were never claimed are covered by
      new retry batches `r<round>_NNN` (the original names stay for the audit trail);
    * with --release-stale, claims whose worker stopped heart-beating (> SECS) are released so the ORIGINAL batch
      is picked up again (workers only run its still-unfinished tasks);
    * claims that are alive (recent heartbeat) are left alone and their tasks are not duplicated;
    * a task that has already been re-queued --max-retries times is reported and left out.
    """
    run = Run(a.run, a.runs)
    if not run.exists():
        print(f"ERROR: no such run {run.dir}", file=sys.stderr)
        return 2
    info = collect(run)
    t_now = info["now"]
    rows = info["batches"]
    released = []
    if a.release_stale is not None:
        for r in rows:
            if r["state"] == "running" or r["state"] == "stale":
                age = r["any_age"]            # heartbeat, else claim time (legacy claims)
                if age is not None and age > a.release_stale:
                    released.append(r["batch"])
                    if not a.dry_run:
                        c = run.p("claims", r["batch"])
                        for g in glob.glob(os.path.join(c, "*")):
                            os.remove(g)
                        os.rmdir(c)
                        _event(run, f"finalize released stale claim {r['batch']} (no heartbeat {int(age)}s)")
    # tasks covered by live/queued batches: running (not released) or queued (never claimed) batches
    covered = set()
    for r in rows:
        if r["batch"] in released:
            continue
        if r["state"] in ("running", "stale", "queued"):
            for d, i in run.batch_tasks(r["batch"]):
                covered.add(task_key(r["sub"], d, i))
    retries = run.retries()
    missing: List[Tuple[str, str, str]] = []
    capped: List[Tuple[str, str, str, int]] = []
    seen = set()
    for key, t in info["tasks"].items():
        if t["mtime"] or key in covered or key in seen:
            continue
        seen.add(key)
        n = int(retries.get(key, 0))
        if n >= a.max_retries:
            capped.append((t["sub"], t["domain"], t["id"], n))
            continue
        missing.append((t["sub"], t["domain"], t["id"]))
    print(f"run {a.run}: {len(info['tasks'])} tasks, {sum(1 for t in info['tasks'].values() if t['mtime'])} finished, "
          f"{len(missing)} to re-queue, {len(capped)} over the retry cap ({a.max_retries}), "
          f"{len(covered)} already covered by queued/running batches, {len(released)} stale claim(s) released")
    for s, d, i, n in capped:
        print(f"  GIVING UP (retried {n}x): {d}/{i}" + (f" [{s}]" if s else ""))
    if not missing:
        return 0 if not capped else 3
    # keep the opts of the batch each task came from (result_subdir, model, extra_args)
    groups: Dict[str, Tuple[Dict[str, Any], List[Task]]] = {}
    for s, d, i in missing:
        t = info["tasks"][task_key(s, d, i)]
        opts = run.batch_opts(t["batch"]) if t.get("batch") else ({"result_subdir": s} if s else {})
        groups.setdefault(json.dumps(opts, sort_keys=True), (opts, []))[1].append((d, i))
    rnd = 1 + max([0] + [int(m.group(1)) for m in (re.match(r"^r(\d+)_", b) for b in run.batches()) if m])
    names: List[str] = []
    for gi, (key, (opts, ts)) in enumerate(sorted(groups.items())):
        if a.dry_run:
            print(f"  [dry-run] would queue {len(ts)} task(s)" + (f" [{opts.get('result_subdir')}]" if opts.get("result_subdir") else "")
                  + ": " + ", ".join(f"{d}/{i}" for d, i in ts[:6]) + (" ..." if len(ts) > 6 else ""))
            continue
        tag = (opts.get("result_subdir", "") or "").replace("/", "-")
        prefix = f"r{rnd}_{tag + '_' if tag else ''}"
        names += add_batches(run, ts, a.batch_size, prefix, opts or None, shuffle=None, width=3)
    if not a.dry_run:
        for s, d, i in missing:
            k = task_key(s, d, i)
            retries[k] = int(retries.get(k, 0)) + 1
        write_json_atomic(run.p("retries.json"), retries)
        _event(run, f"finalize round {rnd}: queued {len(missing)} task(s) in {len(names)} batch(es): "
                    f"{names[0]}..{names[-1]}")
        print(f"queued {len(missing)} task(s) as {len(names)} batch(es): {names[0]}..{names[-1]}")
        print("start (or let the running) workers pick them up: worker_server.sh / worker_laptop.sh "
              f"{a.run} {run.preset or '<preset>'}")
    return 0


def _event(run: Run, msg: str) -> None:
    try:
        with open(run.p("events.log"), "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%F_%T')} orch {msg}\n")
    except OSError:
        pass


# ------------------------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="orch.py")
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("make-queue")
    p.add_argument("run")
    p.add_argument("meta")
    p.add_argument("batch_size", type=int)
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--shuffle", default="0", help="seed for a deterministic shuffle, or 'none'")
    p.add_argument("--taper", action="store_true", help="last 2*batch_size tasks go into batches of ~batch_size/3")
    p.add_argument("--samples", type=int, default=1, help="K samples per task -> results/s0..s{K-1}")
    p.add_argument("--preset", default=None, help="bind the preset now (otherwise the first worker binds it)")
    p.add_argument("--task-config-dir", default=None,
                   help="server path of a task-config tree (examples/<domain>/<id>.json) for generated tasks; remote hosts get a synced copy")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_make_queue)

    p = sp.add_parser("status")
    p.add_argument("run")
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--json", action="store_true")
    p.add_argument("--domains", action="store_true")
    p.add_argument("--recent", type=int, default=5)
    p.set_defaults(fn=cmd_status)

    p = sp.add_parser("finalize")
    p.add_argument("run")
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--release-stale", type=int, default=None, metavar="SECS")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_finalize)

    p = sp.add_parser("filter-batch")
    p.add_argument("--batch", required=True)
    p.add_argument("--finished", required=True, help="file of `find . -name result.txt` output, or - for stdin")
    p.add_argument("--preset", required=True)
    p.add_argument("--sub", default="")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_filter_batch)

    p = sp.add_parser("opt-get")
    p.add_argument("file")
    p.add_argument("key")
    p.add_argument("--default", default=None)
    p.set_defaults(fn=cmd_opt_get)

    p = sp.add_parser("count-done")
    p.add_argument("--batch", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--preset", required=True)
    p.add_argument("--sub", default="")
    p.set_defaults(fn=cmd_count_done)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
