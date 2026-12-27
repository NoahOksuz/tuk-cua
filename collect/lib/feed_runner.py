#!/usr/bin/env python3
"""cua22 feed runner (rolling claims, 2026-12-05). Runs ON THE BOX in place of scripts/python/run_multienv_holo.py.

run_cua22_agent.sh execs "${RUNNER_PY:-scripts/python/run_multienv_holo.py}" for the holo / qwen35 presets; the rolling
worker (lib/worker_rolling.sh) sets RUNNER_PY to this file. It loads the real runner module ($CUA22_FEED_TARGET, default
scripts/python/run_multienv_holo.py, relative to the OSWorld dir that run_cua22_agent.sh cd's into) and changes exactly
two things before calling its main() with the unchanged argv:

  * test(): the env processes (the module's own run_env_tasks, unchanged) take their tasks from a per-batch FEED dir on
    the box instead of an in-memory queue. Several runners of the same batch (started as VM slots free up) share one
    feed; every task is handed out once (atomic mkdir taken/<i>). Each env process exits when the feed is empty (as with
    the in-memory queue), so its container goes away and the worker can give the slot to the next runner.
  * lrs.get_unfinished(): no longer empties the dirs of unfinished tasks at start-up (another runner on this box may be
    writing into them right now). The same clean-up is done per task when the feed hands it out (= when it is re-run).

The parent also writes $CUA22_RSTATE_DIR/envs ("<live env processes> <epoch>", every 5 s) and feed.started, which the
worker reads to count VM slots. Without CUA22_FEED_DIR this file just runs the target runner unchanged.
"""
import importlib
import json
import os
import queue
import shutil
import sys
import time

FEED = os.environ.get("CUA22_FEED_DIR", "")
SD = os.environ.get("CUA22_RSTATE_DIR", "")
RID = os.environ.get("CUA22_RUNNER_ID", "r?")
TARGET = os.environ.get("CUA22_FEED_TARGET", "scripts/python/run_multienv_holo.py")
ENV_RESTARTS_PER_SLOT = int(os.environ.get("CUA22_FEED_RESTARTS", "3"))
TICK = float(os.environ.get("CUA22_FEED_TICK", "5"))


def _write_atomic(path, text):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _empty_dir(path):
    """What get_unfinished does to an unfinished task dir: remove its contents, keep the dir."""
    if not os.path.isdir(path):
        return
    for name in os.listdir(path):
        fp = os.path.join(path, name)
        if os.path.isdir(fp) and not os.path.islink(fp):
            shutil.rmtree(fp, ignore_errors=True)
        else:
            try:
                os.remove(fp)
            except OSError:
                pass


class FeedQueue:
    """Duck-types the multiprocessing queue that run_env_tasks reads (get(timeout) raising when empty, empty())."""

    def __init__(self, feed, model_dir, rid):
        self.feed = feed
        self.model_dir = model_dir
        self.rid = rid
        with open(os.path.join(feed, "tasks.json")) as f:
            self.tasks = [tuple(t) for t in json.load(f)]
        os.makedirs(os.path.join(feed, "taken"), exist_ok=True)
        self.i = 0

    def _finished(self, d, e):
        return os.path.isfile(os.path.join(self.model_dir, d, e, "result.txt"))

    def get(self, block=True, timeout=None):  # noqa: ARG002 - same signature as queue.Queue.get
        if os.path.exists(os.path.join(self.feed, "closed")):
            raise queue.Empty
        while self.i < len(self.tasks):
            i = self.i
            self.i += 1
            d, e = self.tasks[i]
            slot = os.path.join(self.feed, "taken", str(i))
            try:
                os.mkdir(slot)
            except FileExistsError:
                continue
            with open(os.path.join(slot, "by"), "w") as f:
                f.write(f"{self.rid} {os.getpid()} {int(time.time())} {d} {e}\n")
            if self._finished(d, e):          # finished meanwhile (pulled back / another attempt): nothing to do
                open(os.path.join(slot, "skipped"), "w").close()
                continue
            _empty_dir(os.path.join(self.model_dir, d, e))
            return d, e
        raise queue.Empty

    def left(self):
        try:
            return max(0, len(self.tasks) - len(os.listdir(os.path.join(self.feed, "taken"))))
        except OSError:
            return 0

    def empty(self):
        return self.left() == 0


def _nondestructive_get_unfinished(action_space, use_model, observation_type, result_dir, total_file_json):
    base = os.path.join(result_dir, action_space, observation_type, use_model)
    out = {}
    for d, ids in total_file_json.items():
        left = [e for e in ids if not os.path.isfile(os.path.join(base, d, e, "result.txt"))]
        if left:
            out[d] = left
    return out


def _envs(n):
    if SD:
        try:
            _write_atomic(os.path.join(SD, "envs"), f"{n} {int(time.time())}\n")
        except OSError:
            pass


def make_feed_test(mod):
    def feed_test(args, _test_all_meta):
        from multiprocessing import Manager, Process
        log = mod.logger
        model_dir = os.path.join(args.result_dir, args.action_space, args.observation_type, args.model)
        fq = FeedQueue(FEED, model_dir, RID)
        log.info("cua22 feed runner %s: %d task(s) in the batch feed, %d not handed out yet, %d env(s)",
                 RID, len(fq.tasks), fq.left(), args.num_envs)
        with Manager() as manager:
            shared_scores = manager.list()
            procs = []
            mod.processes = procs                 # the module's SIGTERM handler terminates these
            for i in range(args.num_envs):
                p = Process(target=mod.run_env_tasks, args=(fq, args, shared_scores), name=f"EnvProcess-{i + 1}")
                p.daemon = True
                p.start()
                procs.append(p)
            restarts = 0
            while True:
                alive = sum(1 for p in procs if p.is_alive())
                _envs(alive)
                left = fq.left()
                if left > 0 and restarts < ENV_RESTARTS_PER_SLOT * args.num_envs:
                    for idx, p in enumerate(procs):
                        if not p.is_alive() and fq.left() > 0:
                            log.warning("Process %s died with tasks left in the feed, restarting...", p.name)
                            np_ = Process(target=mod.run_env_tasks, args=(fq, args, shared_scores),
                                          name=f"EnvProcess-Restart-{idx + 1}")
                            np_.daemon = True
                            np_.start()
                            procs[idx] = np_
                            restarts += 1
                    alive = sum(1 for p in procs if p.is_alive())
                if alive == 0:
                    break
                time.sleep(TICK)
            for p in procs:
                p.join()
            _envs(0)
            scores = list(shared_scores)
        log.info("Average score: %s", sum(scores) / len(scores) if scores else 0)
        if fq.left() > 0:
            log.error("cua22 feed runner %s: exiting with %d task(s) never handed out (env processes kept dying)",
                      RID, fq.left())
    return feed_test


def load_target(path):
    path = os.path.abspath(path)
    d, name = os.path.split(path)
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module(os.path.splitext(name)[0])


def main(argv):
    mod = load_target(TARGET)
    if FEED:
        for attr in ("run_env_tasks", "test", "main", "lrs"):
            if not hasattr(mod, attr):
                raise SystemExit(f"cua22 feed runner: {TARGET} has no '{attr}'; cannot run in feed mode")
        mod.test = make_feed_test(mod)
        mod.lrs.get_unfinished = _nondestructive_get_unfinished
        if SD:
            # (no envs file yet: until the env processes exist the worker counts this runner at its full size)
            _write_atomic(os.path.join(SD, "feed.started"), f"{RID} {os.getpid()} {int(time.time())} {TARGET}\n")
    mod.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
