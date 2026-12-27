"""Stand-in for OSWorld's scripts/python/run_multienv_holo.py with the same module structure (build_parser, run_env_tasks,
signal_handler, test, main, module globals processes / logger / lrs), installed on the fake box. Env processes create a
labelled fake container through $DOCKER, take tasks from the queue, write a task dir (agent_steps.jsonl first, result.txt
last) and remove the container when the queue is empty. Every event goes to $FAKE_EXEC_LOG ("<time> boot|rm|start|done|
WIPED ..."), so the tests can check: each task done once, VM concurrency, task dirs emptied under a running task.
Knobs: FAKE_TASK_SECS (1), FAKE_SLOW_IDS=a,b + FAKE_SLOW_SECS (5), FAKE_FAIL_TASKS=a,b, FAKE_CRASH=1 (raise at import)."""
import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from multiprocessing import Manager, Process, current_process

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
import lib_run_single_cua22 as lrs  # noqa: E402

if os.environ.get("FAKE_CRASH") == "1":
    raise RuntimeError("fake runner: crash at import")

processes = []
is_terminating = False
logger = logging.getLogger("desktopenv.experiment")
DOCKER = os.environ.get("DOCKER", "docker")


def xlog(*a):
    f = os.environ.get("FAKE_EXEC_LOG")
    if f:
        with open(f, "a") as fh:
            fh.write(f"{time.time():.3f} " + " ".join(str(x) for x in a) + "\n")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="holo")
    p.add_argument("--model", default="m")
    p.add_argument("--test_all_meta_path")
    p.add_argument("--result_dir")
    p.add_argument("--num_envs", type=int, default=1)
    p.add_argument("--action_space", default="pyautogui")
    p.add_argument("--observation_type", default="screenshot")
    p.add_argument("--domain", default="all")
    return p


def run_env_tasks(task_queue, args, shared_scores):
    labels = []
    for kv in os.environ.get("CUA22_CONTAINER_LABELS", "").split(","):
        if kv:
            labels += ["--label", kv]
    cid = subprocess.check_output([DOCKER, "run", "-d", *labels, "happysixd/osworld-docker"], text=True).strip()
    machine = os.environ.get("CUA22_CONTAINER_LABELS", "")
    xlog("boot", cid, os.getpid(), machine)
    slow = set(filter(None, os.environ.get("FAKE_SLOW_IDS", "").split(",")))
    fail = set(filter(None, os.environ.get("FAKE_FAIL_TASKS", "").split(",")))
    try:
        while True:
            try:
                domain, example_id = task_queue.get(timeout=1)
            except Exception:
                break
            d = os.path.join(args.result_dir, args.action_space, args.observation_type, args.model, domain, example_id)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "agent_steps.jsonl"), "a") as f:
                f.write(json.dumps({"step": 1, "pid": os.getpid()}) + "\n")
            xlog("start", domain, example_id, os.getpid(), os.environ.get("CUA22_RUNNER_ID", "-"))
            secs = float(os.environ.get("FAKE_SLOW_SECS", "5")) if example_id in slow else float(os.environ.get("FAKE_TASK_SECS", "1"))
            end = time.time() + secs
            while time.time() < end:
                time.sleep(0.1)
            if not os.path.exists(os.path.join(d, "agent_steps.jsonl")):
                xlog("WIPED", domain, example_id, os.getpid())
            if example_id in fail:
                continue
            with open(os.path.join(d, "summary.json"), "w") as f:
                json.dump({"task_id": example_id, "result": 1.0}, f)
            with open(os.path.join(d, "result.txt"), "w") as f:
                f.write("1.0\n")
            shared_scores.append(1.0)
            xlog("done", domain, example_id, os.getpid())
    finally:
        subprocess.call([DOCKER, "rm", "-f", "-v", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        xlog("rm", cid, os.getpid())


def signal_handler(signum, frame):
    global is_terminating
    if is_terminating:
        return
    is_terminating = True
    for p in processes:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:
            pass
    time.sleep(1)
    sys.exit(0)


def test(args, test_all_meta):
    global processes
    all_tasks = [(d, e) for d, exs in test_all_meta.items() for e in exs]
    with Manager() as manager:
        shared_scores = manager.list()
        task_queue = manager.Queue()
        for item in all_tasks:
            task_queue.put(item)
        processes = []
        for i in range(args.num_envs):
            p = Process(target=run_env_tasks, args=(task_queue, args, shared_scores), name=f"EnvProcess-{i + 1}")
            p.daemon = True
            p.start()
            processes.append(p)
        for p in processes:
            p.join()


def main(argv=None):
    args, _unknown = build_parser().parse_known_args(argv)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    with open(args.test_all_meta_path, encoding="utf-8") as f:
        test_all_meta = json.load(f)
    left = lrs.get_unfinished(args.action_space, args.model, args.observation_type, args.result_dir, test_all_meta)
    lrs.get_result(args.action_space, args.model, args.observation_type, args.result_dir)
    test(args, left)


if __name__ == "__main__":
    main()
