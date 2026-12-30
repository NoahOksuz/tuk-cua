"""cua22: run the Holo (Holo4 / Holo3.1) or the Qwen3.5 native agent on OSWorld.

Same process model, result layout and resume logic as run_multienv_evocua.py (incl. the
cua22 rmtree resume fix and --enable_proxy switch), so a Holo run can share the batch-queue
workers used for the EvoCUA-8B baseline.

    export OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=local
    python scripts/python/run_multienv_holo.py --agent holo --model holo4-27b \\
        --provider_name docker --headless --test_all_meta_path evaluation_examples/test_nogdrive.json \\
        --result_dir ./results_holo --num_envs 4
    python scripts/python/run_multienv_holo.py --agent qwen35 --model qwen3.5-4b ...

Results: <result_dir>/pyautogui/screenshot/<model>/<domain>/<example_id>/
  result.txt, traj.jsonl (EvoCUA-compatible), agent_steps.jsonl (exact requests + raw
  responses + parsed actions + usage), agent_request_static.json (tools, system prompt,
  sampling), step_*.png (every screenshot; requests reference them by file name), summary.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import signal
import sys
import time
from multiprocessing import Manager, Process, Queue, current_process
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import lib_run_single_cua22 as lrs  # noqa: E402

active_environments: List = []
processes: List[Process] = []
is_terminating = False
logger = logging.getLogger("desktopenv.experiment")

if os.path.exists(".env"):
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass


def _bool(s: str) -> bool:
    return str(s).lower() in ("1", "true", "yes", "on")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="cua22 OSWorld runner for Holo / Qwen3.5 agents")
    # environment (as run_multienv_evocua.py)
    p.add_argument("--path_to_vm", type=str, default=None)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--action_space", type=str, default="pyautogui")
    p.add_argument("--observation_type", choices=["screenshot"], default="screenshot")
    p.add_argument("--sleep_after_execution", type=float, default=5.0, help="EvoCUA run default: 5.0")
    p.add_argument("--settle_after_reset", type=float, default=60.0, help="EvoCUA loop: 60 s after reset")
    p.add_argument("--settle_before_eval", type=float, default=20.0, help="EvoCUA loop: 20 s before evaluate")
    p.add_argument("--enable_proxy", action="store_true")
    p.add_argument("--max_steps", type=int, default=50)
    p.add_argument("--test_config_base_dir", type=str, default="evaluation_examples")
    p.add_argument("--domain", type=str, default="all")
    p.add_argument("--test_all_meta_path", type=str, default="evaluation_examples/test_nogdrive.json")
    p.add_argument("--result_dir", type=str, default="./results")
    p.add_argument("--num_envs", type=int, default=1)
    p.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    p.add_argument("--region", type=str, default="us-east-1")
    p.add_argument("--provider_name", type=str, default="docker",
                   choices=["aws", "virtualbox", "vmware", "docker", "azure", "pyromind"])
    p.add_argument("--client_password", type=str, default="", help="VM password ('' -> provider default: 'password' for docker)")
    p.add_argument("--screen_width", type=int, default=1920)
    p.add_argument("--screen_height", type=int, default=1080)
    # model / agent
    p.add_argument("--agent", choices=["holo", "qwen35"], required=True)
    p.add_argument("--model", type=str, required=True, help="served model name (also the result sub-dir)")
    p.add_argument("--base_url", type=str, default=None, help="default: $OPENAI_BASE_URL")
    p.add_argument("--api_key", type=str, default=None, help="default: $OPENAI_API_KEY")
    p.add_argument("--temperature", type=float, default=None, help="holo: 0.8 (H docs); qwen35: 0.6")
    p.add_argument("--top_p", type=float, default=None, help="holo: 0.95; qwen35: 0.95")
    p.add_argument("--top_k", type=int, default=None, help="holo: 20; qwen35: 20 (-1 disables)")
    p.add_argument("--max_tokens", type=int, default=None, help="holo: 8192; qwen35: 16384")
    p.add_argument("--enable_thinking", type=_bool, default=True)
    p.add_argument("--final_step_policy", type=str, default="evocua_fail",
                   choices=["evocua_fail", "alert_then_fail", "alert_only", "none"],
                   help="evocua_fail = EvoCUA parity: a non-answer on the last allowed step becomes FAIL")
    p.add_argument("--api_retries", type=int, default=8)
    p.add_argument("--request_timeout", type=float, default=600.0)
    # holo
    p.add_argument("--system_prompt_variant", type=str, default="holo_gui", choices=["holo_gui", "minimal"])
    p.add_argument("--max_images", type=int, default=3, help="H: keep the last 3 screenshots")
    p.add_argument("--max_images_high", type=int, default=None,
                   help="hysteresis upper bound (e.g. 5 with --max_images 3) to avoid per-step vLLM prefix-cache busting; default None = evict every step")
    p.add_argument("--reasoning_effort", type=str, default=None, choices=[None, "low", "medium", "xhigh"],
                   help="Holo4 chat template kwarg; default (unset) = template default xhigh")
    p.add_argument("--enable_zoom", type=_bool, default=True)
    p.add_argument("--enable_plan", type=_bool, default=True)
    p.add_argument("--infeasible_rule", type=str, default="h_marker", choices=["h_marker", "h_marker_anywhere", "never"])
    p.add_argument("--malformed_retries", type=int, default=0,
                   help="resample a step that returned no tool call (H docs: 0, just keep looping)")
    p.add_argument("--gui_tool_result", type=str, default="")
    # qwen35 (defaults = OSWorld's Qwen scaffold, run_multienv_qwen.py)
    p.add_argument("--history_n", type=int, default=100)
    p.add_argument("--image_max", type=int, default=20)
    p.add_argument("--fold_size", type=int, default=10)
    p.add_argument("--coord", type=str, default="relative", choices=["relative", "absolute"])
    p.add_argument("--presence_penalty", type=float, default=None)
    p.add_argument("--history_reasoning", type=str, default="drop", choices=["drop", "keep"])
    return p


def vm_password(args) -> str:
    if args.client_password:
        return args.client_password
    return "osworld-public-evaluation" if args.provider_name == "aws" else "password"


def _pick(v, default):
    return default if v is None else v


def build_agent(args):
    if args.agent == "holo":
        from mm_agents.holo.agent import HoloAgent
        return HoloAgent(
            model=args.model, base_url=args.base_url, api_key=args.api_key,
            temperature=_pick(args.temperature, 0.8), top_p=_pick(args.top_p, 0.95),
            top_k=None if args.top_k == -1 else _pick(args.top_k, 20), max_tokens=_pick(args.max_tokens, 8192),
            enable_thinking=args.enable_thinking, reasoning_effort=args.reasoning_effort,
            max_images=args.max_images, max_images_high=args.max_images_high, max_steps=args.max_steps,
            system_prompt_variant=args.system_prompt_variant,
            password=vm_password(args), enable_zoom=args.enable_zoom, enable_plan=args.enable_plan,
            infeasible_rule=args.infeasible_rule, final_step_policy=args.final_step_policy,
            gui_tool_result=args.gui_tool_result, malformed_retries=args.malformed_retries,
            api_retries=args.api_retries, request_timeout=args.request_timeout)
    from mm_agents.qwen35.agent import Qwen35Agent
    if args.final_step_policy not in ("evocua_fail", "none"):
        raise SystemExit("qwen35 supports --final_step_policy evocua_fail or none")
    return Qwen35Agent(
        model=args.model, base_url=args.base_url, api_key=args.api_key,
        temperature=_pick(args.temperature, 0.6), top_p=_pick(args.top_p, 0.95),
        top_k=None if args.top_k == -1 else _pick(args.top_k, 20), max_tokens=_pick(args.max_tokens, 16384),
        presence_penalty=args.presence_penalty, enable_thinking=args.enable_thinking,
        history_reasoning=args.history_reasoning, final_step_policy=args.final_step_policy,
        coordinate_type=args.coord, history_n=args.history_n, image_max=args.image_max, fold_size=args.fold_size,
        action_space=args.action_space, observation_type=args.observation_type,
        api_retries=args.api_retries, request_timeout=args.request_timeout)


def setup_logging(args) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, args.log_level.upper()))
    os.makedirs("logs", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
    fmt = logging.Formatter("[%(asctime)s %(levelname)s %(module)s/%(lineno)d-%(processName)s] %(message)s")
    fh = logging.FileHandler(os.path.join("logs", f"normal-holo-{ts}.log"), encoding="utf-8")
    fh.setLevel(logging.INFO)
    dh = logging.FileHandler(os.path.join("logs", f"debug-holo-{ts}.log"), encoding="utf-8")
    dh.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(getattr(logging, args.log_level.upper()))
    sh.addFilter(logging.Filter("desktopenv"))
    for h in (fh, dh, sh):
        h.setFormatter(fmt)
        root.addHandler(h)


def distribute_tasks(test_all_meta: Dict[str, List[str]]) -> List[tuple]:
    return [(d, e) for d, exs in test_all_meta.items() for e in exs]


def _uses_cua22_metric(example: Dict) -> bool:
    funcs = (example.get("evaluator") or {}).get("func")
    funcs = funcs if isinstance(funcs, list) else [funcs]
    return any(isinstance(f, str) and f.startswith("cua22_") for f in funcs)


def register_ext_metrics() -> bool:
    """cua22 generated tasks: attach cua22_* metrics (build/tasks/cua22tasks/metrics_ext.py) to OSWorld's
    metrics module. Path: $CUA22_TASKS_PKG or ~/cua22/build/tasks. Returns False if unavailable."""
    path = os.path.expanduser(os.environ.get("CUA22_TASKS_PKG", "~/cua22/build/tasks"))
    if not os.path.isdir(os.path.join(path, "cua22tasks")):
        return False
    if path not in sys.path:
        sys.path.append(path)
    try:
        from cua22tasks import metrics_ext
        metrics_ext.register()
        return True
    except Exception as e:  # noqa: BLE001
        logger.error("cua22 ext metrics: register() failed: %s", e)
        return False


def run_env_tasks(task_queue: Queue, args, shared_scores) -> None:
    from desktop_env.desktop_env import DesktopEnv
    env = None
    ext_ok = register_ext_metrics()
    try:
        screen_size = (args.screen_width, args.screen_height)
        snapshot_name = "init_state"
        if args.provider_name == "aws":
            from desktop_env.providers.aws.manager import IMAGE_ID_MAP
            snapshot_name = IMAGE_ID_MAP[args.region].get(screen_size, IMAGE_ID_MAP[args.region].get((1920, 1080)))
        env = DesktopEnv(path_to_vm=args.path_to_vm, action_space=args.action_space, provider_name=args.provider_name,
                         region=args.region, snapshot_name=snapshot_name, screen_size=screen_size,
                         headless=args.headless, os_type="Ubuntu", require_a11y_tree=False,
                         enable_proxy=args.enable_proxy, client_password=args.client_password)
        logger.info("Process %s started.", current_process().name)
        while True:
            try:
                domain, example_id = task_queue.get(timeout=5)
            except Exception:
                break
            example_result_dir = os.path.join(args.result_dir, args.action_space, args.observation_type,
                                              args.model, domain, example_id)
            try:
                with open(os.path.join(args.test_config_base_dir, f"examples/{domain}/{example_id}.json"),
                          encoding="utf-8") as f:
                    example = json.load(f)
                logger.info("[%s] %s/%s: %s", current_process().name, domain, example_id, example["instruction"])
                if _uses_cua22_metric(example) and not ext_ok:
                    raise RuntimeError("task uses cua22_* metrics but cua22tasks is not importable "
                                       "(set CUA22_TASKS_PKG or install ~/cua22/build/tasks)")
                os.makedirs(example_result_dir, exist_ok=True)
                agent = build_agent(args)
                lrs.run_single_example_cua22(agent, env, example, args.max_steps, example["instruction"], args,
                                             example_result_dir, shared_scores)
            except Exception as e:
                import traceback
                logger.error("Exception in %s %s/%s: %s\n%s", current_process().name, domain, example_id, e,
                             traceback.format_exc())
                try:
                    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))
                except Exception as rec_e:
                    logger.error("Failed to end recording: %s", rec_e)
                try:
                    os.makedirs(example_result_dir, exist_ok=True)
                    with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                        f.write(json.dumps({"Error": f"{domain}/{example_id} - {e}"}) + "\n")
                except Exception:
                    pass
    except Exception as e:
        import traceback
        logger.error("Process-level error in %s: %s\n%s", current_process().name, e, traceback.format_exc())
    finally:
        logger.info("%s cleaning up environment...", current_process().name)
        try:
            if env:
                env.close()
        except Exception as e:
            logger.error("%s error during environment cleanup: %s", current_process().name, e)


def signal_handler(signum, frame):
    global is_terminating
    if is_terminating:
        return
    is_terminating = True
    logger.info("Received signal %s. Gracefully shutting down...", signum)
    for p in processes:
        if p.is_alive():
            try:
                p.terminate()
            except Exception as e:
                logger.error("Error terminating %s: %s", p.name, e)
    time.sleep(1)
    for p in processes:
        if p.is_alive():
            try:
                os.kill(p.pid, signal.SIGKILL)
            except Exception as e:
                logger.error("Error killing %s: %s", p.name, e)
    sys.exit(0)


def test(args, test_all_meta: Dict[str, List[str]]) -> None:
    global processes
    all_tasks = distribute_tasks(test_all_meta)
    logger.info("Total tasks: %d", len(all_tasks))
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
        while True:
            alive = 0
            for idx, p in enumerate(processes):
                if not p.is_alive():
                    if task_queue.empty():
                        continue
                    logger.warning("Process %s died, restarting...", p.name)
                    np_ = Process(target=run_env_tasks, args=(task_queue, args, shared_scores),
                                  name=f"EnvProcess-Restart-{idx + 1}")
                    np_.daemon = True
                    np_.start()
                    processes[idx] = np_
                else:
                    alive += 1
            if task_queue.empty():
                logger.info("All tasks dispatched.")
                break
            if alive == 0:
                logger.error("All processes died, exiting.")
                break
            time.sleep(5)
        for p in processes:
            p.join()
        scores = list(shared_scores)
    logger.info("Average score: %s", sum(scores) / len(scores) if scores else 0)


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    path_to_args = os.path.join(args.result_dir, args.action_space, args.observation_type, args.model, "args.json")
    os.makedirs(os.path.dirname(path_to_args), exist_ok=True)
    with open(path_to_args, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=4)
    with open(args.test_all_meta_path, encoding="utf-8") as f:
        test_all_meta = json.load(f)
    if args.domain != "all":
        test_all_meta = {args.domain: test_all_meta[args.domain]}
    left = lrs.get_unfinished(args.action_space, args.model, args.observation_type, args.result_dir, test_all_meta)
    logger.info("Left tasks:\n%s", "".join(f"{d}: {len(v)}\n" for d, v in left.items()))
    lrs.get_result(args.action_space, args.model, args.observation_type, args.result_dir)
    test(args, left)


if __name__ == "__main__":
    main()
