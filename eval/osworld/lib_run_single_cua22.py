"""cua22 run loop for the Holo and Qwen3.5 agents (new file; lib_run_single.py is untouched).

Mirrors lib_run_single.run_single_example_evocua so results stay comparable with the
EvoCUA-8B baseline: env.reset -> 60 s settle -> loop of agent steps, each action through
env.step(action, sleep_after_execution) -> 20 s settle -> env.evaluate -> result.txt.
Differences, all additive:
  * agent.predict(instruction, obs, is_last_step=...) so agents can apply the step-limit policy;
  * a step with no executable action (no tool call, only update_plan/zoom, or a tool
    error) takes a fresh screenshot instead of breaking the loop -- H's loop keeps going;
  * every screenshot is registered with the agent's ImageStore, so agent_steps.jsonl can
    reference the exact PNG each request contained;
  * summary.json with per-task step/token totals.
Also hosts the resume helpers (get_unfinished / get_result) used by run_multienv_holo.py.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import shutil
import time
from typing import Any, Callable, Dict, List, Optional

from mm_agents.holo.trace import ImageStore

logger = logging.getLogger("desktopenv.experiment")


def _setup_task_logger(example: Dict, example_result_dir: str) -> logging.Logger:
    runtime_logger = logging.getLogger(f"desktopenv.example.{example['id']}")
    runtime_logger.setLevel(logging.DEBUG)
    runtime_logger.addHandler(logging.FileHandler(os.path.join(example_result_dir, "runtime.log")))
    return runtime_logger


def _now() -> str:
    return datetime.datetime.now().strftime("%Y%m%d@%H%M%S%f")


def _save_png(result_dir: str, name: str, png: bytes, store: ImageStore) -> str:
    with open(os.path.join(result_dir, name), "wb") as f:
        f.write(png)
    store.register(png, name)
    return name


def _get_obs_with_retry(env, tries: int = 3, sleep_fn: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    obs = env._get_obs()
    for _ in range(tries - 1):
        if obs is not None and obs.get("screenshot"):
            break
        sleep_fn(5)
        obs = env._get_obs()
    if obs is None or not obs.get("screenshot"):
        raise RuntimeError("could not get a screenshot from the VM")
    return obs


def _usage_totals(result_dir: str) -> Dict[str, int]:
    tot = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "model_calls": 0}
    path = os.path.join(result_dir, "agent_steps.jsonl")
    if not os.path.exists(path):
        return tot
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for att in rec.get("attempts", []):
                u = (att.get("response") or {}).get("usage") or {}
                tot["model_calls"] += 1
                tot["prompt_tokens"] += u.get("prompt_tokens") or 0
                tot["completion_tokens"] += u.get("completion_tokens") or 0
                tot["cached_tokens"] += ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return tot


def run_single_example_cua22(agent, env, example: Dict, max_steps: int, instruction: str, args,
                             example_result_dir: str, scores: List[float],
                             sleep_fn: Callable[[float], None] = time.sleep) -> float:
    runtime_logger = _setup_task_logger(example, example_result_dir)
    timing = {"t_start": time.time()}  # wall-clock split of the episode (P0 H8: rollout overhead audit)
    _t = time.monotonic()
    env.reset(task_config=example)
    timing["reset"] = time.monotonic() - _t
    store = ImageStore(example_result_dir)
    agent.reset(runtime_logger, result_dir=example_result_dir, image_store=store)

    _t = time.monotonic()
    sleep_fn(getattr(args, "settle_after_reset", 60))  # same as the EvoCUA loop
    obs = _get_obs_with_retry(env, sleep_fn=sleep_fn)
    timing["settle_reset"] = time.monotonic() - _t
    t_model = t_env = 0.0
    _t_loop = time.monotonic()
    _save_png(example_result_dir, f"step_0_initial_{_now()}.png", obs["screenshot"], store)

    done = False
    step_idx = 0
    terminal = None
    env.controller.start_recording()
    traj_path = os.path.join(example_result_dir, "traj.jsonl")
    while not done and step_idx < max_steps:
        is_last = step_idx == max_steps - 1
        _t = time.monotonic()
        record, actions = agent.predict(instruction, obs, is_last_step=is_last)
        t_model += time.monotonic() - _t
        _t = time.monotonic()
        logger.info("Step %d actions: %s", step_idx + 1, actions)
        if not actions:
            ts = _now()
            obs = _get_obs_with_retry(env, sleep_fn=sleep_fn)
            fname = _save_png(example_result_dir, f"step_{step_idx + 1}_noaction_{ts}.png", obs["screenshot"], store)
            with open(traj_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step_num": step_idx + 1, "action_timestamp": ts, "action": None,
                                    "response": record.get("content"), "reward": 0, "done": False, "info": {},
                                    "screenshot_file": fname}, ensure_ascii=False) + "\n")
        for action in actions:
            ts = _now()
            logger.info("Executing action: %s", action)
            obs, reward, done, info = env.step(action, args.sleep_after_execution)
            if not obs or not obs.get("screenshot"):
                obs = _get_obs_with_retry(env, sleep_fn=sleep_fn)
            fname = _save_png(example_result_dir, f"step_{step_idx + 1}_{ts}.png", obs["screenshot"], store)
            with open(traj_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step_num": step_idx + 1, "action_timestamp": ts, "action": action,
                                    "response": record.get("content"), "reward": reward, "done": done,
                                    "info": info, "screenshot_file": fname}, ensure_ascii=False) + "\n")
            if action in ("DONE", "FAIL"):
                terminal = action
            if done:
                logger.info("The episode is done.")
                break
        t_env += time.monotonic() - _t
        step_idx += 1
    timing["steps"] = time.monotonic() - _t_loop
    timing["steps_model"] = t_model
    timing["steps_env"] = t_env

    _t = time.monotonic()
    sleep_fn(getattr(args, "settle_before_eval", 20))  # same as the EvoCUA loop
    timing["settle_eval"] = time.monotonic() - _t
    _t = time.monotonic()
    result = env.evaluate()
    timing["evaluate"] = time.monotonic() - _t
    logger.info("Result: %.2f", result)
    scores.append(result)
    with open(os.path.join(example_result_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(f"{result}\n")
    summary = {"task_id": example.get("id"), "instruction": instruction, "result": result, "steps": step_idx,
               "terminal": terminal, "max_steps": max_steps, "agent": type(agent).__name__,
               "infeasible_task": (example.get("evaluator") or {}).get("func") == "infeasible",
               "timing": {k: round(v, 2) for k, v in timing.items()},
               **_usage_totals(example_result_dir)}
    with open(os.path.join(example_result_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    try:
        from lib_results_logger import log_task_completion
        log_task_completion(example, result, example_result_dir, args)
    except Exception as e:  # results.json is a convenience; never fail a task on it
        logger.warning("log_task_completion failed: %s", e)
    return result


# ------------------------------------------------------------------ resume helpers
# Same semantics as run_multienv_evocua.get_unfinished incl. the cua22 rmtree fix:
# a task dir with result.txt is finished; any other task dir is emptied and rerun.


def get_unfinished(action_space: str, use_model: str, observation_type: str, result_dir: str,
                   total_file_json: Dict[str, List[str]]) -> Dict[str, List[str]]:
    target_dir = os.path.join(result_dir, action_space, observation_type, use_model)
    if not os.path.exists(target_dir):
        return total_file_json
    finished: Dict[str, List[str]] = {}
    for domain in os.listdir(target_dir):
        finished[domain] = []
        domain_path = os.path.join(target_dir, domain)
        if not os.path.isdir(domain_path):
            continue
        for example_id in os.listdir(domain_path):
            if example_id == "onboard":
                continue
            example_path = os.path.join(domain_path, example_id)
            if not os.path.isdir(example_path):
                continue
            if "result.txt" not in os.listdir(example_path):
                for file in os.listdir(example_path):
                    fp = os.path.join(example_path, file)
                    if os.path.isdir(fp) and not os.path.islink(fp):
                        shutil.rmtree(fp)
                    else:
                        os.remove(fp)
            else:
                finished[domain].append(example_id)
    if not finished:
        return total_file_json
    out = {d: list(v) for d, v in total_file_json.items()}
    for domain, examples in finished.items():
        if domain in out:
            out[domain] = [x for x in out[domain] if x not in examples]
    return out


def get_result(action_space: str, use_model: str, observation_type: str, result_dir: str) -> Optional[List[float]]:
    target_dir = os.path.join(result_dir, action_space, observation_type, use_model)
    if not os.path.exists(target_dir):
        print("New experiment, no result yet.")
        return None
    all_result: List[float] = []
    for domain in os.listdir(target_dir):
        domain_path = os.path.join(target_dir, domain)
        if not os.path.isdir(domain_path):
            continue
        for example_id in os.listdir(domain_path):
            example_path = os.path.join(domain_path, example_id)
            if os.path.isdir(example_path) and "result.txt" in os.listdir(example_path):
                try:
                    all_result.append(float(open(os.path.join(example_path, "result.txt")).read()))
                except Exception:
                    all_result.append(0.0)
    if not all_result:
        print("New experiment, no result yet.")
        return None
    print("Current Success Rate:", sum(all_result) / len(all_result) * 100, "%")
    return all_result
