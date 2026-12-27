#!/usr/bin/env python3
"""cua22 P3 handoff runner: OSWorld episodes where the student acts for k steps and the teacher continues in the same
loop / VM / history (mm_agents.holo + lib/handoff/handoff_agent.py). NEW file (2026-12-07); run_multienv_holo.py,
lib_run_single_cua22.py and mm_agents/holo are imported unchanged.

Run from the OSWorld dir (run_cua22_handoff.sh does the cd), exactly like run_multienv_holo.py, plus:
  --model <key>                       result sub-dir key only (e.g. handoff); requests use the actors' model names
  --handoff_student_model/_url        run defaults for the student (sftv1_full @ the box's student tunnel)
  --handoff_teacher_model/_url        run defaults for the teacher (holo4-27b @ the box's teacher tunnel)
  --handoff_student_sampling/_teacher_sampling  JSON overrides (temperature, top_p, top_k, max_tokens, ...)
  --handoff_k N                       k for tasks whose config has no cua22_handoff block (default: such a task errors)
  --handoff_student_answer handoff|accept   a student answer before step k: hand over (default) or end the episode
  --handoff_wait_endpoints SECS       wait at start-up until every default endpoint serves its model (default 600)
Round-2 options (P3 round 2, 2026-12-09; all default OFF = round-1 behaviour; semantics in handoff_agent.py):
  --handoff_live_loop 0|1             hand over when the live student steps show the kpick loop signature
  --handoff_rollback_nudge FILE       transient user message in TEACHER requests after a rolled-back student answer
  --handoff_teacher_nudge FILE        transient user message in every TEACHER request (e.g. the notes nudge)
  --handoff_prompt_max_steps N        system prompt "Max budget: N steps." while the loop cap stays --max_steps
Nudge files are read at start-up (missing or empty file: exit 2); only their path + sha256 reach the outputs.
Per task, the task JSON's `cua22_handoff` block (written by handoff_queue.py) overrides k / student / teacher.

Works with lib/feed_runner.py (rolling worker): CUA22_FEED_TARGET=<this file>; this module exposes run_env_tasks,
test, main, lrs, logger, processes like run_multienv_holo.py.

Outputs per episode (besides the usual result.txt, agent_steps.jsonl, traj.jsonl, summary.json, step_*.png):
  * agent_steps.jsonl records: + actor, actor_model, actor_base_url, handoff_k
  * traj.jsonl lines: + actor
  * agent_request_static.json: model/sampling of the TEACHER + `handoff` block
  * summary.json: + handoff {k, handoff_step, n_student_steps, n_teacher_steps, actors, ...}
  * handoff.json: the same block + the task's cua22_handoff spec + result
  * handoff_discarded.jsonl: student answers before step k that were rolled back (student_answer=handoff)
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from multiprocessing import current_process
from typing import Any, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_OSW = os.path.abspath(os.environ.get("OSWORLD_DIR") or os.getcwd())
for _p in (_OSW, os.path.join(_OSW, "scripts", "python"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_multienv_holo as base  # noqa: E402  (OSWorld/scripts/python, unchanged)

lrs = base.lrs
logger = base.logger
processes: List = []
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "max_tokens", "enable_thinking", "reasoning_effort")


def build_parser():
    p = base.build_parser()
    p.add_argument("--handoff_student_model", default="sftv1_full")
    p.add_argument("--handoff_student_url", default=None, help="default: $CUA22_STUDENT_URL or $OPENAI_BASE_URL")
    p.add_argument("--handoff_teacher_model", default="holo4-27b")
    p.add_argument("--handoff_teacher_url", default=None, help="default: $CUA22_TEACHER_URL or $OPENAI_BASE_URL")
    p.add_argument("--handoff_student_sampling", default="{}")
    p.add_argument("--handoff_teacher_sampling", default="{}")
    p.add_argument("--handoff_k", type=int, default=None)
    p.add_argument("--handoff_student_answer", default="handoff", choices=["handoff", "accept"])
    p.add_argument("--handoff_wait_endpoints", type=float, default=600.0)
    p.add_argument("--handoff_live_loop", type=int, default=0, choices=[0, 1])
    p.add_argument("--handoff_rollback_nudge", default=None, help="FILE: teacher-only nudge after a student answer rollback")
    p.add_argument("--handoff_teacher_nudge", default=None, help="FILE: teacher-only nudge on every teacher request")
    p.add_argument("--handoff_prompt_max_steps", type=int, default=None,
                   help="budget line of the system prompt (default: --max_steps)")
    return p


_NUDGE_CACHE: Dict[str, Dict[str, Any]] = {}


def load_nudge(path: Optional[str]) -> Optional[Dict[str, Any]]:
    """{"text", "path", "sha256"} of a nudge file (read once per process), None when no file is given.
    Raises ValueError for a missing / unreadable / empty file."""
    if not path:
        return None
    ap = os.path.abspath(os.path.expanduser(path))
    if ap not in _NUDGE_CACHE:
        import hashlib
        try:
            with open(ap, "rb") as f:
                raw = f.read()
        except OSError as e:
            raise ValueError(f"nudge file {ap}: {e}")
        text = raw.decode("utf-8").strip()
        if not text:
            raise ValueError(f"nudge file {ap} is empty")
        _NUDGE_CACHE[ap] = {"text": text, "path": ap, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return dict(_NUDGE_CACHE[ap])


def r2_options(args) -> Dict[str, Any]:
    """HandoffAgent kwargs of the round-2 options (all off by default)."""
    pms = getattr(args, "handoff_prompt_max_steps", None)
    if pms is not None and not (1 <= pms <= args.max_steps):
        raise ValueError(f"--handoff_prompt_max_steps {pms} must be in 1..--max_steps ({args.max_steps})")
    return {"live_loop": bool(getattr(args, "handoff_live_loop", 0)),
            "rollback_nudge": load_nudge(getattr(args, "handoff_rollback_nudge", None)),
            "teacher_nudge": load_nudge(getattr(args, "handoff_teacher_nudge", None)),
            "prompt_max_steps": pms}


def _pick(v, d):
    return d if v is None else v


def default_actor(args, which: str) -> Dict[str, Any]:
    model = getattr(args, f"handoff_{which}_model")
    url = getattr(args, f"handoff_{which}_url") or os.environ.get(f"CUA22_{which.upper()}_URL") \
        or args.base_url or os.environ.get("OPENAI_BASE_URL")
    cfg = {"model": model, "base_url": url}
    cfg.update(json.loads(getattr(args, f"handoff_{which}_sampling") or "{}"))
    return cfg


# H Models API route guard: the proxy (server 127.0.0.1:18083, boxes 127.0.0.1:18088 via the <box>qh tunnels) also
# answers to the name holo4-27b, so a mis-pointed alias would spend API credit silently. Rule: an actor whose model
# ends in "-api" must use an API port, and any other model must not. CUA22_API_PORTS overrides the port list.
API_PORTS = {int(p) for p in os.environ.get("CUA22_API_PORTS", "18083,18088").split(",") if p.strip()}


def route_problem(which: str, actor: Dict[str, Any]) -> Optional[str]:
    from urllib.parse import urlparse
    url, model = actor.get("base_url") or "", str(actor.get("model") or "")
    try:
        port = urlparse(url).port
    except ValueError:
        port = None
    on_api, wants_api = port in API_PORTS, model.endswith("-api")
    if on_api != wants_api:
        return (f"{which} model {model!r} at {url!r}: " + ("an H API port needs a *-api model name"
                if on_api else "a *-api model needs the API proxy port (one of %s)" % sorted(API_PORTS)))
    return None


def episode_spec(args, example: Dict[str, Any]) -> Dict[str, Any]:
    blk = dict(example.get("cua22_handoff") or {})
    if "k" not in blk:
        if args.handoff_k is None:
            raise RuntimeError("task has no cua22_handoff block and no --handoff_k was given")
        blk["k"] = args.handoff_k
    spec = {"k": int(blk["k"]), "student": default_actor(args, "student"), "teacher": default_actor(args, "teacher"),
            "block": blk}
    for which in ("student", "teacher"):
        over = blk.get(which) or {}
        spec[which].update({k: v for k, v in over.items() if v is not None})
        bad = route_problem(which, spec[which])
        if bad:
            raise RuntimeError("handoff route refused: " + bad)
    return spec


def build_agent(args, spec: Dict[str, Any]):
    from handoff_agent import HandoffAgent
    common = dict(
        temperature=_pick(args.temperature, 0.8), top_p=_pick(args.top_p, 0.95),
        top_k=None if args.top_k == -1 else _pick(args.top_k, 20), max_tokens=_pick(args.max_tokens, 8192),
        enable_thinking=args.enable_thinking, reasoning_effort=args.reasoning_effort,
        max_images=args.max_images, max_steps=args.max_steps, system_prompt_variant=args.system_prompt_variant,
        password=base.vm_password(args), enable_zoom=args.enable_zoom, enable_plan=args.enable_plan,
        infeasible_rule=args.infeasible_rule, final_step_policy=args.final_step_policy,
        gui_tool_result=args.gui_tool_result, malformed_retries=args.malformed_retries,
        api_retries=args.api_retries, request_timeout=args.request_timeout, api_key=args.api_key)
    return HandoffAgent(k=spec["k"], student=spec["student"], teacher=spec["teacher"],
                        student_answer=args.handoff_student_answer, **r2_options(args), **common)


def _rewrite_json(path: str, fn) -> None:
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, json.JSONDecodeError):
        return
    obj = fn(obj)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def annotate_outputs(result_dir: str, agent, spec: Dict[str, Any], example: Dict[str, Any]) -> Dict[str, Any]:
    """traj.jsonl + actor; summary.json + handoff; handoff.json. Called after result.txt was written."""
    info = agent.summary()
    actors = info["actors"]
    tj = os.path.join(result_dir, "traj.jsonl")
    if os.path.isfile(tj):
        out = []
        with open(tj, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    out.append(line.rstrip("\n"))
                    continue
                n = row.get("step_num")
                if isinstance(n, int) and 1 <= n <= len(actors):
                    row["actor"] = actors[n - 1]
                out.append(json.dumps(row, ensure_ascii=False))
        with open(tj + ".tmp", "w", encoding="utf-8") as f:
            f.write("\n".join(out) + ("\n" if out else ""))
        os.replace(tj + ".tmp", tj)
    _rewrite_json(os.path.join(result_dir, "summary.json"), lambda s: {**s, "handoff": info})
    result = None
    try:
        with open(os.path.join(result_dir, "result.txt")) as f:
            result = float(f.read().strip())
    except (OSError, ValueError):
        pass
    blk = {k: v for k, v in (spec.get("block") or {}).items() if k not in ("student", "teacher")}
    doc = {"schema": "cua22.p3.handoff_episode/1", "task_id": example.get("id"), **blk, **info, "result": result,
           "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(result_dir, "handoff.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    return doc


def run_env_tasks(task_queue, args, shared_scores) -> None:
    """run_multienv_holo.run_env_tasks with the HandoffAgent (per-task spec from the task JSON)."""
    from desktop_env.desktop_env import DesktopEnv
    env = None
    ext_ok = base.register_ext_metrics()
    try:
        screen_size = (args.screen_width, args.screen_height)
        env = DesktopEnv(path_to_vm=args.path_to_vm, action_space=args.action_space, provider_name=args.provider_name,
                         region=args.region, snapshot_name="init_state", screen_size=screen_size,
                         headless=args.headless, os_type="Ubuntu", require_a11y_tree=False,
                         enable_proxy=args.enable_proxy, client_password=args.client_password)
        logger.info("Process %s started (handoff).", current_process().name)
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
                if base._uses_cua22_metric(example) and not ext_ok:
                    raise RuntimeError("task uses cua22_* metrics but cua22tasks is not importable "
                                       "(set CUA22_TASKS_PKG or install ~/cua22/build/tasks)")
                spec = episode_spec(args, example)
                logger.info("[%s] %s/%s handoff k=%d student=%s@%s teacher=%s@%s: %s", current_process().name, domain,
                            example_id, spec["k"], spec["student"]["model"], spec["student"].get("base_url"),
                            spec["teacher"]["model"], spec["teacher"].get("base_url"), example["instruction"])
                os.makedirs(example_result_dir, exist_ok=True)
                agent = build_agent(args, spec)
                lrs.run_single_example_cua22(agent, env, example, args.max_steps, example["instruction"], args,
                                             example_result_dir, shared_scores)
                annotate_outputs(example_result_dir, agent, spec, example)
            except Exception as e:  # noqa: BLE001 - same handling as run_multienv_holo
                import traceback
                logger.error("Exception in %s %s/%s: %s\n%s", current_process().name, domain, example_id, e,
                             traceback.format_exc())
                try:
                    env.controller.end_recording(os.path.join(example_result_dir, "recording.mp4"))
                except Exception as rec_e:  # noqa: BLE001
                    logger.error("Failed to end recording: %s", rec_e)
                try:
                    os.makedirs(example_result_dir, exist_ok=True)
                    with open(os.path.join(example_result_dir, "traj.jsonl"), "a") as f:
                        f.write(json.dumps({"Error": f"{domain}/{example_id} - {e}"}) + "\n")
                except Exception:  # noqa: BLE001
                    pass
    except Exception as e:  # noqa: BLE001
        import traceback
        logger.error("Process-level error in %s: %s\n%s", current_process().name, e, traceback.format_exc())
    finally:
        logger.info("%s cleaning up environment...", current_process().name)
        try:
            if env:
                env.close()
        except Exception as e:  # noqa: BLE001
            logger.error("%s error during environment cleanup: %s", current_process().name, e)


def test(args, test_all_meta):
    """run_multienv_holo.test with our run_env_tasks (feed_runner replaces this in rolling mode)."""
    saved = base.run_env_tasks
    base.run_env_tasks = run_env_tasks
    try:
        base.test(args, test_all_meta)
    finally:
        base.run_env_tasks = saved
    processes[:] = base.processes


def served_models(url: str, timeout: float = 10.0) -> Optional[List[str]]:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=timeout) as r:
            return [m.get("id") for m in json.load(r).get("data", [])]
    except Exception:  # noqa: BLE001
        return None


def wait_endpoints(pairs, max_wait: float, sleep_fn=time.sleep) -> List[str]:
    """Wait until every (url, model) is served. Returns the list of problems left (empty = ok)."""
    t0 = time.time()
    while True:
        bad = []
        for url, model in pairs:
            got = served_models(url)
            if got is None:
                bad.append(f"{url} not answering")
            elif model not in got:
                bad.append(f"{url} serves {got[:6]}, not {model}")
        if not bad or time.time() - t0 >= max_wait:
            return bad
        logger.warning("handoff endpoints not ready (%s); waiting", "; ".join(bad))
        sleep_fn(15)


_terminating = False


def signal_handler(signum, frame):
    """base.signal_handler for OUR env processes: lib/feed_runner.py rebinds this module's `processes`, the plain
    test() fills base.processes; terminate both (SIGTERM, then SIGKILL after 1 s), then exit."""
    global _terminating
    if _terminating:
        return
    _terminating = True
    import signal as _s
    logger.info("Received signal %s. Gracefully shutting down...", signum)
    procs = list(globals().get("processes") or []) + [p for p in base.processes if p not in (globals().get("processes") or [])]
    for p in procs:
        if p.is_alive():
            try:
                p.terminate()
            except Exception as e:  # noqa: BLE001
                logger.error("Error terminating %s: %s", p.name, e)
    time.sleep(1)
    for p in procs:
        if p.is_alive():
            try:
                os.kill(p.pid, _s.SIGKILL)
            except Exception as e:  # noqa: BLE001
                logger.error("Error killing %s: %s", p.name, e)
    sys.exit(0)


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    base.setup_logging(args)
    import signal
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.agent != "holo":
        raise SystemExit("handoff runner: --agent holo only")
    try:
        r2 = r2_options(args)                                 # nudge files / prompt budget: fail at start-up
    except ValueError as e:
        logger.error("handoff round-2 options refused: %s", e)
        raise SystemExit(2)
    logger.info("handoff round-2 options: live_loop %s, prompt_max_steps %s, nudges %s", r2["live_loop"],
                r2["prompt_max_steps"], {k: (v or {}).get("path") for k, v in r2.items() if k.endswith("_nudge")})
    bad = [b for b in (route_problem(w, default_actor(args, w)) for w in ("student", "teacher")) if b]
    if bad:
        logger.error("handoff route refused: %s", "; ".join(bad))
        raise SystemExit(2)
    pairs = sorted({(default_actor(args, w)["base_url"], default_actor(args, w)["model"]) for w in ("student", "teacher")})
    if args.handoff_wait_endpoints > 0:
        bad = wait_endpoints(pairs, args.handoff_wait_endpoints)
        if bad:
            logger.error("handoff endpoints not ready after %.0fs: %s", args.handoff_wait_endpoints, "; ".join(bad))
            raise SystemExit(3)
    logger.info("handoff runner: student %s, teacher %s, default k %s, student_answer %s",
                default_actor(args, "student"), default_actor(args, "teacher"), args.handoff_k,
                args.handoff_student_answer)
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
    globals()["test"](args, left)        # module attribute: lib/feed_runner.py replaces `test` in rolling mode


if __name__ == "__main__":
    main()
