"""cua22 runner entry for the hybrid (GUI + shell) Holo probe. A new file: run_multienv_holo.py,
lib_run_single_cua22.py and mm_agents/holo/agent.py are not edited (same pattern as
mm_agents/northcua/run_multienv_northcua.py).

Loads run_multienv_holo.py unchanged and only
  (a) adds the options --enable_shell, --shell_timeout_s, --shell_max_chars, --shell_allow_sudo,
      --served_model, --skip_model_check;
  (b) wraps build_agent: with --agent holo --enable_shell true it builds HoloShellAgent, sending
      requests to --served_model (the vLLM model name) while --model stays the result-dir key, so the
      preset name (e.g. holo4-27b-bash) keys the results as the orchestrator expects;
  (c) wraps lib_run_single_cua22.run_single_example_cua22 to hand the task's DesktopEnv to the agent
      (attach_env) before the unchanged loop runs;
  (d) before starting, checks that the endpoint serves --served_model (the orchestrator's vLLM check
      compares against the preset name, so hybrid workers run with --no-vllm-check).
With --enable_shell false (the default) every call goes to the original functions unchanged.

    cd OSWorld && python mm_agents/holo/run_multienv_holo_shell.py --agent holo --model holo-3.1-4b-bash \\
        --served_model holo-3.1-4b --enable_shell true --final_step_policy none \\
        --infeasible_rule h_marker_anywhere --provider_name docker --headless --max_steps 50 \\
        --sleep_after_execution 5 --test_all_meta_path META --result_dir OUT --num_envs N
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_spec = importlib.util.spec_from_file_location(
    "run_multienv_holo", os.path.join(_ROOT, "scripts", "python", "run_multienv_holo.py"))
rmh = importlib.util.module_from_spec(_spec)
sys.modules["run_multienv_holo"] = rmh
_spec.loader.exec_module(rmh)

_orig_build_parser = rmh.build_parser
_orig_build_agent = rmh.build_agent
_orig_run_single = rmh.lrs.run_single_example_cua22


def build_parser():
    p = _orig_build_parser()
    g = p.add_argument_group("holo shell (hybrid probe)")
    g.add_argument("--enable_shell", type=rmh._bool, default=False, help="add the `shell` tool (holo agent only)")
    g.add_argument("--shell_timeout_s", type=float, default=120.0, help="per-command limit (also the maximum)")
    g.add_argument("--shell_max_chars", type=int, default=4000, help="last N characters kept of stdout and of stderr")
    g.add_argument("--shell_allow_sudo", type=rmh._bool, default=False)
    g.add_argument("--served_model", type=str, default=None,
                   help="model name sent to the endpoint (default: --model, which is also the result-dir key)")
    g.add_argument("--skip_model_check", action="store_true", help="do not check the endpoint's /models at start")
    return p


def build_agent(args):
    if args.agent != "holo" or not getattr(args, "enable_shell", False):
        return _orig_build_agent(args)
    from mm_agents.holo.hybrid_agent import HoloShellAgent
    _pick = rmh._pick
    return HoloShellAgent(
        model=args.served_model or args.model, base_url=args.base_url, api_key=args.api_key,
        temperature=_pick(args.temperature, 0.8), top_p=_pick(args.top_p, 0.95),
        top_k=None if args.top_k == -1 else _pick(args.top_k, 20), max_tokens=_pick(args.max_tokens, 8192),
        enable_thinking=args.enable_thinking, reasoning_effort=args.reasoning_effort,
        max_images=args.max_images, max_steps=args.max_steps, system_prompt_variant=args.system_prompt_variant,
        password=rmh.vm_password(args), enable_zoom=args.enable_zoom, enable_plan=args.enable_plan,
        infeasible_rule=args.infeasible_rule, final_step_policy=args.final_step_policy,
        gui_tool_result=args.gui_tool_result, malformed_retries=args.malformed_retries,
        api_retries=args.api_retries, request_timeout=args.request_timeout,
        enable_shell=True, shell_timeout_s=args.shell_timeout_s, shell_max_chars=args.shell_max_chars,
        shell_allow_sudo=args.shell_allow_sudo, shell_flush_pause=args.sleep_after_execution)


def run_single_example_cua22(agent, env, *a, **kw):
    if hasattr(agent, "attach_env"):
        agent.attach_env(env)
    return _orig_run_single(agent, env, *a, **kw)


def check_served_model(args, tries: int = 3) -> None:
    import requests
    base = (args.base_url or os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")).rstrip("/")
    want = args.served_model or args.model
    last = None
    for i in range(tries):
        try:
            r = requests.get(base + "/models", timeout=15,
                             headers={"Authorization": f"Bearer {args.api_key or os.environ.get('OPENAI_API_KEY', 'local')}"})
            ids = [m.get("id") for m in (r.json().get("data") or [])]
            if want in ids:
                return
            raise SystemExit(f"run_multienv_holo_shell: {base} serves {ids}, not {want!r}; refusing to start")
        except SystemExit:
            raise
        except Exception as e:
            last = e
            time.sleep(5 * (i + 1))
    raise SystemExit(f"run_multienv_holo_shell: cannot reach {base}/models: {last}")


rmh.build_parser = build_parser
rmh.build_agent = build_agent
rmh.lrs.run_single_example_cua22 = run_single_example_cua22


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.enable_shell and args.agent == "holo" and not args.skip_model_check:
        check_served_model(args)
    rmh.main(argv)


if __name__ == "__main__":
    main()
