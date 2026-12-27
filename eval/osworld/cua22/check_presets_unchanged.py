"""Old-vs-new check that the existing presets are byte-for-byte unaffected by the shell-tool change.

    python tests/cua22/check_presets_unchanged.py --old_root OLD/OSWorld --new_root NEW/OSWorld \\
        --old_dispatcher OLD/run_cua22_agent.sh --new_dispatcher NEW/run_cua22_agent.sh [--python PY]

For every preset of the OLD dispatcher (and once more with protocol P's extra args):
  1. the runner argv the dispatcher execs (PYTHON is replaced by an argv recorder) must be identical;
  2. for the holo presets, the runner named in that argv builds the agent from those args and runs a
     scripted 3-step episode (FakeClient + fixed screenshots + fixed tool-call ids); every request body
     sent to the model (messages, tools, sampling), agent_request_static.json and agent_steps.jsonl
     (minus wall-clock fields) must be byte-identical between the two trees.
Then the hybrid presets are dumped the same way and their difference from the base preset is printed.
Exit code 0 = unchanged. Needs no GPU, VM or network.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_PRESETS = ["holo4-27b", "holo-3.1-4b", "holo-3.1-0.8b", "qwen3.5-4b", "qwen3.5-0.8b", "northcua-nano",
               "northcua-mini"]
HYBRID = {"holo4-27b-bash": "holo4-27b", "holo-3.1-4b-bash": "holo-3.1-4b"}
P_EXTRA = ["--final_step_policy", "none", "--infeasible_rule", "h_marker_anywhere"]

ARGDUMP = """#!/usr/bin/env python3
import json, os, sys
print(json.dumps({"argv": sys.argv[1:], "cwd_is_root": os.path.realpath(os.getcwd()) == os.path.realpath(os.environ["CHK_ROOT"])}))
"""


def dispatcher_argv(dispatcher: str, root: str, preset: str, extra, tmp: str):
    dump = os.path.join(tmp, "argdump.py")
    with open(dump, "w") as f:
        f.write(ARGDUMP)
    os.chmod(dump, 0o755)
    env = dict(os.environ, PYTHON=dump, OSWORLD_DIR=root, CHK_ROOT=root, OPENAI_BASE_URL="http://127.0.0.1:8080/v1",
               OPENAI_API_KEY="local")
    r = subprocess.run(["bash", dispatcher, preset, "META.json", "OUT", "3", *extra], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        return {"error": r.stderr.strip()}
    return json.loads(r.stdout)


# --------------------------------------------------------------------------- in-tree episode dump (child)

def child(root: str, runner_argv) -> None:
    sys.path.insert(0, root)
    sys.path.insert(1, os.path.join(root, "tests", "cua22"))
    os.chdir(root)
    import importlib.util
    from fixtures import FakeClient, make_png, vllm_completion
    from mm_agents.holo.trace import ImageStore

    runner, argv = runner_argv[0], runner_argv[1:]
    spec = importlib.util.spec_from_file_location("chk_runner", os.path.join(root, runner))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rmh = getattr(mod, "rmh", mod)
    args = rmh.build_parser().parse_args(argv)
    agent = rmh.build_agent(args)

    def r(i, *calls):
        c = vllm_completion(content=f"Step {i}.", reasoning="Looking.\n", tool_calls=calls, model=agent.model)
        c["id"] = f"chatcmpl-{i}"
        for k, tc in enumerate(c["choices"][0]["message"]["tool_calls"]):
            tc["id"] = f"chatcmpl-tool-{i}{k:015d}"
        return c

    script = [r(1, ("click_desktop", {"element": "File menu", "x": 10, "y": 20}),
                ("write_desktop", {"content": "hello", "press_enter": True})),
              r(2, ("update_plan", {"goals": [{"title": "save", "status": "running"}]}),
                ("hotkey_desktop", {"keys": ["ctrl", "s"]})),
              r(3, ("answer", {"content": "Saved."}))]
    agent._client = FakeClient(script)
    agent._date = "2026-12-01"
    out_dir = tempfile.mkdtemp()
    agent.reset(None, result_dir=out_dir, image_store=ImageStore(out_dir))
    if hasattr(agent, "attach_env"):
        agent.attach_env(None)
    for i in range(3):
        agent.predict("Save the document.", {"screenshot": make_png(i)}, is_last_step=(i == 2))
    with open(os.path.join(out_dir, "agent_request_static.json")) as f:
        static = json.load(f)
    steps = []
    with open(os.path.join(out_dir, "agent_steps.jsonl")) as f:
        for line in f:
            rec = json.loads(line)
            rec.pop("time", None)
            for att in rec.get("attempts", []):
                att.pop("latency_s", None)
            steps.append(rec)
    print(json.dumps({"requests": agent._client.requests, "static": static, "steps": steps}, sort_keys=True,
                     ensure_ascii=False, default=str))


def episode(python: str, root: str, runner_argv):
    r = subprocess.run([python, os.path.abspath(__file__), "--child", root, json.dumps(runner_argv)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=root)
    if r.returncode != 0:
        raise RuntimeError(f"episode dump failed in {root}:\n{r.stderr[-3000:]}")
    return r.stdout


def short(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], json.loads(sys.argv[3]))
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--old_root", required=True)
    ap.add_argument("--new_root", required=True)
    ap.add_argument("--old_dispatcher", required=True)
    ap.add_argument("--new_dispatcher", required=True)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp()
    bad = 0
    for preset in OLD_PRESETS:
        for extra in ([], P_EXTRA):
            o = dispatcher_argv(a.old_dispatcher, a.old_root, preset, extra, tmp)
            n = dispatcher_argv(a.new_dispatcher, a.new_root, preset, extra, tmp)
            same_argv = o == n
            line = f"{preset:15s} {'+P' if extra else '  '} argv {'same' if same_argv else 'DIFFERENT'}"
            if not same_argv:
                bad += 1
                line += f"\n  old {o}\n  new {n}"
            elif "--agent" in o["argv"] and o["argv"][o["argv"].index("--agent") + 1] == "holo":
                eo, en = episode(a.python, a.old_root, o["argv"]), episode(a.python, a.new_root, n["argv"])
                same = eo == en
                bad += 0 if same else 1
                line += f" | requests+static+steps {'byte-identical' if same else 'DIFFERENT'} ({short(eo)} / {short(en)}, {len(eo)} bytes)"
                if not same:
                    for d in list(difflib.unified_diff(eo.split(", "), en.split(", "), lineterm="", n=0))[:20]:
                        line += "\n    " + d[:300]
            print(line)
    print()
    for hyb, base in HYBRID.items():
        n = dispatcher_argv(a.new_dispatcher, a.new_root, hyb, [], tmp)
        if "error" in n:
            print(f"{hyb}: dispatcher error {n['error']}")
            bad += 1
            continue
        b = dispatcher_argv(a.new_dispatcher, a.new_root, base, P_EXTRA, tmp)
        print(f"{hyb}: argv {' '.join(n['argv'])}")
        eh = json.loads(episode(a.python, a.new_root, n["argv"]))
        eb = json.loads(episode(a.python, a.new_root, b["argv"]))
        diffs = []
        for i, (rh, rb) in enumerate(zip(eh["requests"], eb["requests"])):
            for k in sorted(set(rh) | set(rb)):
                if rh.get(k) == rb.get(k):
                    continue
                if k == "messages":
                    for j, (mh, mb) in enumerate(zip(rh[k], rb[k])):
                        if mh != mb:
                            diffs.append(f"request {i + 1} messages[{j}] ({mh.get('role')})")
                elif k == "tools":
                    extra_tools = [t["function"]["name"] for t in rh[k] if t not in rb[k]]
                    missing = [t["function"]["name"] for t in rb[k] if t not in rh[k]]
                    diffs.append(f"request {i + 1} tools: +{extra_tools} -{missing}")
                else:
                    diffs.append(f"request {i + 1} {k}")
        cfg_h, cfg_b = eh["static"]["config"], eb["static"]["config"]
        diffs.append("config: " + ", ".join(f"{k}={cfg_h.get(k)!r}" for k in sorted(cfg_h) if cfg_h.get(k) != cfg_b.get(k)))
        print(f"  vs {base} +P: " + "; ".join(diffs))
    print("\nRESULT:", "UNCHANGED" if bad == 0 else f"{bad} DIFFERENCES")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
