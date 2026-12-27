#!/usr/bin/env python3
"""Generate real-shaped fixture result dirs with the REAL HoloAgent / Qwen35Agent and the real
lib_run_single_cua22 run loop, driven by tests/cua22/fixtures.py's FakeClient / FakeEnv
(CPU only: no GPU, no VM, no docker, no network).

    CUA22_OSWORLD=/path/to/cua22-local/vmhost/OSWorld \
    /path/to/cua22-local/vmhost/.venv/bin/python tests/traj/make_fixtures.py --out tests/fixtures

writes   <out>/traj_run_holo/   (a run dir: queue/, claims/, done/, results/, results/s1/)
         <out>/traj_run_qwen/   (same for the Qwen3.5 control)
         <out>/traj_legacy/     (EvoCUA-style dir with only traj.jsonl + result.txt)

The committed fixtures are the output of this script (kept so the tests do not need OSWorld);
tests/traj/test_fixtures_fresh.py regenerates into a temp dir when OSWorld is importable and
checks that the *current* agent code still produces logs that verify.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from typing import Any, Dict, List

OSWORLD = os.environ.get("CUA22_OSWORLD", "/path/to/cua22-local/vmhost/OSWorld")
DATE = "2026-12-01"


def _import_osworld():
    sys.path.insert(0, os.path.join(OSWORLD, "tests", "cua22"))
    sys.path.insert(0, OSWORLD)
    import fixtures  # noqa: F401
    import lib_run_single_cua22 as lrs  # noqa: F401
    return fixtures, lrs


# --------------------------------------------------------------------------- scripted models

def _holo_helpers(F):
    def click(x=100, y=200, el="OK button"):
        return ("click_desktop", {"element": el, "x": x, "y": y, "button": "left"})

    def answer(text):
        return ("answer", {"content": text})

    counter = {"n": 0}

    def resp(*calls, content="Doing the next thing.", reasoning=None, **kw):
        counter["n"] += 1
        n = counter["n"]
        if reasoning is None:
            reasoning = f"SECRET-REASONING-{n}: the screen shows what I expect.\n"
        kw.setdefault("prompt_tokens", 8000 + 700 * n)
        kw.setdefault("cached_tokens", 6000)
        return F.vllm_completion(content=content, reasoning=reasoning, tool_calls=calls, **kw)

    return click, answer, resp


def holo_scenarios(F) -> List[Dict[str, Any]]:
    click, answer, resp = _holo_helpers(F)
    plan = ("update_plan", {"goals": [{"title": "Open the dialog", "status": "running"},
                                       {"title": "Save the file", "status": "todo"}]})
    sc: List[Dict[str, Any]] = []

    def add(domain, tid, script, **kw):
        sc.append(dict(domain=domain, id=tid, script=script, **kw))

    add("os", "t-done-0001", [
        resp(plan, click(100, 200), content="Opening the dialog."),
        resp(("write_at_desktop", {"element": "File name field", "x": 500, "y": 400, "content": "report.txt",
                                    "overwrite": True, "press_enter": False})),
        resp(("hotkey_desktop", {"keys": ["ctrl", "s"]})),
        resp(answer("Saved report.txt on the Desktop."), content=None),
    ], instruction="Save the report as report.txt.")
    add("os", "t-infeasible-0002", [
        resp(click(10, 10)),
        resp(answer("The application has no such mode.\n[TASK=INFEASIBLE]")),
    ], instruction="Enable the nonexistent mode.", feasible=False, infeasible_task=True)
    add("chrome", "t-zoom-0003", [
        resp(("zoom_desktop", {"x": 300, "y": 300, "zoom_factor": 3})),
        resp(click(300, 300)),
        resp(click(310, 310)),
        resp(click(320, 320)),
        resp(answer("Done.")),
    ], instruction="Read the small print and click it.")
    add("chrome", "t-toolerr-0004", [
        resp(("click_desktop", {"element": "Button", "x": 5})),  # missing y -> error
        resp(("no_such_tool", {"a": 1}), click(1, 1)),           # error, then skipped
        resp(("click_desktop", '{"element": "Button", "x": 5, "y": ')),  # malformed JSON arguments
        resp(click(50, 60)),
        resp(answer("Finished.")),
    ], instruction="Click the button.")
    add("gimp", "t-notool-0005", [
        F.vllm_completion(content=None, reasoning="cut off while thinking...\n", finish_reason="length",
                          completion_tokens=8192, prompt_tokens=9100),
        F.vllm_completion(content="I think I should click the button now.", reasoning="hmm\n",
                          finish_reason="stop", prompt_tokens=9200),
        resp(click(70, 80)),
        resp(answer("Clicked.")),
    ], instruction="Click the button.")
    add("gimp", "t-retry-0006", [
        F.vllm_completion(content="no call here", reasoning="r1\n", finish_reason="stop", prompt_tokens=9300),
        resp(click(15, 25)),
        resp(answer("ok")),
    ], instruction="Click it.", agent_kw={"malformed_retries": 1})
    add("vlc", "t-limit-evocua-0007", [resp(click(i, i)) for i in (1, 2, 3)],
        instruction="Never finishes.", max_steps=3)
    add("vlc", "t-limit-alert-0008", [resp(click(i, i)) for i in (4, 5, 6)],
        instruction="Never finishes (alert).", max_steps=3, agent_kw={"final_step_policy": "alert_then_fail"})
    add("vlc", "t-alert-answer-0009", [resp(click(7, 7)), resp(click(8, 8)),
                                        resp(answer("Done at the alert."), content=None)],
        instruction="Finishes at the alert.", max_steps=3, agent_kw={"final_step_policy": "alert_then_fail"})
    add("libreoffice_calc", "t-failed-0010", [resp(click(1, 2)), resp(answer("done"))],
        instruction="Do something the checker rejects.", success_if_done=False)
    add("libreoffice_calc", "t-inflight-0011", [resp(click(3, 4)), resp(click(5, 6)), resp(answer("x"))],
        instruction="In flight.", inflight=True)
    add("os", "t-loop-0012", [resp(click(100, 200)) for _ in range(5)] + [resp(answer("gave up looping"))],
        instruction="Loops on the same screen.", static_screen=True)
    return sc


def qwen_scenarios(F) -> List[Dict[str, Any]]:
    import json as _json

    def xml_call(action, **params):
        body = f"<parameter=action>\n{action}\n</parameter>\n"
        for k, v in params.items():
            body += f"<parameter={k}>\n{_json.dumps(v) if not isinstance(v, str) else v}\n</parameter>\n"
        return f"<tool_call>\n<function=computer_use>\n{body}</function>\n</tool_call>"

    n = {"i": 0}

    def qresp(action_line, call, reasoning=None, **kw):
        n["i"] += 1
        if reasoning is None:
            reasoning = f"SECRET-QWEN-REASONING-{n['i']}\n"
        return F.vllm_completion(content=f"Action: {action_line}\n{call}", reasoning=reasoning,
                                 finish_reason="stop", model="qwen3.5-4b", prompt_tokens=5000 + 400 * n["i"], **kw)

    return [
        dict(domain="chrome", id="q-done-0001", instruction="Open the settings page.", script=[
            qresp("click the menu", xml_call("left_click", coordinate=[500, 500])),
            qresp("click settings", xml_call("left_click", coordinate=[300, 200])),
            qresp("type a query", xml_call("type", text="hello")),
            qresp("scroll down", xml_call("scroll", pixels=-5)),
            qresp("finish", xml_call("terminate", status="success")),
        ]),
        dict(domain="os", id="q-bad-0002", instruction="Fail to parse.", script=[
            F.vllm_completion(content="I am not sure.", reasoning="r\n", finish_reason="stop", model="qwen3.5-4b"),
            qresp("click", xml_call("left_click", coordinate=[1, 1])),
            qresp("finish", xml_call("terminate", status="failure")),
        ], success_if_done=False),
    ]


# --------------------------------------------------------------------------- runner glue

def _env_for(F, sc):
    class StaticEnv(F.FakeEnv):
        def _get_obs(self):  # same pixels every step -> identical screenshot sha256
            return {"screenshot": F.make_png(0)}
    cls = StaticEnv if sc.get("static_screen") else F.FakeEnv
    return cls(feasible=sc.get("feasible", True), success_if_done=sc.get("success_if_done", True))


def _run_one(F, lrs, kind: str, sc: Dict[str, Any], model: str, results_root: str) -> str:
    from mm_agents.holo.trace import ImageStore
    d = os.path.join(results_root, "pyautogui", "screenshot", model, sc["domain"], sc["id"])
    os.makedirs(d, exist_ok=True)
    client = F.FakeClient(sc["script"])
    max_steps = sc.get("max_steps", 50)
    if kind == "holo":
        from mm_agents.holo.agent import HoloAgent
        agent = HoloAgent(model=model, client=client, api_retries=2, date=DATE, max_steps=max_steps,
                          **sc.get("agent_kw", {}))
    else:
        from mm_agents.qwen35.agent import Qwen35Agent
        agent = Qwen35Agent(model=model, client=client, api_retries=2, temperature=0.6, top_p=0.95,
                            max_tokens=16384, image_max=2, fold_size=1, **sc.get("agent_kw", {}))
    agent.reset(None, result_dir=d, image_store=ImageStore(d))
    env = _env_for(F, sc)
    example = {"id": sc["id"], "evaluator": {"func": "infeasible" if sc.get("infeasible_task") else "compare_text_file"}}
    lrs.run_single_example_cua22(agent, env, example, max_steps, sc["instruction"], F.Args(), d, [],
                                 sleep_fn=lambda s: None)
    if sc.get("inflight"):  # a run that was killed before evaluation
        for f in ("result.txt", "summary.json"):
            os.remove(os.path.join(d, f))
        with open(os.path.join(d, "agent_steps.jsonl"), encoding="utf-8") as f:
            lines = f.readlines()
        with open(os.path.join(d, "agent_steps.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(lines[:-1])
    for junk in ("runtime.log",):
        p = os.path.join(d, junk)
        if os.path.exists(p):
            os.remove(p)
    return d


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _queue_meta(run_dir: str, scs: List[Dict[str, Any]], split_at: int) -> None:
    for b, chunk in enumerate((scs[:split_at], scs[split_at:])):
        meta: Dict[str, List[str]] = {}
        for sc in chunk:
            meta.setdefault(sc["domain"], []).append(sc["id"])
        _write(os.path.join(run_dir, "queue", f"b{b:02d}.json"), json.dumps(meta))
    _write(os.path.join(run_dir, "claims", "b00", "owner"), "server 2026-12-01_10:00:00 vms=4\n")
    _write(os.path.join(run_dir, "claims", "b01", "owner"), "laptop-2026-12-01_11:00:00 vms=5\n")
    _write(os.path.join(run_dir, "done", "b00"), "rc=0 2026-12-01_10:50:00 vms=4\n")
    _write(os.path.join(run_dir, "done", "b01"), "rc=0 laptop 2026-12-01_11:55:00 vms=5\n")


def generate(out: str, which=("holo", "qwen", "legacy")) -> None:
    out = os.path.abspath(out)
    F, lrs = _import_osworld()
    cwd = os.getcwd()
    tmp = tempfile.mkdtemp()
    os.chdir(tmp)  # QwenAgent dumps ./draft/message_cache
    try:
        if "holo" in which:
            run = os.path.join(out, "traj_run_holo")
            shutil.rmtree(run, ignore_errors=True)
            scs = holo_scenarios(F)
            for sc in scs:
                _run_one(F, lrs, "holo", sc, "holo4-27b", os.path.join(run, "results"))
            # sample 1 of the first task, in results/s1 (as the rollout service lays out K samples)
            extra = dict(holo_scenarios(F)[0], success_if_done=False)  # a failed 2nd sample of the same task
            _run_one(F, lrs, "holo", extra, "holo4-27b", os.path.join(run, "results", "s1"))
            _queue_meta(run, scs, 6)
        if "qwen" in which:
            run = os.path.join(out, "traj_run_qwen")
            shutil.rmtree(run, ignore_errors=True)
            scs = qwen_scenarios(F)
            for sc in scs:
                _run_one(F, lrs, "qwen", sc, "qwen3.5-4b", os.path.join(run, "results"))
            _queue_meta(run, scs, 1)
        if "legacy" in which:
            d = os.path.join(out, "traj_legacy", "results", "pyautogui", "screenshot", "EvoCUA", "os", "legacy-0001")
            shutil.rmtree(os.path.join(out, "traj_legacy"), ignore_errors=True)
            _write(os.path.join(d, "result.txt"), "1.0\n")
            _write(os.path.join(d, "traj.jsonl"),
                   json.dumps({"step_num": 1, "action": "pyautogui.click(1, 2)", "response": "Action: click",
                               "reward": 0, "done": False, "screenshot_file": "step_1.png"}) + "\n" +
                   json.dumps({"step_num": 2, "action": "DONE", "response": "Action: done", "reward": 0,
                               "done": True, "screenshot_file": "step_2.png"}) + "\n")
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", choices=["holo", "qwen", "legacy"], action="append")
    a = ap.parse_args(argv)
    generate(a.out, tuple(a.only) if a.only else ("holo", "qwen", "legacy"))
    print("fixtures written to", a.out)


if __name__ == "__main__":
    main()
