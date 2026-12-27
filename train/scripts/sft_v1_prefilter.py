#!/usr/bin/env python3
"""P2 SFT-v1 prefilter: does the student already take the teacher's action at this step?

  python3 scripts/sft_v1_prefilter.py --pools ~/cua22/p2/mix_v1 [--max-n 4500] [--concurrency 4]

For each teacher step of pool_teacher.jsonl, in teacher_order.txt order (so the pilot's steps are decided first),
send the exact inference-time request of that step to the student's live vLLM (OpenAI API): the logged history
messages (system prompt with budget 50, task, last 3 screenshots as PNG data URLs, past tool calls / results, past
reasoning dropped), the agent's tools, tool_choice "required", thinking on. Sampling: temperature 0 (greedy), so the
decision reads the student's MODE action, not one draw of the T 0.8 policy; max_tokens 4096.

Agreement (same tool and target), per call, all calls in order:
  same tool name; pointer tools: (x, y) within --px (30) pixels on the 1920x1080 screen; drag_and_drop: both ends;
  write / write_at: same text (stripped) (+ coordinates); hotkey / key_* / hold_and_tap: same keys (lower case);
  scroll: same direction (+ coordinates); mouse_down/up: same button; update_plan, wait: same tool;
  answer: same presence of the [TASK=INFEASIBLE] marker.
Results append to <pools>/prefilter/results.jsonl (resumable: decided ids are skipped). Back-off: if the median
latency of the last 20 requests exceeds --slow-factor (3) x --normal-latency, or 3 of the last 10 requests fail,
pause every worker for --pause s; stop file <pools>/prefilter/STOP.
"""
from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MARK = "[TASK=INFEASIBLE]"
POINTER = {"click_desktop", "double_click_desktop", "move_to_desktop", "drag_to_desktop", "zoom_desktop"}


def to_openai(messages):
    out = []
    for m in messages:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            nc = []
            for ch in c:
                if ch.get("type") in ("image_url", "image"):
                    url = ch["image_url"]["url"] if ch.get("type") == "image_url" else ch["image"]
                    if url.startswith("file://"):
                        url = url[7:]
                    if not url.startswith("data:"):
                        with open(url, "rb") as f:
                            url = "data:image/png;base64," + base64.b64encode(f.read()).decode()
                    nc.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    nc.append(ch)
            m["content"] = nc
        for tc in m.get("tool_calls") or []:
            fn = tc["function"]
            if not isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
        m.pop("reasoning_content", None)
        out.append(m)
    return out


def _args(tc):
    a = tc["function"].get("arguments") or {}
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            a = {}
    return a if isinstance(a, dict) else {}


def _near(a, b, keys, px, W=1920, H=1080):
    for kx, ky in keys:
        try:
            dx = (float(a[kx]) - float(b[kx])) / 1000 * W
            dy = (float(a[ky]) - float(b[ky])) / 1000 * H
        except (KeyError, TypeError, ValueError):
            return False
        if (dx * dx + dy * dy) ** 0.5 > px:
            return False
    return True


def _keys(v):
    if isinstance(v, str):
        v = [v]
    return [str(x).lower().strip() for x in (v or [])]


def call_agree(t, s, px):
    """(agree, reason) for one teacher call t vs one student call s."""
    n = t["function"]["name"]
    if s["function"]["name"] != n:
        return False, "tool"
    a, b = _args(t), _args(s)
    if n in POINTER:
        return (_near(a, b, [("x", "y")], px), "target")
    if n == "drag_and_drop":
        return (_near(a, b, [("x1", "y1"), ("x2", "y2")], px), "target")
    if n in ("write_desktop", "write_at_desktop"):
        if str(a.get("content", "")).strip() != str(b.get("content", "")).strip():
            return False, "text"
        return ((n == "write_desktop") or _near(a, b, [("x", "y")], px), "target")
    if n == "scroll_desktop":
        return (a.get("direction") == b.get("direction") and _near(a, b, [("x", "y")], px), "target")
    if n == "hotkey_desktop":
        return (_keys(a.get("keys")) == _keys(b.get("keys")), "keys")
    if n in ("key_down_desktop", "key_up_desktop"):
        return (_keys(a.get("key")) == _keys(b.get("key")), "keys")
    if n == "hold_and_tap_key_desktop":
        return (_keys(a.get("hold_keys")) == _keys(b.get("hold_keys"))
                and _keys(a.get("tap_keys")) == _keys(b.get("tap_keys")), "keys")
    if n in ("mouse_down_desktop", "mouse_up_desktop"):
        return (a.get("button", "left") == b.get("button", "left"), "button")
    if n == "answer":
        return ((MARK in str(a.get("content", ""))) == (MARK in str(b.get("content", ""))), "marker")
    return True, "same_tool"   # update_plan, wait_desktop


def agree(target_calls, student_calls, px):
    if not student_calls:
        return False, "no_call"
    if len(student_calls) != len(target_calls):
        names_t = [c["function"]["name"] for c in target_calls]
        names_s = [c["function"]["name"] for c in student_calls]
        return False, "n_calls" if names_t[:1] == names_s[:1] else "tool"
    for t, s in zip(target_calls, student_calls):
        ok, why = call_agree(t, s, px)
        if not ok:
            return False, why
    return True, "agree"


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
                                                                               "Authorization": "Bearer x"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18081/v1")
    ap.add_argument("--model", default="holo-3.1-4b")
    ap.add_argument("--max-n", type=int, default=0, help="decide at most this many steps (in order); 0 = all")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--px", type=float, default=30.0)
    ap.add_argument("--normal-latency", type=float, default=10.7,
                    help="s per student step under current triage load (p1_triage agent logs, 13:42 UTC: median 10.7)")
    ap.add_argument("--slow-factor", type=float, default=3.0)
    ap.add_argument("--pause", type=int, default=300)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--order", default=None,
                    help="file of sample ids to decide, in this order (default <pools>/teacher_order.txt), e.g. the "
                         "steps a v1_1 build can use first")
    a = ap.parse_args()
    d = os.path.join(a.pools, "prefilter")
    os.makedirs(d, exist_ok=True)
    out_p, stop_p = os.path.join(d, "results.jsonl"), os.path.join(d, "STOP")
    done = set()
    if os.path.exists(out_p):
        for line in open(out_p):
            r = json.loads(line)
            if r.get("agree") is not None:
                done.add(r["sample_id"])
    order = [l.strip() for l in open(a.order or os.path.join(a.pools, "teacher_order.txt")) if l.strip()]
    if a.max_n:
        order = order[:a.max_n]
    todo = [x for x in order if x not in done]
    want = set(todo)
    samples = {}
    with open(os.path.join(a.pools, "pool_teacher.jsonl")) as f:
        for line in f:
            sid = line[line.index('"sample_id": "') + 14:].split('"', 1)[0] if '"sample_id": "' in line else None
            if sid in want:
                samples[sid] = json.loads(line)
    print(f"prefilter: {len(order)} in scope, {len(done)} already decided, {len(todo)} to do", flush=True)
    lock = threading.Lock()
    lat = collections.deque(maxlen=20)
    errs = collections.deque(maxlen=10)
    gate = threading.Semaphore(a.concurrency)
    state = {"paused_until": 0.0, "n": 0, "agree": 0}
    fout = open(out_p, "a")

    def one(sid):
        while time.time() < state["paused_until"]:
            time.sleep(5)
        if os.path.exists(stop_p):
            return
        with gate:
            s = samples[sid]
            target = s["messages"][-1]
            body = {"model": a.model, "messages": to_openai(s["messages"][:-1]), "tools": s["tools"],
                    "tool_choice": "required", "temperature": a.temperature, "top_p": 1.0,
                    "max_tokens": a.max_tokens, "chat_template_kwargs": {"enable_thinking": True}}
            t0 = time.time()
            rec = {"sample_id": sid, "agree": None}
            try:
                r = post(a.url.rstrip("/") + "/chat/completions", body, a.timeout)
                dt = time.time() - t0
                ch = r["choices"][0]
                msg = ch["message"]
                sc = msg.get("tool_calls") or []
                ok, why = agree(target["tool_calls"], sc, a.px)
                u = r.get("usage") or {}
                rec.update(agree=ok, reason=why, latency_s=round(dt, 2), finish_reason=ch.get("finish_reason"),
                           prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                           teacher=[{"name": c["function"]["name"], "args": _args(c)} for c in target["tool_calls"]],
                           student=[{"name": c["function"]["name"], "args": _args(c)} for c in sc])
                errs.append(0)
                lat.append(dt)
            except Exception as e:  # noqa: BLE001 - logged, retried on the next run
                rec.update(error=f"{type(e).__name__}: {e}"[:300], latency_s=round(time.time() - t0, 2))
                errs.append(1)
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if rec["agree"] is not None:
                state["n"] += 1
                state["agree"] += rec["agree"]
            slow = len(lat) >= 10 and statistics.median(lat) > a.slow_factor * a.normal_latency
            if (slow or sum(errs) >= 3) and time.time() >= state["paused_until"]:
                state["paused_until"] = time.time() + a.pause
                print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] BACKOFF {a.pause}s: median latency "
                      f"{statistics.median(lat) if lat else 0:.1f}s, errors {sum(errs)}/10", flush=True)
                lat.clear()
                errs.clear()
            if state["n"] % 50 == 0 and rec["agree"] is not None:
                print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] decided {state['n']}/{len(todo)} agree "
                      f"{state['agree'] / state['n']:.3f} median latency {statistics.median(lat) if lat else 0:.1f}s",
                      flush=True)

    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        list(ex.map(one, todo))
    fout.close()
    print(f"PREFILTER-DONE decided {state['n']} agree {state['agree']}", flush=True)


if __name__ == "__main__":
    main()
