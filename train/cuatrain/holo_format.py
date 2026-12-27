"""Holo function-calling chat format: agent_steps.jsonl -> training samples, plus fake samples.

Reference: OSWorld/mm_agents/holo (agent.py, prompts.py, trace.py). A training sample is ONE model call:
  {"tools": [...openai tools...],
   "messages": [system, user(task), user(<observation> img), assistant(content, tool_calls), tool(""), ...,
                user(<observation> img), assistant_target(reasoning_content, content, tool_calls)],
   "image_root": dir that image refs are relative to}
History is exactly what the agent sent (last 3 images kept, older ones replaced by "[screenshot evicted]",
past reasoning dropped); the target turn carries the step's reasoning. Qwen3.5's chat template renders
<think>..</think> only for assistant turns after the last real user message, i.e. only the target turn.
"""
from __future__ import annotations

import copy
import glob
import json
import os
import random
import sys
from typing import Any, Dict, Iterator, List, Optional

_HOLO_CANDIDATES = [
    os.environ.get("HOLO_AGENT_DIR", ""),
    os.path.expanduser("~/cua22/OSWorld/mm_agents"),
    "/path/to/cua22-local/vmhost/OSWorld/mm_agents",
]


def holo_modules():
    """Import mm_agents/holo/{prompts,tools} from the OSWorld clone (read-only use)."""
    for d in _HOLO_CANDIDATES:
        if d and os.path.isdir(os.path.join(d, "holo")):
            if d not in sys.path:
                sys.path.insert(0, d)
            from holo import prompts, tools  # type: ignore
            return prompts, tools
    raise ImportError("mm_agents/holo not found; set HOLO_AGENT_DIR to OSWorld/mm_agents")


# ----------------------------------------------------------------------------- normalisation

def _norm_content(content: Any, image_root: Optional[str]) -> Any:
    """OpenAI content parts -> template parts. Images become {"type": "image", "image": <path or data url>}."""
    if not isinstance(content, list):
        return content
    out = []
    for c in content:
        t = c.get("type")
        if t == "image_ref":  # trace.py reference to a PNG in the result dir
            path = c["file"] if os.path.isabs(c["file"]) else os.path.join(image_root or ".", c["file"])
            item = {"type": "image", "image": path}
            if c.get("transform"):
                item["transform"] = c["transform"]
            out.append(item)
        elif t == "image_url":
            out.append({"type": "image", "image": c["image_url"]["url"]})
        elif t == "image":
            out.append(c)
        elif t == "text":
            out.append({"type": "text", "text": c["text"]})
        else:
            raise ValueError(f"unknown content part {t}")
    return out


def _norm_tool_calls(tool_calls: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Template needs arguments as a mapping (it iterates `arguments|items`)."""
    if not tool_calls:
        return None
    out = []
    for tc in tool_calls:
        fn = tc.get("function", tc)
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        out.append({"type": "function", "id": tc.get("id"), "function": {"name": fn["name"], "arguments": args}})
    return out


def normalize_messages(messages: List[Dict[str, Any]], image_root: Optional[str] = None) -> List[Dict[str, Any]]:
    out = []
    for m in messages:
        m2 = {"role": m["role"], "content": _norm_content(copy.deepcopy(m.get("content")), image_root)}
        if m2["content"] is None:
            m2["content"] = ""
        if m["role"] == "assistant":
            tc = _norm_tool_calls(m.get("tool_calls"))
            if tc:
                m2["tool_calls"] = tc
            if m.get("reasoning_content") is not None:
                m2["reasoning_content"] = m["reasoning_content"]
        out.append(m2)
    return out


# ----------------------------------------------------------------------------- real logs

def samples_from_result_dir(result_dir: str, only_ok: bool = True) -> Iterator[Dict[str, Any]]:
    """One sample per model call in <result_dir>/agent_steps.jsonl (written by HoloAgent/StepLog)."""
    static = json.load(open(os.path.join(result_dir, "agent_request_static.json")))
    tools = static["tools"]
    with open(os.path.join(result_dir, "agent_steps.jsonl")) as f:
        for line in f:
            rec = json.loads(line)
            if not rec.get("attempts"):
                continue
            att = rec["attempts"][-1]  # the attempt whose output was kept
            if only_ok and not rec.get("tool_calls"):
                continue
            target = {"role": "assistant", "content": rec.get("content") or "",
                      "reasoning_content": rec.get("reasoning") or "",
                      "tool_calls": rec.get("tool_calls")}
            msgs = normalize_messages(att["request_messages"] + [target], image_root=result_dir)
            yield {"tools": tools, "messages": msgs, "meta": {"result_dir": result_dir, "step": rec["step"]}}


def samples_from_traj_jsonl(path: str, image_root: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read `python -m cua22_traj sft-holo` output (orchestrate/docs/TRAJ.md section 6):
    {sample_id, messages, tools, chat_template_kwargs, meta, weight}. Accepts image_url (path/file/data) or image
    chunks and JSON-string or dict tool arguments; the target is the last message."""
    out = []
    root = image_root or os.path.dirname(os.path.abspath(path))
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            msgs = []
            for m in r["messages"]:
                m = dict(m)
                if isinstance(m.get("content"), list):
                    m["content"] = [({"type": "image_url", "image_url": {"url": c["image_url"]["url"][7:]}}
                                     if c.get("type") == "image_url" and c["image_url"]["url"].startswith("file://") else c)
                                    for c in m["content"]]
                msgs.append(m)
            assert msgs[-1]["role"] == "assistant", r["sample_id"]
            out.append({"tools": r.get("tools"), "messages": normalize_messages(msgs, image_root=root),
                        "chat_template_kwargs": r.get("chat_template_kwargs") or {}, "weight": float(r.get("weight", 1.0)),
                        "meta": {**(r.get("meta") or {}), "sample_id": r["sample_id"]}})
    return out


def samples_from_glob(pattern: str, **kw) -> List[Dict[str, Any]]:
    out = []
    for p in sorted(glob.glob(pattern, recursive=True)):
        out.extend(samples_from_result_dir(os.path.dirname(p), **kw))
    return out


# ----------------------------------------------------------------------------- fake samples

_ELEMS = ["the File menu", "the Save button", "the address bar", "the search field", "the OK button",
          "the Settings gear icon", "cell B2", "the Bold toolbar button", "the Downloads folder", "the Close tab button"]
_TASKS = ["Change the default download folder in Chrome to ~/Documents/dl and confirm it is saved.",
          "In LibreOffice Calc, sum column B into B21 and make the header row bold.",
          "Rename every .txt file on the Desktop to .md using the file manager."]


def _lorem(rng: random.Random, n_words: int) -> str:
    words = ("the screen shows a dialog so I should click the button to open menu then verify that setting is "
             "applied and the value field now contains expected text before moving to next goal").split()
    return " ".join(rng.choice(words) for _ in range(n_words))


def fake_trajectory_sample(screens: List[str], n_steps: int, seed: int = 0, reasoning_words: int = 250,
                           content_words: int = 40, max_images: int = 3) -> Dict[str, Any]:
    """A Holo-format request at step `n_steps` built with the real HoloAgent helpers and real screenshots.

    History assistant turns have content + tool calls (no reasoning, as the agent sends them); the
    target turn has reasoning + content + one click tool call.
    """
    P, T = holo_modules()
    rng = random.Random(seed)
    tools = T.build_tools(enable_zoom=True, enable_plan=True)
    sysmsg = P.build_system_prompt("holo_gui", width=1920, height=1080, date="Tuesday, December 01, 2026")
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": sysmsg},
                                  {"role": "user", "content": rng.choice(_TASKS)}]

    def obs(i):
        return P.observation_message("file://" + screens[i % len(screens)])

    for i in range(n_steps - 1):
        msgs.append(obs(i))
        P.trim_to_last_n_images(msgs, max_images)
        kind = rng.random()
        if kind < 0.6:
            call = {"name": "click_desktop", "arguments": {"element": rng.choice(_ELEMS),
                                                           "x": rng.randint(0, 1000), "y": rng.randint(0, 1000)}}
        elif kind < 0.8:
            call = {"name": "write_at_desktop", "arguments": {"element": rng.choice(_ELEMS), "x": rng.randint(0, 1000),
                                                              "y": rng.randint(0, 1000), "content": _lorem(rng, 6),
                                                              "overwrite": True, "press_enter": False}}
        else:
            call = {"name": "hotkey_desktop", "arguments": {"keys": ["ctrl", "s"]}}
        cid = f"call_{i}"
        msgs.append({"role": "assistant", "content": _lorem(rng, content_words),
                     "tool_calls": [{"id": cid, "type": "function", "function": call}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": ""})
    msgs.append(obs(n_steps - 1))
    P.trim_to_last_n_images(msgs, max_images)
    msgs.append({"role": "assistant", "reasoning_content": _lorem(rng, reasoning_words),
                 "content": _lorem(rng, content_words),
                 "tool_calls": [{"id": "call_target", "type": "function", "function": {
                     "name": "click_desktop", "arguments": {"element": rng.choice(_ELEMS),
                                                            "x": rng.randint(0, 1000), "y": rng.randint(0, 1000)}}}]})
    # file:// urls -> local paths
    for m in msgs:
        if isinstance(m.get("content"), list):
            for c in m["content"]:
                if c.get("type") == "image_url" and c["image_url"]["url"].startswith("file://"):
                    c["image_url"]["url"] = c["image_url"]["url"][len("file://"):]
    return {"tools": tools, "messages": normalize_messages(msgs), "meta": {"fake": True, "n_steps": n_steps}}


def find_screens(limit: int = 64) -> List[str]:
    roots = [os.path.expanduser("~/cua22/runs/evocua8b_osw50/results"),
             "/path/to/cua22-local/vmhost/runs/evocua8b_osw50/results"]
    for r in roots:
        if os.path.isdir(r):
            files = sorted(glob.glob(os.path.join(r, "**", "step_*.png"), recursive=True))
            if files:
                rng = random.Random(0)
                rng.shuffle(files)
                return files[:limit]
    raise FileNotFoundError("no OSWorld screenshots found")
