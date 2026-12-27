"""Trajectory records -> SFT samples (Holo function-calling format, Qwen3.5 computer_use format).

One sample = one model step: `messages` is the request the model saw at inference (rebuilt
deterministically from the compact turn data and verified against the logged request at ingest) plus
the TARGET assistant turn as the last message. Teacher reasoning, when kept, appears only in that last
message, never in the history.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import random
import re
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from . import holo as H
from . import qwen35 as Q

IMAGE_FORMATS = ("image_url", "image", "ref")
IMAGE_URL_MODES = ("path", "file", "data")


@dataclass
class SFTOptions:
    keep_reasoning: bool = False           # teacher reasoning in the TARGET turn only
    reasoning_format: str = "field"        # field -> reasoning_content key | think_tags -> <think>..</think> prefix
    require_reasoning: bool = False        # drop steps that have no reasoning (with keep_reasoning)
    image_format: str = "image_url"        # image_url {"type":"image_url","image_url":{"url":..}} | image {"type":"image","image":..} | ref (as logged + path)
    image_url_mode: str = "path"           # path (abs filesystem path) | file (file://...) | data (base64 data URL)
    steps: str = "all"                     # all | last_k | stride
    last_k: int = 3
    stride: int = 2
    max_samples_per_traj: Optional[int] = None
    keep_terminal: bool = True             # subsampling never drops the final answer step
    terminal_only: bool = False            # only answer/terminate steps
    target_kinds: Optional[Tuple[str, ...]] = None   # subset of gui, answer, zoom, plan (qwen: gui, answer)
    allow_tool_error_targets: bool = False  # steps whose tool call errored / was skipped / not run
    allow_override_targets: bool = False    # the step-limit step whose action the harness replaced by FAIL
    allow_unverified: bool = False          # trajectories whose rebuild != logged request
    arguments_format: str = "json_string"   # tool_calls[].function.arguments: json_string (OpenAI / as logged) | dict
                                            # (HF chat templates iterate `arguments|items`, so they need dicts)
    weight_answer: float = 1.0
    per_traj_normalize: bool = False        # every trajectory sums to weight 1
    weight_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any], str], float]] = None
    seed: int = 0
    # qwen only
    materialize_dir: Optional[str] = None   # write smart_resize(32) PNGs here and point the samples at them
    strip_history_think: bool = True        # runs with history_reasoning=keep: blank the think blocks in history
    empty_think_prefix: bool = True         # target without reasoning gets "<think>\n\n</think>\n\n" like history turns

    @classmethod
    def from_kwargs(cls, **kw) -> "SFTOptions":
        names = {f.name for f in fields(cls)}
        unknown = set(kw) - names
        if unknown:
            raise TypeError(f"unknown SFT option(s): {sorted(unknown)}")
        o = cls(**kw)
        if o.image_format not in IMAGE_FORMATS or o.image_url_mode not in IMAGE_URL_MODES:
            raise ValueError("bad image_format / image_url_mode")
        if o.reasoning_format not in ("field", "think_tags") or o.steps not in ("all", "last_k", "stride"):
            raise ValueError("bad reasoning_format / steps")
        if o.arguments_format not in ("json_string", "dict"):
            raise ValueError("bad arguments_format")
        return o


class Stats(dict):
    def bump(self, k: str, n: int = 1) -> None:
        self[k] = self.get(k, 0) + n


# --------------------------------------------------------------------------- shared helpers

def _img_url(path: str, mode: str, transform: Optional[str]) -> str:
    if mode == "path":
        return path
    if mode == "file":
        return "file://" + path
    with open(path, "rb") as f:
        raw = f.read()
    if transform:
        raw = Q.process_image_bytes(raw)
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def convert_images(messages: List[Dict[str, Any]], o: SFTOptions, stats: Optional[Stats] = None) -> None:
    """In place: image_ref chunks -> the requested image chunk format."""
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for i, ch in enumerate(c):
            if not (isinstance(ch, dict) and ch.get("type") == "image_ref"):
                continue
            if o.materialize_dir and ch.get("transform") and ch.get("path"):
                ch = Q.materialize_ref(ch, o.materialize_dir)
                if stats is not None:
                    stats.bump("materialized_sha_ok" if ch.get("sha_ok") else "materialized_sha_differs")
                c[i] = ch
            if o.image_format == "ref":
                continue
            path = ch.get("path")
            if not path:
                raise ValueError(f"image ref without path: {ch}")
            url = _img_url(path, o.image_url_mode, ch.get("transform"))
            new: Dict[str, Any]
            if o.image_format == "image_url":
                new = {"type": "image_url", "image_url": {"url": url}}
            else:
                new = {"type": "image", "image": url}
            if ch.get("transform"):
                new["transform"] = ch["transform"]
            c[i] = new


def arguments_to_dict(messages: List[Dict[str, Any]]) -> int:
    """In place: tool_calls[].function.arguments JSON string -> dict. Returns how many calls did not parse
    (left as strings; a chat template cannot render those)."""
    import json
    bad = 0
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                try:
                    v = json.loads(fn["arguments"])
                    if isinstance(v, dict):
                        fn["arguments"] = v
                    else:
                        bad += 1
                except ValueError:
                    bad += 1
    return bad


def count_images(messages: List[Dict[str, Any]]) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            n += sum(1 for ch in c if isinstance(ch, dict) and ch.get("type") in ("image_ref", "image_url", "image"))
    return n


_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def assert_no_reasoning(history: List[Dict[str, Any]]) -> None:
    for m in history:
        if "reasoning" in m or "reasoning_content" in m:
            raise AssertionError("reasoning key in history message")
        if m.get("role") != "assistant":
            continue
        texts = [m["content"]] if isinstance(m.get("content"), str) else [
            ch.get("text", "") for ch in (m.get("content") or []) if isinstance(ch, dict)]
        for t in texts:
            for blk in _THINK_BLOCK.findall(t or ""):
                if blk.strip():
                    raise AssertionError("non-empty think block in history assistant message")


def pick_steps(cands: List[int], terminal_idx: Optional[int], o: SFTOptions, traj_id: str) -> List[int]:
    """Choose which candidate steps become samples (deterministic given o.seed and the traj id)."""
    sel = list(cands)
    if o.steps == "last_k":
        sel = sel[-o.last_k:]
    elif o.steps == "stride":
        sel = sel[::max(1, o.stride)]
        if o.keep_terminal and terminal_idx in cands and terminal_idx not in sel:
            sel.append(terminal_idx)
    if o.max_samples_per_traj is not None and len(sel) > o.max_samples_per_traj:
        keep_t = [terminal_idx] if (o.keep_terminal and terminal_idx in sel) else []
        rest = [i for i in sel if i not in keep_t]
        rng = random.Random(int(hashlib.sha256(f"{o.seed}:{traj_id}".encode()).hexdigest()[:12], 16))
        rest = sorted(rng.sample(rest, max(0, o.max_samples_per_traj - len(keep_t))))
        sel = sorted(keep_t + rest)
    return sorted(set(sel))


def _weights(samples: List[Dict[str, Any]], o: SFTOptions) -> None:
    n = len(samples)
    for s in samples:
        w = 1.0
        if s["meta"]["target_kind"] == "answer":
            w *= o.weight_answer
        if o.per_traj_normalize and n:
            w /= n
        s["weight"] = w


# --------------------------------------------------------------------------- Holo

def holo_trainable(st: Dict[str, Any], o: SFTOptions) -> Optional[str]:
    """None if the step's output is a usable target, else the reason it is not."""
    if not st.get("tool_calls"):
        return "no_tool_call"
    if st.get("finish_reason") == "length":
        return "length"
    if not o.allow_override_targets and st.get("final_step_override"):
        return "final_override"
    if any("fallback" in n for n in st.get("parse_notes") or []):
        return "fallback_parser"
    if not o.allow_tool_error_targets and any(c.get("status") not in ("ok", "terminal") for c in st.get("calls") or []):
        return "tool_error"
    return None


def _apply_reasoning_holo(target: Dict[str, Any], st: Dict[str, Any], o: SFTOptions) -> bool:
    r = (st.get("reasoning") or "").strip()
    if not (o.keep_reasoning and r):
        return False
    if o.reasoning_format == "think_tags":
        target["content"] = f"<think>\n{r}\n</think>\n\n{target.get('content') or ''}"
    else:
        target["reasoning_content"] = r
    return True


def iter_sft_holo(records: Iterable[Dict[str, Any]], stats: Optional[Stats] = None, **options) -> Iterator[Dict[str, Any]]:
    """Yield SFT samples (one per selected step) for Holo trajectory records (store.iter_records())."""
    o = options.pop("opts", None) or SFTOptions.from_kwargs(**options)
    stats = stats if stats is not None else Stats()
    for rec in records:
        if rec.get("agent") != "holo":
            stats.bump("skipped_not_holo")
            continue
        static = rec.get("static")
        if not static or rec.get("instruction") is None:
            stats.bump("skipped_no_static")
            continue
        if not rec.get("format_verified") and not o.allow_unverified:
            stats.bump("skipped_unverified")
            continue
        steps = rec["steps"]
        cands = []
        for i, st in enumerate(steps):
            why = holo_trainable(st, o)
            if why:
                stats.bump(f"step_dropped_{why}")
                continue
            kind = H.holo_target_kind(st)
            if o.terminal_only and kind != "answer":
                continue
            if o.target_kinds is not None and kind not in o.target_kinds:
                stats.bump("step_dropped_kind")
                continue
            if o.require_reasoning and o.keep_reasoning and not (st.get("reasoning") or "").strip():
                stats.bump("step_dropped_no_reasoning")
                continue
            cands.append(i)
        term_idx = next((i for i in reversed(cands) if H.holo_target_kind(steps[i]) == "answer"), None)
        sel = set(pick_steps(cands, term_idx, o, rec["traj_id"]))
        out: List[Dict[str, Any]] = []
        ctk = (((static.get("sampling") or {}).get("extra_body") or {}).get("chat_template_kwargs")) or {}
        for i, msgs in enumerate(H.rebuild_holo_requests(static, rec["instruction"], steps, with_paths=True)):
            if i not in sel:
                continue
            st = steps[i]
            try:
                assert_no_reasoning(msgs)
            except AssertionError:
                stats.bump("step_dropped_reasoning_in_history")
                continue
            n_img = count_images(msgs)
            target = H.assistant_message(st)
            has_r = _apply_reasoning_holo(target, st, o)
            history = msgs
            convert_images(history, o, stats)
            if o.arguments_format == "dict" and (arguments_to_dict(history) + arguments_to_dict([target])):
                stats.bump("step_dropped_bad_arguments")
                continue
            kind = H.holo_target_kind(st)
            names = [(tc.get("function") or {}).get("name") for tc in st.get("tool_calls") or []]
            sample = {
                "sample_id": f"{rec['traj_id']}#{st['step']}",
                "messages": history + [target],
                "tools": copy.deepcopy(static.get("tools")),
                "chat_template_kwargs": ctk,
                "meta": _meta(rec, st, kind, names, n_img, has_r, "holo"),
                "weight": 1.0,
            }
            if o.weight_fn:
                sample["_w"] = float(o.weight_fn(rec, st, kind))
            out.append(sample)
        _weights(out, o)
        for s in out:
            if "_w" in s:
                s["weight"] *= s.pop("_w")
            stats.bump("samples")
            yield s
        stats.bump("trajectories" if out else "trajectories_empty")


def _meta(rec: Dict[str, Any], st: Dict[str, Any], kind: str, names: List[str], n_img: int,
          has_reasoning: bool, agent: str) -> Dict[str, Any]:
    out = rec.get("outcome") or {}
    return {"traj_id": rec["traj_id"], "task_id": rec["task_id"], "domain": rec.get("domain"),
            "step": st.get("step"), "n_steps": out.get("n_steps"), "n_images_in_prompt": n_img,
            "teacher_model": rec.get("teacher_model"), "agent": agent, "source": rec.get("source"),
            "split": rec.get("split"), "reward": out.get("result"), "success": out.get("success"),
            "target_kind": kind, "tool_names": names, "has_reasoning": has_reasoning,
            "run": rec.get("run"), "sample_idx": rec.get("sample_idx"),
            "is_terminal": kind == "answer"}


# --------------------------------------------------------------------------- Qwen3.5

def qwen_trainable(st: Dict[str, Any], o: SFTOptions) -> Optional[str]:
    if st.get("finish_reason") == "length":
        return "length"
    if not o.allow_override_targets and st.get("final_step_override"):
        return "final_override"
    if "<function=" not in (st.get("content") or st.get("returned_to_agent") or "") and st.get("terminal") is None:
        return "no_tool_call"
    return None


def iter_sft_qwen35(records: Iterable[Dict[str, Any]], stats: Optional[Stats] = None, **options) -> Iterator[Dict[str, Any]]:
    """SFT samples for the Qwen3.5 control (computer_use XML tool calls inside the assistant text)."""
    o = options.pop("opts", None) or SFTOptions.from_kwargs(**options)
    stats = stats if stats is not None else Stats()
    for rec in records:
        if rec.get("agent") != "qwen35":
            stats.bump("skipped_not_qwen35")
            continue
        static = rec.get("static")
        if not static or rec.get("instruction") is None:
            stats.bump("skipped_no_static")
            continue
        if not rec.get("format_verified") and not o.allow_unverified:
            stats.bump("skipped_unverified")
            continue
        steps = rec["steps"]
        cands = []
        for i, st in enumerate(steps):
            why = qwen_trainable(st, o)
            if why:
                stats.bump(f"step_dropped_{why}")
                continue
            kind = Q.qwen_target_kind(st)
            if (o.terminal_only and kind != "answer") or (o.target_kinds is not None and kind not in o.target_kinds):
                continue
            if o.require_reasoning and o.keep_reasoning and not (st.get("reasoning") or "").strip():
                stats.bump("step_dropped_no_reasoning")
                continue
            cands.append(i)
        term_idx = next((i for i in reversed(cands) if Q.qwen_target_kind(steps[i]) == "answer"), None)
        sel = set(pick_steps(cands, term_idx, o, rec["traj_id"]))
        ctk = (((static.get("sampling") or {}).get("extra_body") or {}).get("chat_template_kwargs")) or {}
        out: List[Dict[str, Any]] = []
        reqs = Q.rebuild_qwen_requests(static, rec["instruction"], steps, strip_history_think=o.strip_history_think,
                                       with_paths=True)
        for i, msgs in enumerate(reqs):
            if i not in sel:
                continue
            st = steps[i]
            try:
                assert_no_reasoning(msgs)
            except AssertionError:
                stats.bump("step_dropped_reasoning_in_history")
                continue
            n_img = count_images(msgs)
            text, reasoning = Q.target_text(st, o.keep_reasoning, o.reasoning_format, o.empty_think_prefix)
            has_r = bool(reasoning) or (o.keep_reasoning and o.reasoning_format == "think_tags"
                                        and bool((st.get("reasoning") or "").strip()))
            target: Dict[str, Any] = {"role": "assistant", "content": [{"type": "text", "text": text}]}
            if reasoning:
                target["reasoning_content"] = reasoning
            convert_images(msgs, o, stats)
            kind = Q.qwen_target_kind(st)
            a = Q.qwen_action(st)
            sample = {
                "sample_id": f"{rec['traj_id']}#{st['step']}",
                "messages": msgs + [target],
                "tools": None,  # the computer_use schema is part of the system prompt text for this agent
                "chat_template_kwargs": ctk,
                "meta": _meta(rec, st, kind, ["computer_use"], n_img, has_r, "qwen35"),
                "weight": 1.0,
            }
            sample["meta"]["action"] = a
            if o.weight_fn:
                sample["_w"] = float(o.weight_fn(rec, st, kind))
            out.append(sample)
        _weights(out, o)
        for s in out:
            if "_w" in s:
                s["weight"] *= s.pop("_w")
            stats.bump("samples")
            yield s
        stats.bump("trajectories" if out else "trajectories_empty")
