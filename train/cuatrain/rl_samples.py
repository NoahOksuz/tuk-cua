"""P4 RL sample builder: one training item per model call, rebuilt as the exact request the policy saw.

README (WS-3, research/p4_rl_plan.md §1.1, §4.3, §4.4, §4.9)
------------------------------------------------------------
Input: a HoloAgent result dir (agent_request_static.json + agent_steps.jsonl + screenshots). An RL episode logs, per
step, in attempts[-1].response (written by lib/rl/rl_agent.py, WS-1):
    choices[0].token_ids          list[int], the sampled completion (after the prompt's "<think>\\n")
    choices[0].logprobs           vLLM per-token logprobs (diagnostics only, never in the loss)
    model                         must equal the batch's adapter name
    cua22_rl = {prompt_len, prompt_sha1}   prompt_sha1 = sha1(",".join(map(str, prompt_token_ids)))
    prompt_token_ids = null
The prompt is rebuilt from attempts[-1].request_messages with Encoder.encode_prompt (tool messages that hold only
text parts are joined with "\\n" first, as vLLM does). PARITY: the rebuilt prompt must have the logged length and,
when logged, the logged sha1; otherwise the step is dropped (counted). Verified on 110/110 M1 steps: the rebuilt
length equals vLLM's usage.prompt_tokens.

Item = prompt ids + completion ids; labels on the completion only; weights 0.4 (reasoning_weight) on every completion
token up to and including the first </think>, 1.0 on the rest (message text, tool call, <|im_end|>), EXCEPT a
<tool_call> token right after </think>: it is forced by tool_choice="required" (contract C4) and gets weight 0. Without a
</think> in the completion (truncated reasoning), all tokens are reasoning when the prompt opened a think block.

--retokenize (tests and smokes ONLY; the trainer refuses it in a real run): old M1 episodes have no token_ids, so the
completion is rebuilt from the logged reasoning / content / tool calls through the chat template. The template puts a
"\n\n" token between </think> and <tool_call> that the policy never samples; it is removed (see the WS-1 R2 fixture
check in tests/test_rl_samples.py for how close the result is). Parity then uses usage.prompt_tokens (length only).

Step selection (§1.1): eligible steps = prompt+completion <= max_tokens and completion <= max_completion (from the log,
before any encoding); the terminal step (an answer: terminal DONE/FAIL) is always taken when eligible, the rest
uniformly at random without replacement, |S| = min(K, #eligible). Seeds are derived from strings (sha256), so the
selection is the same in every process (kill / resume).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch

from . import holo_format as H

IGNORE = -100
TERMINALS = ("DONE", "FAIL")


def prompt_sha1(ids: Sequence[int]) -> str:
    """Canonical prompt fingerprint shared with the rollout logger (WS-1)."""
    return hashlib.sha1(",".join(str(int(i)) for i in ids).encode()).hexdigest()


def seeded_rng(*parts: Any) -> random.Random:
    """Process-independent RNG (Python's hash() is salted per process; sha256 is not)."""
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def join_tool_text_parts(messages: List[Dict[str, Any]]) -> int:
    """vLLM flattens a tool message whose content is only text parts into one string joined with "\\n" (same rule as
    scripts/sft_v1_mix.join_tool_text_parts; copied, not imported, to keep this module light)."""
    n = 0
    for m in messages:
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, list) and len(c) > 1 and all(x.get("type") == "text" for x in c):
            m["content"] = [{"type": "text", "text": "\n".join(x["text"] for x in c)}]
            n += 1
    return n


# ----------------------------------------------------------------------------- episode records

@dataclass
class StepRec:
    index: int                      # position in agent_steps.jsonl (0-based)
    step: Any                       # the logged step number
    request_messages: List[Dict[str, Any]]
    enable_thinking: bool
    token_ids: Optional[List[int]]  # sampled completion ids (None for pre-RL episodes)
    prompt_len: Optional[int]       # logged (cua22_rl.prompt_len, else usage.prompt_tokens)
    prompt_sha1: Optional[str]
    completion_len: Optional[int]   # len(token_ids) or usage.completion_tokens
    finish_reason: Optional[str]
    model: Optional[str]            # response.model
    terminal: Optional[str]
    reasoning: str = ""
    content: str = ""
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_names: List[str] = field(default_factory=list)
    vllm_logprobs: Optional[List[float]] = None   # choices[0].logprobs.content[*].logprob (diagnostics only)

    @property
    def total_len(self) -> Optional[int]:
        if self.prompt_len is None or self.completion_len is None:
            return None
        return self.prompt_len + self.completion_len


@dataclass
class Episode:
    result_dir: str
    tools: List[Dict[str, Any]]
    steps: List[StepRec]

    @property
    def terminal_index(self) -> Optional[int]:
        for s in reversed(self.steps):
            if s.terminal in TERMINALS:
                return s.index
        return None


def _step_from_record(i: int, rec: Dict[str, Any]) -> Optional[StepRec]:
    if not rec.get("attempts"):
        return None
    att = rec["attempts"][-1]
    resp = att.get("response") or {}
    ch = (resp.get("choices") or [{}])[0] or {}
    usage = resp.get("usage") or rec.get("usage") or {}
    rl = resp.get("cua22_rl") or {}
    tok = ch.get("token_ids")
    req = rec.get("request") or {}
    ctk = ((req.get("extra_body") or {}).get("chat_template_kwargs") or {})
    tcs = rec.get("tool_calls") or None
    lpc = (ch.get("logprobs") or {}).get("content") if isinstance(ch.get("logprobs"), dict) else None
    vlp = [x.get("logprob") for x in lpc] if lpc else None
    return StepRec(
        index=i, step=rec.get("step", i), request_messages=att.get("request_messages") or [],
        enable_thinking=bool(ctk.get("enable_thinking", True)),
        token_ids=[int(t) for t in tok] if tok is not None else None,
        prompt_len=rl.get("prompt_len", usage.get("prompt_tokens")),
        prompt_sha1=rl.get("prompt_sha1"),
        completion_len=len(tok) if tok is not None else usage.get("completion_tokens"),
        finish_reason=ch.get("finish_reason") or rec.get("finish_reason"),
        model=resp.get("model"), terminal=rec.get("terminal"),
        reasoning=rec.get("reasoning") or "", content=rec.get("content") or "", tool_calls=tcs,
        tool_names=[(tc.get("function") or tc).get("name") for tc in (tcs or [])], vllm_logprobs=vlp)


def load_episode(result_dir: str) -> Episode:
    static = json.load(open(os.path.join(result_dir, "agent_request_static.json")))
    steps = []
    with open(os.path.join(result_dir, "agent_steps.jsonl")) as f:
        for line in f:
            if not line.strip():
                continue
            s = _step_from_record(len(steps), json.loads(line))
            if s is not None:
                s.index = len(steps)
                steps.append(s)
    return Episode(result_dir=result_dir, tools=static["tools"], steps=steps)


# ----------------------------------------------------------------------------- selection

def truncate_keep(s: StepRec, max_tokens: int, max_completion: int) -> Optional[int]:
    """P5 build item 5 (opt-in --truncate-over-long): an over-long step is trained on its first N completion tokens
    instead of being skipped. None when the step is within both caps (nothing is cut; such a step is encoded exactly as
    without the option), else N = min(max_completion, max_tokens - prompt_len) (N < 1: no room, still dropped)."""
    if s.total_len is None:
        return None
    if s.completion_len <= max_completion and s.total_len <= max_tokens:
        return None
    return min(max_completion, max_tokens - s.prompt_len)


def eligible_steps(ep: Episode, max_tokens: int, max_completion: int, skips: Optional[Dict[str, int]] = None,
                   truncate: bool = False) -> List[int]:
    """Steps within the caps. truncate (P5, default off): a step over a cap stays eligible when its first
    truncate_keep(...) >= 1 completion tokens fit; counted as <reason>_truncated instead of <reason>."""
    out = []
    for s in ep.steps:
        why = None
        if s.total_len is None:
            why = "no_length_in_log"
        elif s.completion_len > max_completion:
            why = "completion_cap"
        elif s.total_len > max_tokens:
            why = "token_cap"
        if why and truncate and why != "no_length_in_log" and (truncate_keep(s, max_tokens, max_completion) or 0) >= 1:  # p5
            why += "_truncated"  # p5
            if skips is not None:  # p5
                skips[why] = skips.get(why, 0) + 1  # p5
            out.append(s.index)  # p5
            continue  # p5
        if why:
            if skips is not None:
                skips[why] = skips.get(why, 0) + 1
            continue
        out.append(s.index)
    return out


def select_steps(ep: Episode, K: int, rng: random.Random, eligible: Sequence[int]) -> List[int]:
    """Terminal step (if eligible) + uniform random from the other eligible steps; sorted indices."""
    el = list(eligible)
    if K <= 0 or not el:
        return []
    t = ep.terminal_index
    chosen = [t] if t is not None and t in el else []
    rest = [i for i in el if i not in chosen]
    need = min(K, len(el)) - len(chosen)
    chosen += rng.sample(rest, need) if need > 0 else []
    return sorted(chosen)


def ipw_weights(eligible: Sequence[int], selected: Sequence[int], K: int, terminal_index: Optional[int]
                ) -> Dict[int, float]:  # ipw
    """P5 IPW (opt-in --step-ipw, p5pilot2): inverse inclusion probability of every selected step under
    select_steps (terminal if eligible + uniform without replacement, |S| = min(K, E), E = #eligible).
      terminal eligible:   terminal pi = 1 -> w 1;  other pi = (min(K,E)-1)/(E-1) -> w (E-1)/(min(K,E)-1)
      terminal ineligible: every step pi = min(K,E)/E -> w E/min(K,E)
    E <= K: every w = 1. E = 1: w 1. K = 1 with an eligible terminal: only the terminal is ever selected (w 1; the
    other steps have pi = 0 and cannot be reweighted: a step that is selected anyway raises). Then
    E[sum_{i in S} w_i f_i] = sum_{i in eligible} f_i (Horvitz-Thompson; tests/test_p5_ipw.py checks it)."""  # ipw
    el = list(eligible)  # ipw
    E = len(el)  # ipw
    n = min(int(K), E)  # ipw
    t_in = terminal_index is not None and terminal_index in set(el)  # ipw
    out: Dict[int, float] = {}  # ipw
    for i in selected:  # ipw
        if i not in set(el):  # ipw
            raise ValueError(f"selected step {i} is not eligible")  # ipw
        if t_in and i == terminal_index:  # ipw
            out[i] = 1.0  # ipw
        elif t_in:  # ipw
            if n - 1 < 1:  # ipw
                raise ValueError("non-terminal step selected with min(K, E) - 1 = 0 picks")  # ipw
            out[i] = (E - 1) / (n - 1)  # ipw
        else:  # ipw
            out[i] = E / n  # ipw
    return out  # ipw


# ----------------------------------------------------------------------------- token weights

class Specials:
    def __init__(self, tok):
        c = tok.convert_tokens_to_ids
        self.think_open, self.think_close, self.im_end = c("<think>"), c("</think>"), c("<|im_end|>")
        self.tool_call = c("<tool_call>")
        eos = {self.im_end}
        e = getattr(tok, "eos_token_id", None)
        if isinstance(e, int):
            eos.add(e)
        try:
            eos.add(c("<|endoftext|>"))
        except Exception:  # noqa: BLE001
            pass
        self.eos = eos


def completion_weights(completion: Sequence[int], think_close: int, reasoning_weight: float,
                       think_open_in_prompt: bool = True) -> List[float]:
    """0.4 up to and including the first </think>, 1.0 after (§1.1)."""
    try:
        k = list(completion).index(think_close)
    except ValueError:
        return [reasoning_weight if think_open_in_prompt else 1.0] * len(completion)
    return [reasoning_weight] * (k + 1) + [1.0] * (len(completion) - k - 1)


def forced_toolcall_index(completion: Sequence[int], think_close: int, tool_call: int) -> Optional[int]:
    """Contract C4: with tool_choice="required" the server FORCES <tool_call> right after </think> (vLLM logs
    logprob ~0 there, while the policy itself puts ~-23 on it and prefers "\n\n"). That token is not a policy
    choice: it gets loss weight 0 and is left out of approx-KL and anchor-KL (both use weight == 1.0 tokens).
    Returns its position in the completion, or None. token_ids are never modified."""
    try:
        k = list(completion).index(think_close)
    except ValueError:
        return None
    return k + 1 if k + 1 < len(completion) and completion[k + 1] == tool_call else None


def count_suspect_forced(vllm_lp: Optional[Sequence[float]], hf_lp: Sequence[float], forced_pos: Optional[int] = None,
                         vllm_max: float = -1e-6, hf_min: float = -10.0) -> int:
    """C4 diagnostic: tokens with vLLM logprob > -1e-6 and HF logprob < -10 (other forced tokens), excluding the
    already-masked forced <tool_call>. Aligned on the completion prefix (an appended EOS has no vLLM logprob)."""
    if not vllm_lp:
        return 0
    n = 0
    for i, (v, h) in enumerate(zip(vllm_lp, hf_lp)):
        if i != forced_pos and v is not None and v > vllm_max and h < hf_min:
            n += 1
    return n


# ----------------------------------------------------------------------------- encoding

@dataclass
class Item:
    """One trained step. batch: input_ids/attention_mask/mm_token_type_ids/pixel_values/image_grid_thw/labels [1,T];
    weights [1,T] (0 outside the completion)."""
    batch: Dict[str, torch.Tensor]
    weights: torch.Tensor
    meta: Dict[str, Any]


class Drop(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def request_sample(ep: Episode, s: StepRec) -> Dict[str, Any]:
    msgs = H.normalize_messages(s.request_messages, image_root=ep.result_dir)
    join_tool_text_parts(msgs)
    return {"tools": ep.tools, "messages": msgs}


def retokenized_completion(enc, sample: Dict[str, Any], s: StepRec, sp: Specials) -> List[int]:
    """Completion ids rebuilt from the logged text (tests / smokes only)."""
    tok = enc.tok
    kw = dict(tools=sample["tools"], tokenize=False, enable_thinking=s.enable_thinking)
    p = tok.apply_chat_template(sample["messages"], add_generation_prompt=True, **kw)
    tgt = {"role": "assistant", "content": s.content, "reasoning_content": s.reasoning, "tool_calls": s.tool_calls}
    full = tok.apply_chat_template(sample["messages"] + H.normalize_messages([tgt]), add_generation_prompt=False, **kw)
    if not full.startswith(p):
        raise Drop("retokenize_not_prefix")
    comp = full[len(p):]
    end = comp.find("<|im_end|>")
    if end < 0:
        raise Drop("retokenize_no_im_end")
    ids = tok(comp[:end + len("<|im_end|>")], add_special_tokens=False)["input_ids"]
    # The policy emits "</think><tool_call>" with nothing between (36/36 fixture steps); the template renders
    # "</think>\n\n<tool_call>" when the message text is empty. Drop that one rendered "\n\n" token.
    tc = tok.convert_tokens_to_ids("<tool_call>")
    if sp.think_close in ids:
        k = ids.index(sp.think_close)
        if k + 2 < len(ids) and ids[k + 2] == tc and tok.decode([ids[k + 1]]) == "\n\n":
            del ids[k + 1]
    return ids


def encode_step(enc, ep: Episode, s: StepRec, sp: Specials, reasoning_weight: float = 0.4,
                retokenize: bool = False, expect_model: Optional[str] = None, append_eos: bool = True,
                trunc_keep: Optional[int] = None) -> Item:
    """Rebuild step s as a training item; raises Drop(reason) on any parity / content problem.
    trunc_keep (P5, default None = off): keep only the first trunc_keep completion tokens (truncate_keep()); the cut
    item has no appended EOS and its weights are computed on the kept tokens."""
    if expect_model is not None and s.model != expect_model:
        raise Drop("model_mismatch", f"{s.model} != {expect_model}")
    if s.prompt_len is None:
        raise Drop("no_parity_ref")
    try:  # img: an unreadable / corrupt screenshot is a Drop, not a crash (p5pilot u15: PIL OSError on a PNG)
        sample = request_sample(ep, s)  # img
        p = enc.encode_prompt(sample, enable_thinking=s.enable_thinking)  # img
    except (OSError, SyntaxError) as e:  # img (PIL: UnidentifiedImageError / truncated / bad stream = OSError)
        raise Drop("image_unreadable", f"{ep.result_dir} step {s.index}: {type(e).__name__}: {e}")  # img
    pids = p["input_ids"][0].tolist()
    if len(pids) != int(s.prompt_len):
        raise Drop("parity_len", f"{len(pids)} != {s.prompt_len}")
    if s.prompt_sha1 is not None and prompt_sha1(pids) != s.prompt_sha1:
        raise Drop("parity_sha1")
    n_eos_appended = 0
    if retokenize:
        comp = retokenized_completion(enc, sample, s, sp)
    else:
        if s.token_ids is None:
            raise Drop("no_token_ids")
        comp = list(s.token_ids)
        if append_eos and comp and comp[-1] not in sp.eos and (s.finish_reason or "") != "length":
            comp.append(sp.im_end)   # the EOS was sampled; some servers leave it out of token_ids
            n_eos_appended = 1
    n_cut = 0  # p5
    if trunc_keep is not None and len(comp) > trunc_keep:  # p5
        if trunc_keep < 1:  # p5
            raise Drop("truncate_no_room")  # p5
        n_cut = len(comp) - trunc_keep  # p5
        comp = comp[:trunc_keep]  # p5
        n_eos_appended = 0  # p5: an appended EOS is the last token, so any cut removes it
    if not comp:
        raise Drop("empty_completion")
    think_open = s.enable_thinking and sp.think_open in pids[-4:]
    w = completion_weights(comp, sp.think_close, reasoning_weight, think_open)
    forced = forced_toolcall_index(comp, sp.think_close, sp.tool_call)
    if forced is not None:
        w[forced] = 0.0
    P, C = len(pids), len(comp)
    ids = torch.tensor(pids + comp, dtype=torch.long)[None]
    labels = torch.full_like(ids, IGNORE)
    labels[0, P:] = ids[0, P:]
    weights = torch.zeros(ids.shape, dtype=torch.float32)
    weights[0, P:] = torch.tensor(w, dtype=torch.float32)
    batch = {k: v for k, v in p.items()}
    batch["input_ids"] = ids
    batch["attention_mask"] = torch.ones_like(ids)
    if "mm_token_type_ids" in p:
        batch["mm_token_type_ids"] = torch.cat([p["mm_token_type_ids"], torch.zeros((1, C), dtype=p["mm_token_type_ids"].dtype)], 1)
    batch["labels"] = labels
    n_rea = sum(1 for x in w if 0.0 < x < 1.0)
    meta = {"result_dir": ep.result_dir, "step_index": s.index, "step": s.step, "prompt_len": P, "completion_len": C,
            "n_action_tokens": sum(1 for x in w if x == 1.0), "n_reasoning_tokens": n_rea, "weight_sum": float(sum(w)),
            "terminal": s.terminal, "n_eos_appended": n_eos_appended, "retokenized": bool(retokenize),
            "forced_pos": forced, "n_forced_toolcall_masked": int(forced is not None),
            "vllm_logprobs": None if retokenize else (s.vllm_logprobs[:C] if n_cut and s.vllm_logprobs else s.vllm_logprobs),  # p5
            "trunc_keep": trunc_keep if n_cut else None, "n_truncated_tokens": n_cut}  # p5
    return Item(batch=batch, weights=weights, meta=meta)
