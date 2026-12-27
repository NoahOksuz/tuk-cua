"""Losses computed on selected positions only, with the LM head applied in checkpointed chunks.

Full-sequence logits are never materialised: at 16k tokens x 248,320 vocab they would be 7.9 GB in
bf16 (15.9 GB fp32). We run the backbone, gather the hidden states at the positions that predict a
trained token, and apply lm_head + loss per chunk under torch.utils.checkpoint, so peak extra memory
is ~chunk x V x 4 bytes (512 x 248k x 4 = 0.5 GB) whatever the number of trained tokens.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IGNORE = -100


def _chunked(hidden: torch.Tensor, weight: torch.Tensor, fn: Callable, extras: Dict[str, torch.Tensor],
             chunk: int = 512) -> torch.Tensor:
    """sum over chunks of fn(logits_chunk_fp32, **extras_chunk) -> scalar sum."""
    total = hidden.new_zeros((), dtype=torch.float32)
    n = hidden.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        ex = {k: v[s:e] for k, v in extras.items()}

        def f(h, w, *vals, _keys=tuple(ex.keys())):
            logits = F.linear(h, w).float()
            return fn(logits, **dict(zip(_keys, vals)))

        if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
            total = total + checkpoint(f, hidden[s:e], weight, *ex.values(), use_reentrant=False)
        else:
            total = total + f(hidden[s:e], weight, *ex.values())
    return total


# ----------------------------------------------------------------------------- per-chunk fns

def _ce_sum(logits, target):
    return F.cross_entropy(logits, target, reduction="sum")


def _token_logprob_sum_fn(logits, target, weight_):
    """sum_i weight_i * log p(target_i)  (used by GRPO/PG with per-token weights)."""
    lp = torch.log_softmax(logits, -1).gather(-1, target[:, None])[:, 0]
    return (lp * weight_).sum()


def _topk_kl_fn(logits, t_ids, t_lp, valid, tail: bool = True, target=None, t_tok_lp=None, rkl_weight: float = 0.0):
    """Forward KL(teacher || student) on the teacher's top-k support.

    tail=True: exact KL over the partition {top-k tokens} + {everything else} (one "rest" bucket),
    which keeps the teacher's leftover mass instead of renormalising it away.
    tail=False: KL between the two distributions renormalised over the top-k ids.
    valid masks padded top-k slots (ids < 0)."""
    s_lp_full = torch.log_softmax(logits, -1)
    ids = t_ids.clamp_min(0).long()
    s_lp = s_lp_full.gather(-1, ids)
    t_lp = t_lp.float()
    neg = torch.finfo(torch.float32).min / 4
    if tail:
        p_t = t_lp.exp() * valid
        kl = (p_t * (t_lp - s_lp)).sum(-1)
        rest_t = (1.0 - p_t.sum(-1)).clamp_min(1e-8)
        rest_s = (1.0 - (s_lp.exp() * valid).sum(-1)).clamp_min(1e-8)
        kl = kl + rest_t * (rest_t.log() - rest_s.log())
    else:
        t_n = torch.where(valid > 0, t_lp, neg)
        s_n = torch.where(valid > 0, s_lp, neg)
        t_n = t_n - torch.logsumexp(t_n, -1, keepdim=True)
        s_n = s_n - torch.logsumexp(s_n, -1, keepdim=True)
        kl = (t_n.exp() * (t_n - s_n) * valid).sum(-1)
    out = kl.sum()
    if rkl_weight and target is not None:
        # sampled-token reverse KL as a policy gradient (on-policy distillation): reward_t = log pT(y_t) - log pS(y_t)
        s_tok = s_lp_full.gather(-1, target[:, None])[:, 0]
        adv = (t_tok_lp.float() - s_tok).detach()
        out = out - rkl_weight * (adv * s_tok).sum()
    return out


# ----------------------------------------------------------------------------- public API

def lm_head_weight(model) -> torch.Tensor:
    head = model.get_output_embeddings()
    return head.weight


def backbone_hidden(model, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Final-norm hidden states [B, T, H] from the multimodal backbone (no lm_head)."""
    kw = {k: v for k, v in batch.items() if k in (
        "input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids", "position_ids",
        "pixel_values_videos", "video_grid_thw")}
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    out = inner.model(**kw, use_cache=False)
    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def select_predicting(hidden: torch.Tensor, labels: torch.Tensor):
    """Hidden states at positions t-1 for every labelled token t; returns (h[N,H], targets[N], (b,t) idx)."""
    lab = labels[:, 1:]
    mask = lab != IGNORE
    b, t = mask.nonzero(as_tuple=True)
    return hidden[:, :-1][b, t], lab[b, t], (b, t + 1)


def _wce_sum(logits, target, weight_):
    return (F.cross_entropy(logits, target, reduction="none") * weight_).sum()


def _wce_parts(logits, target, weight_, act_):
    """[weighted CE sum, CE sum over action tokens, CE sum over the other tokens]; only [0] carries a gradient."""
    ce = F.cross_entropy(logits, target, reduction="none")
    d = ce.detach()
    return torch.stack([(ce * weight_).sum(), (d * act_).sum(), (d * (1 - act_)).sum()])


def sft_loss(model, batch, chunk: int = 512, weights: Optional[torch.Tensor] = None, norm: str = "tokens",
             parts: bool = False):
    """Mean token cross-entropy over labelled tokens. weights (shape = labels, e.g. encode(...)["loss_weights"]):
    per-token loss weights; norm 'tokens' divides the weighted sum by the number of labelled tokens (an action
    token keeps exactly the gradient it has without weights), 'weights' divides by the sum of the weights.
    parts=True (with weights) returns (loss, n, info): info = unweighted CE sums and token counts for the action
    tokens (weight 1.0) and the other (reasoning) tokens, for logging."""
    h = backbone_hidden(model, batch)
    hs, tgt, (b, t) = select_predicting(h, batch["labels"])
    n = max(int(tgt.numel()), 1)
    if weights is None:
        loss_sum = _chunked(hs, lm_head_weight(model), _ce_sum, {"target": tgt}, chunk)
        return loss_sum / n, n
    w = weights.to(hs.device)[b, t].float()
    den = n if norm == "tokens" else max(float(w.sum()), 1e-6)
    if not parts:
        loss_sum = _chunked(hs, lm_head_weight(model), _wce_sum, {"target": tgt, "weight_": w}, chunk)
        return loss_sum / den, n
    act = (w == 1.0).float()
    v = _chunked(hs, lm_head_weight(model), _wce_parts, {"target": tgt, "weight_": w, "act_": act}, chunk)
    n_act = int(act.sum())
    info = {"act_ce_sum": float(v[1]), "rea_ce_sum": float(v[2]), "n_act": n_act, "n_rea": int(tgt.numel()) - n_act}
    return v[0] / den, n, info


def token_logprobs(model, batch, chunk: int = 512, weights: Optional[torch.Tensor] = None):
    """sum_t w_t log p(y_t) over labelled tokens (w defaults to 1). weights shape = labels shape."""
    h = backbone_hidden(model, batch)
    hs, tgt, (b, t) = select_predicting(h, batch["labels"])
    w = torch.ones_like(tgt, dtype=torch.float32) if weights is None else weights[b, t].float()
    return _chunked(hs, lm_head_weight(model), _token_logprob_sum_fn, {"target": tgt, "weight_": w}, chunk), tgt.numel()


@torch.no_grad()
def per_token_logprobs(model, batch, chunk: int = 512):
    """log p(y_t) per labelled token, flattened in (b, t) order -- for GRPO old-policy ratios."""
    h = backbone_hidden(model, batch)
    hs, tgt, _ = select_predicting(h, batch["labels"])
    out = []
    W = lm_head_weight(model)
    for s in range(0, hs.shape[0], chunk):
        lg = F.linear(hs[s:s + chunk], W).float()
        out.append(torch.log_softmax(lg, -1).gather(-1, tgt[s:s + chunk, None])[:, 0])
    return torch.cat(out) if out else hs.new_zeros(0)


def distill_topk_kl(model, batch, teacher_ids: torch.Tensor, teacher_lp: torch.Tensor, tail: bool = True,
                    chunk: int = 256, teacher_tok_lp: Optional[torch.Tensor] = None, rkl_weight: float = 0.0):
    """teacher_ids/teacher_lp: [N, k] for the N labelled tokens in (b, t) order (ids < 0 = padding)."""
    h = backbone_hidden(model, batch)
    hs, tgt, _ = select_predicting(h, batch["labels"])
    assert teacher_ids.shape[0] == hs.shape[0], (teacher_ids.shape, hs.shape)
    valid = (teacher_ids >= 0).float()
    extras = {"t_ids": teacher_ids.to(hs.device), "t_lp": teacher_lp.to(hs.device), "valid": valid.to(hs.device)}
    if rkl_weight:
        extras.update(target=tgt, t_tok_lp=teacher_tok_lp.to(hs.device))
    fn = lambda logits, **ex: _topk_kl_fn(logits, tail=tail, rkl_weight=rkl_weight, **ex)
    kl_sum = _chunked(hs, lm_head_weight(model), fn, extras, chunk)
    n = max(hs.shape[0], 1)
    return kl_sum / n, n
