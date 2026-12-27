"""P4 RL loss: group-relative policy gradient on per-step items (research/p4_rl_plan.md §1.1, §4.4, §5.1).

README (WS-3)
-------------
    A_i    = (R_i - mean_g R) / s                    s = 0.5 (computed by WS-4 reward.py; checked here: sums to 0)
    l_step = sum_t w_t log pi(y_t | request) / sum_t w_t        (step_norm token, P5: / C, a constant)
    L      = -(1/N_traj) sum_i A_i (1/|S_i|) sum_{step in S_i} l_step
Each step is one forward + backward of  -c * sum_t w_t log p  with  c = A_i / (|S_i| N_traj sum_t w_t), so the
accumulated gradient is exactly grad L (micro-batch 1). One AdamW step per update, LoRA only, fp32 adapter weights
(the bf16 trap, §1.3: a 1e-5 step is below half a bf16 rounding step for ~73% of M1's LoRA-A weights).

Also here: approx-KL between the pre- and post-step policy on action tokens (§4.4 step 5), the anchor KL(M1 || theta)
on M1's cached top-k (§5.1), LoRA dtype checks, snapshot / restore for a reverted step.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from . import losses as L

ADV_SCALE = 0.5


# ----------------------------------------------------------------------------- advantages / coefficients

def group_advantages(rewards: Sequence[float], scale: float = ADV_SCALE) -> List[float]:
    """Mean-centred, fixed scale, no per-group std (§1.2). Reference implementation (WS-4 owns the real one)."""
    if not rewards:
        return []
    m = sum(rewards) / len(rewards)
    return [(r - m) / scale for r in rewards]


def check_group_advantages(advs: Sequence[float], tol: float = 1e-4) -> bool:
    return abs(sum(advs)) <= tol * max(1, len(advs))


def step_coef(adv: float, n_sel: int, n_traj: int, weight_sum: float, step_norm: str = "nsel", K: int = 0,
              token_divisor: float = 0.0) -> float:
    """c = A / (D * N_traj * sum_t w_t).  step_norm "nsel" (default, plan §1.1): D = |S_i| (steps selected from this
    trajectory).  step_norm "const" (recipe v2, user-approved 2026-12-16): D = K for every trajectory, so a step's push no
    longer grows when its trajectory is short (a 3-step and a 10-step trajectory with equal A get equal per-step c).
    step_norm "token" (P5, research/p5_rl_strategy.md §2.2, opt-in): c = A / (K * N_traj * C) with a constant C
    (token_divisor, the mean step weight sum near M1) instead of the step's own sum_t w_t: every token carries the same
    weight whatever the length of its step (DAPO token-level loss / Dr. GRPO). For a step with sum_t w_t = C it equals
    const; in general token = const * sum_t w_t / C."""
    if n_sel <= 0 or n_traj <= 0 or weight_sum <= 0:
        return 0.0
    if step_norm == "const":
        if K <= 0:
            raise ValueError("step_norm const needs K > 0")
        return adv / (K * n_traj * weight_sum)
    if step_norm == "token":   # p5
        if K <= 0:   # p5
            raise ValueError("step_norm token needs K > 0")   # p5
        if not token_divisor > 0:   # p5
            raise ValueError("step_norm token needs token_divisor > 0")   # p5
        return adv / (K * n_traj * token_divisor)   # p5
    if step_norm != "nsel":
        raise ValueError(f"unknown step_norm {step_norm!r}")
    return adv / (n_sel * n_traj * weight_sum)


def step_coef_ipw(adv: float, ipw_w: float, n_traj: int, ipw_divisor: float, token_divisor: float) -> float:  # ipw
    """P5 IPW (opt-in --step-ipw, with --step-norm token only): c = A * w / (D * N_traj * C), w = the step's inverse
    inclusion probability (rl_samples.ipw_weights), D = --ipw-divisor (replaces K; calibrated so that the mean |c| per
    update equals the token loss's without IPW), C = --token-divisor. Then E[sum_{S_i} c] over the step selection is
    A * (sum over ALL eligible steps of the trajectory) / (D * N_traj * C): every step of every trajectory carries
    the same expected weight, whatever the trajectory's length."""  # ipw
    if n_traj <= 0:  # ipw
        return 0.0  # ipw
    if not ipw_divisor > 0 or not token_divisor > 0:  # ipw
        raise ValueError("step_coef_ipw needs ipw_divisor > 0 and token_divisor > 0")  # ipw
    if not ipw_w > 0:  # ipw
        raise ValueError(f"ipw weight must be > 0, got {ipw_w}")  # ipw
    return adv * ipw_w / (ipw_divisor * n_traj * token_divisor)  # ipw


# ----------------------------------------------------------------------------- log-probs

def weighted_logprob(model, batch: Dict[str, torch.Tensor], weights: torch.Tensor, chunk: int = 512
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(sum_t w_t log p(y_t) with grad, per-token log p detached [N], per-token weights [N]) over labelled tokens.
    The LM head runs in checkpointed chunks (losses._chunked): full logits are never materialised."""
    h = L.backbone_hidden(model, batch)
    hs, tgt, (b, t) = L.select_predicting(h, batch["labels"])
    w = weights.to(hs.device)[b, t].float()
    W = L.lm_head_weight(model)
    s = L._chunked(hs, W, L._token_logprob_sum_fn, {"target": tgt, "weight_": w}, chunk)
    with torch.no_grad():
        lp = token_logprobs_from_hidden(hs.detach(), W, tgt, chunk)
    return s, lp, w


@torch.no_grad()
def token_logprobs_from_hidden(hs: torch.Tensor, W: torch.Tensor, tgt: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    out = []
    for s in range(0, hs.shape[0], chunk):
        lg = F.linear(hs[s:s + chunk], W).float()
        out.append(torch.log_softmax(lg, -1).gather(-1, tgt[s:s + chunk, None])[:, 0])
    return torch.cat(out) if out else hs.new_zeros(0, dtype=torch.float32)


@torch.no_grad()
def score_tokens(model, batch: Dict[str, torch.Tensor], weights: torch.Tensor, chunk: int = 512):
    """(per-token log p, per-token weights) without grad."""
    h = L.backbone_hidden(model, batch)
    hs, tgt, (b, t) = L.select_predicting(h, batch["labels"])
    return token_logprobs_from_hidden(hs, L.lm_head_weight(model), tgt, chunk), weights.to(hs.device)[b, t].float()


def pg_step_loss(model, batch, weights, coef: float, chunk: int = 512):
    """loss = -coef * sum_t w_t log p (call .backward()); returns (loss, wlp_sum detached, per-token lp, per-token w)."""
    s, lp, w = weighted_logprob(model, batch, weights, chunk)
    return -coef * s, s.detach(), lp, w


def approx_kl(lp_before: Sequence[torch.Tensor], lp_after: Sequence[torch.Tensor],
              masks: Sequence[torch.Tensor], estimator: str = "k3") -> Optional[float]:
    """KL(before || after) estimated on the masked tokens (sampled from the before-policy).
    k3 (default, the gated value): mean of exp(d) - 1 - d with d = log p_after - log p_before; always >= 0.
    k1: mean of -d. Both are unbiased on fresh on-policy samples, but here the tokens are the ones the step was
    trained on: the step raises log p on positive-advantage tokens and lowers it on negative ones, which shifts k1 by a
    first-order term of either sign (measured on the tiny model: k1 = -0.62 after one large step). k3 only sees that
    shift at second order and cannot hide a large move behind a negative mean, so it is the conservative choice for the
    revert / calibration thresholds; k1 and mean |d| are reported next to it."""
    vals = []
    for a, b, m in zip(lp_before, lp_after, masks):
        m = m.bool().to(a.device)
        vals.append((b.float().to(a.device) - a.float())[m])
    if not vals:
        return None
    d = torch.cat(vals).double()
    if d.numel() == 0:
        return None
    if estimator == "k1":
        return float((-d).mean())
    if estimator == "abs":
        return float(d.abs().mean())
    return float((torch.expm1(d) - d).mean())


# ----------------------------------------------------------------------------- anchor KL (§5.1)

@torch.no_grad()
def topk_at_labels(model, batch, mask: torch.Tensor, k: int = 64, chunk: int = 256):
    """Reference top-k (ids int32 [n,k], logprobs fp32 [n,k]) at labelled positions where mask (per labelled token) is
    true. Used once to cache M1's distribution on the anchor set."""
    h = L.backbone_hidden(model, batch)
    hs, tgt, _ = L.select_predicting(h, batch["labels"])
    hs = hs[mask.bool().to(hs.device)]
    W = L.lm_head_weight(model)
    ids, lps = [], []
    for s in range(0, hs.shape[0], chunk):
        lp = torch.log_softmax(F.linear(hs[s:s + chunk], W).float(), -1)
        v, i = lp.topk(k, -1)
        ids.append(i.int().cpu())
        lps.append(v.cpu())
    if not ids:
        return torch.zeros(0, k, dtype=torch.int32), torch.zeros(0, k)
    return torch.cat(ids), torch.cat(lps)


@torch.no_grad()
def anchor_kl_sum(model, batch, mask: torch.Tensor, ref_ids: torch.Tensor, ref_lp: torch.Tensor, chunk: int = 256
                  ) -> Tuple[float, int]:
    """sum over masked labelled tokens of KL(ref || model) on the ref's top-k + one tail bucket (exact on that
    partition; a lower bound of the full KL). Returns (sum, n_tokens)."""
    h = L.backbone_hidden(model, batch)
    hs, _, _ = L.select_predicting(h, batch["labels"])
    hs = hs[mask.bool().to(hs.device)]
    assert hs.shape[0] == ref_ids.shape[0], (hs.shape, ref_ids.shape)
    if hs.shape[0] == 0:
        return 0.0, 0
    ids = ref_ids.to(hs.device).long()
    valid = (ids >= 0).float()
    v = L._chunked(hs, L.lm_head_weight(model), lambda lg, i, l, m: L._topk_kl_fn(lg, i, l, m, tail=True),
                   {"i": ids, "l": ref_lp.to(hs.device).float(), "m": valid}, chunk)
    return float(v), int(hs.shape[0])


# ----------------------------------------------------------------------------- LoRA params / optimizer

def lora_params(model) -> List[Tuple[str, torch.nn.Parameter]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def lora_dtype_report(model) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for n, p in lora_params(model):
        out[str(p.dtype)] = out.get(str(p.dtype), 0) + p.numel()
    return out


def assert_fp32_lora(model):
    ps = lora_params(model)
    assert ps, "no trainable parameters"
    bad = [n for n, p in ps if p.dtype != torch.float32]
    assert not bad, f"{len(bad)} trainable tensors are not fp32 (e.g. {bad[:3]}): the bf16 trap (§1.3)"
    non_lora = [n for n, _ in ps if "lora_" not in n]
    assert not non_lora, f"trainable non-LoRA params: {non_lora[:3]}"


def make_rl_optimizer(model, lr: float = 1e-5, betas=(0.9, 0.99), wd: float = 0.0):
    params = [p for _, p in lora_params(model)]
    fused = all(p.is_cuda for p in params)
    return torch.optim.AdamW(params, lr=lr, betas=tuple(betas), weight_decay=wd, **({"fused": True} if fused else {}))


def set_lr(opt, lr: float):
    for g in opt.param_groups:
        if torch.is_tensor(g["lr"]):
            g["lr"].fill_(lr)
        else:
            g["lr"] = lr


def grad_norm(model) -> float:
    """Global L2 norm of the LoRA gradients (pre-clip); inf / nan propagate."""
    sq = 0.0
    for _, p in lora_params(model):
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum())
    return math.sqrt(sq) if math.isfinite(sq) else float("nan")


def snapshot(model, opt) -> Dict[str, object]:
    """CPU copy of the LoRA weights and the optimizer state (for a reverted step)."""
    import copy
    w = {n: p.detach().to("cpu", copy=True) for n, p in lora_params(model)}
    st = opt.state_dict()
    st = {"state": {k: {kk: (vv.detach().to("cpu", copy=True) if torch.is_tensor(vv) else copy.deepcopy(vv))
                        for kk, vv in v.items()} for k, v in st["state"].items()},
          "param_groups": copy.deepcopy(st["param_groups"])}
    return {"weights": w, "opt": st}


def restore(model, opt, snap: Dict[str, object]):
    w = snap["weights"]
    with torch.no_grad():
        for n, p in lora_params(model):
            p.copy_(w[n].to(p.device))
    opt.load_state_dict(snap["opt"])


def changed_fraction(before: Dict[str, torch.Tensor], model, which: str = "lora_A") -> float:
    """Share of entries of the named LoRA matrices whose value changed (bit-level)."""
    ch = tot = 0
    for n, p in lora_params(model):
        if which in n:
            b = before[n]
            ch += int((p.detach().cpu() != b).sum())
            tot += b.numel()
    return ch / max(1, tot)
