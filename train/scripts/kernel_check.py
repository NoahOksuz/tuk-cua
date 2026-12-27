#!/usr/bin/env python
"""Gated DeltaNet kernel check on this GPU: fla / causal-conv1d vs the transformers torch fallbacks.

For each op: max abs diff of outputs and input grads (fp32 reference = torch fallback in fp32), and fwd+bwd time
at the Qwen3.5 shapes (0.8B: 16 v-heads x 128; 4B: 32 v-heads x 128) for T tokens.
  python scripts/kernel_check.py --T 16384 --heads 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.nn.functional as F

from cuatrain import modeling as Mo


def bench(fn, iters=3):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=16384)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--dk", type=int, default=128)
    ap.add_argument("--torch-T", type=int, default=4096, help="T for the (slow, memory-hungry) torch fallback")
    a = ap.parse_args()
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    res = {"kernels": Mo.kernel_status(), "gpu": torch.cuda.get_device_name(), "cap": torch.cuda.get_device_capability()}
    dev, bf = "cuda", torch.bfloat16
    torch.manual_seed(0)

    # ---------------- gated delta rule (chunked, training path)
    fast = M.torch_chunk_gated_delta_rule
    ref = getattr(fast, "__wrapped__", None)

    def inputs(T, dtype):
        H, D = a.heads, a.dk
        q = torch.randn(1, T, H, D, device=dev, dtype=dtype, requires_grad=True)
        k = torch.randn(1, T, H, D, device=dev, dtype=dtype, requires_grad=True)
        v = torch.randn(1, T, H, D, device=dev, dtype=dtype, requires_grad=True)
        g = (-F.softplus(torch.randn(1, T, H, device=dev))).requires_grad_(True)
        beta = torch.rand(1, T, H, device=dev, dtype=dtype).requires_grad_(True)
        return q, k, v, g, beta

    def run(fn, x):
        q, k, v, g, beta = x
        o, _ = fn(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        return o

    Tc = a.torch_T
    x = inputs(Tc, bf)
    o_fast = run(fast, x)
    o_fast.float().pow(2).sum().backward()
    g_fast = [t.grad.clone() for t in x]
    xr = [t.detach().float().requires_grad_(True) for t in x]
    o_ref = run(ref, xr)
    o_ref.pow(2).sum().backward()
    res["gdn_check_T"] = Tc
    res["gdn_fwd_max_abs_err"] = float((o_fast.float() - o_ref).abs().max())
    res["gdn_fwd_ref_scale"] = float(o_ref.abs().max())
    res["gdn_grad_rel_err"] = [float((gf.float() - xr_.grad).norm() / (xr_.grad.norm() + 1e-9)) for gf, xr_ in zip(g_fast, xr)]

    def fwdbwd(fn, T, dtype):
        xx = inputs(T, dtype)
        def f():
            for t in xx:
                t.grad = None
            run(fn, xx).float().sum().backward()
        return f

    torch.cuda.reset_peak_memory_stats()
    res[f"gdn_fla_fwdbwd_s@T={a.T}"] = round(bench(fwdbwd(fast, a.T, bf)), 4)
    res[f"gdn_fla_peak_gb@T={a.T}"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    torch.cuda.reset_peak_memory_stats()
    res[f"gdn_torch_fwdbwd_s@T={Tc}"] = round(bench(fwdbwd(ref, Tc, bf), iters=1), 4)
    res[f"gdn_torch_peak_gb@T={Tc}"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res[f"gdn_fla_fwdbwd_s@T={Tc}"] = round(bench(fwdbwd(fast, Tc, bf)), 4)

    # ---------------- causal conv1d (training path)
    cfast = M.causal_conv1d_fn
    cref = getattr(cfast, "__wrapped__", cfast)
    C = a.heads * a.dk * 3 if a.heads == 16 else (16 * 128 * 2 + 32 * 128)  # q,k,v channels
    xs = torch.randn(1, C, a.T, device=dev, dtype=bf, requires_grad=True)
    w = torch.randn(C, 4, device=dev, dtype=bf, requires_grad=True)
    yf = cfast(xs, w, None, activation="silu")
    yr = cref(xs.detach().float(), w.detach().float(), None, activation="silu")
    res["conv_fwd_max_abs_err"] = float((yf.float() - yr).abs().max())

    def convfb(fn):
        def f():
            xs.grad = None
            w.grad = None
            fn(xs, w, None, activation="silu").float().sum().backward()
        return f

    res[f"conv_kernel_fwdbwd_ms@T={a.T}"] = round(1000 * bench(convfb(cfast)), 3)
    res[f"conv_torch_fwdbwd_ms@T={a.T}"] = round(1000 * bench(convfb(cref)), 3)
    print("KERNEL_CHECK", json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
