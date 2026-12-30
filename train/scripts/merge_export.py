#!/usr/bin/env python
"""Merge a LoRA adapter into its base and save a vLLM-loadable HF checkpoint; verify the merge.

  python scripts/merge_export.py --base Hcompany/Holo-3.1-4B --adapter runs/x/adapter --out runs/x/merged [--check]

Checks (--check):
  1. key set of the merged safetensors == key set of the base checkpoint (same names, shapes; vLLM's
     Qwen3_5ForConditionalGeneration weight mapper expects the HF names: model.language_model.*, model.visual.*;
     mtp.* tensors are preserved from the base unless --drop-mtp is passed)
  2. per-module weight check: W_merged == cast(W_base_fp32 + scale * B_fp32 @ A_fp32), max abs err reported
vLLM-side check: scripts/vllm_check.py --model <out> compares vLLM prompt_logprobs to HF on the same ids.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from cuatrain import modeling as M

COPY = ["chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json",
        "added_tokens.json", "special_tokens_map.json"]


def st_keys(d):
    from safetensors import safe_open
    out = {}
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[k] = tuple(h.get_slice(k).get_shape())
    return out


def extract_mtp_tensors(base_dir: str) -> dict:
    from safetensors import safe_open
    mtp = {}
    for f in sorted(glob.glob(os.path.join(base_dir, "*.safetensors"))):
        with safe_open(f, framework="pt", device="cpu") as h:
            for k in h.keys():
                if k.startswith("mtp."):
                    mtp[k] = h.get_tensor(k)
    return mtp


def attach_mtp_tensors(out_dir: str, mtp: dict) -> int:
    """Write preserved mtp.* tensors into out_dir, updating single-file or sharded safetensors cleanly."""
    if not mtp:
        return 0
    from safetensors.torch import load_file, save_file
    idx_path = os.path.join(out_dir, "model.safetensors.index.json")
    single_path = os.path.join(out_dir, "model.safetensors")
    if os.path.exists(idx_path):
        shard = "model-mtp.safetensors"
        save_file(mtp, os.path.join(out_dir, shard), metadata={"format": "pt"})
        idx = json.load(open(idx_path))
        wmap = idx.setdefault("weight_map", {})
        extra_bytes = 0
        for k, t in mtp.items():
            wmap[k] = shard
            extra_bytes += t.numel() * t.element_size()
        meta = idx.setdefault("metadata", {})
        if "total_size" in meta and isinstance(meta["total_size"], (int, float)):
            meta["total_size"] = int(meta["total_size"]) + extra_bytes
        json.dump(idx, open(idx_path, "w"), indent=2)
    elif os.path.exists(single_path):
        tensors = load_file(single_path)
        tensors.update(mtp)
        save_file(tensors, single_path, metadata={"format": "pt"})
    else:
        save_file(mtp, os.path.join(out_dir, "model-mtp.safetensors"), metadata={"format": "pt"})
    return len(mtp)


def merge_layerwise_fp32(pm, target_dtype: torch.dtype):
    """Merge each LoRA module in FP32 and cast only that module's weight back to target_dtype.

    Avoids BF16 rounding of the low-rank delta while keeping peak RAM at ~1x target_dtype instead of FP32.
    """
    n_merged = 0
    with torch.no_grad():
        for mod in pm.modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                w = mod.base_layer.weight.detach().float()
                a = mod.lora_A["default"].weight.detach().float()
                b = mod.lora_B["default"].weight.detach().float()
                s = float(mod.scaling["default"])
                w.add_(b @ a, alpha=s)
                mod.base_layer.weight.data.copy_(w.to(dtype=target_dtype))
                n_merged += 1
    return pm.unload(), n_merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--merge-dtype", default="layerwise_fp32",
                    choices=["layerwise_fp32", "float32", "bfloat16"],
                    help="layerwise_fp32 (default): load base in --dtype, accumulate each LoRA delta in fp32 "
                         "(exact fp32 math at ~1x bf16 RAM); float32: full-model fp32; bfloat16: bf16 merge")
    ap.add_argument("--drop-mtp", action="store_true",
                    help="do not copy base mtp.* speculative-decoding tensors into the merged checkpoint")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration
    base_path = M.resolve_model_path(a.base)
    dt = getattr(torch, a.dtype)
    load_dt = dt if a.merge_dtype == "layerwise_fp32" else getattr(torch, a.merge_dtype)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(base_path, dtype=load_dt, device_map=a.device,
                                                           low_cpu_mem_usage=True)
    pm = PeftModel.from_pretrained(base, a.adapter)
    report = {"merge_dtype": a.merge_dtype, "target_dtype": a.dtype}
    errs = []
    if a.check:
        # Independent FP32 reference check on a sample of LoRA modules before merging
        for name, mod in pm.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                W = mod.base_layer.weight.detach().float().clone()
                A = mod.lora_A["default"].weight.detach().float()
                B = mod.lora_B["default"].weight.detach().float()
                s = float(mod.scaling["default"])
                errs.append((name, (W + s * (B @ A)).to(dt).float()))
                if len(errs) >= 6:
                    break
    if a.merge_dtype == "layerwise_fp32":
        merged, n_merged = merge_layerwise_fp32(pm, dt)
        report["lora_modules_merged"] = n_merged
    else:
        merged = pm.merge_and_unload()
        if load_dt != dt:
            merged = merged.to(dt)
    if a.check:
        mods = dict(merged.named_modules())
        report["weight_check_max_abs_err"] = max(
            float((mods[n.replace("base_model.model.", "")].weight.detach().float() - ref).abs().max())
            for n, ref in errs) if errs else 0.0
        report["weight_check_modules"] = [n for n, _ in errs]
    os.makedirs(a.out, exist_ok=True)
    merged.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
    mtp_count = 0
    if not a.drop_mtp:
        mtp = extract_mtp_tensors(base_path)
        mtp_count = attach_mtp_tensors(a.out, mtp)
    report["mtp_tensors_preserved"] = mtp_count
    for f in COPY:
        src = os.path.join(base_path, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(a.out, f))
    cfg_path = os.path.join(a.out, "config.json")
    cfg = json.load(open(cfg_path))
    if (cfg.get("dtype") or cfg.get("torch_dtype")) != a.dtype:
        cfg["dtype"] = a.dtype
        json.dump(cfg, open(cfg_path, "w"), indent=2)
    report["saved_architectures"] = cfg.get("architectures")
    report["saved_dtype"] = cfg.get("dtype") or cfg.get("torch_dtype")
    if a.check:
        kb, km = st_keys(base_path), st_keys(a.out)
        if a.drop_mtp:
            kb = {k: v for k, v in kb.items() if not k.startswith("mtp.")}
        missing = set(kb) - set(km)
        tied_dedup = bool(cfg.get("tie_word_embeddings")) and ("lm_head.weight" in missing)
        if tied_dedup:
            missing.discard("lm_head.weight")
        report["tied_lm_head_deduped"] = tied_dedup
        report["keys_base"] = len(kb)
        report["keys_merged"] = len(km)
        report["keys_missing_in_merged"] = sorted(missing)[:20]
        report["keys_extra_in_merged"] = sorted(set(km) - set(kb))[:20]
        report["shape_mismatches"] = [k for k in set(kb) & set(km) if kb[k] != km[k]][:20]
    print("MERGE_REPORT", json.dumps(report, indent=1))
    json.dump(report, open(os.path.join(a.out, "merge_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
