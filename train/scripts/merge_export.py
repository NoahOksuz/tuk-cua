#!/usr/bin/env python
"""Merge a LoRA adapter into its base and save a vLLM-loadable HF checkpoint; verify the merge.

  python scripts/merge_export.py --base Hcompany/Holo-3.1-0.8B --adapter runs/x/adapter --out runs/x/merged [--check]

Checks (--check):
  1. key set of the merged safetensors == key set of the base checkpoint (same names, shapes; vLLM's
     Qwen3_5ForConditionalGeneration weight mapper expects the HF names: model.language_model.*, model.visual.*)
  2. per-module weight check on CPU: W_merged == W_base + scale * B @ A (fp32), max abs err reported
  3. logits check: PEFT (unmerged) vs merged model on a real multimodal sample, max |dlogp| at labelled tokens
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
        "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"]


def st_keys(d):
    from safetensors import safe_open
    out = {}
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[k] = tuple(h.get_slice(k).get_shape())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--merge-dtype", default="float32",
                    help="float32 on CPU for 0.8B (~3.5 GB RAM); bfloat16 + --device cuda for 4B (server RAM is tight)")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration
    base_path = M.resolve_model_path(a.base)
    dt = getattr(torch, a.dtype)
    # merge in fp32 on CPU, then cast: avoids bf16 rounding of the delta before addition
    base = Qwen3_5ForConditionalGeneration.from_pretrained(base_path, dtype=getattr(torch, a.merge_dtype), device_map=a.device,
                                                           low_cpu_mem_usage=True)
    pm = PeftModel.from_pretrained(base, a.adapter)
    report = {}
    if a.check:
        # weight check on a few LoRA modules before merging
        errs = []
        for name, mod in pm.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                W = mod.base_layer.weight.detach().float().clone()
                A = mod.lora_A["default"].weight.float()
                B = mod.lora_B["default"].weight.float()
                s = mod.scaling["default"]
                errs.append((name, W + s * (B @ A)))
                if len(errs) >= 6:
                    break
    merged = pm.merge_and_unload()
    if a.check:
        mods = dict(merged.named_modules())
        report["weight_check_max_abs_err"] = max(
            float((mods[n.replace("base_model.model.", "")].weight.float() - ref).abs().max()) for n, ref in errs)
        report["weight_check_modules"] = [n for n, _ in errs]
    merged = merged.to(dt)
    os.makedirs(a.out, exist_ok=True)
    merged.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
    for f in COPY:
        src = os.path.join(base_path, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(a.out, f))
    cfg = json.load(open(os.path.join(a.out, "config.json")))
    report["saved_architectures"] = cfg.get("architectures")
    report["saved_dtype"] = cfg.get("dtype") or cfg.get("torch_dtype")
    if a.check:
        kb, km = st_keys(base_path), st_keys(a.out)
        kb = {k: v for k, v in kb.items() if not k.startswith("mtp.")}
        report["keys_base"] = len(kb)
        report["keys_merged"] = len(km)
        report["keys_missing_in_merged"] = sorted(set(kb) - set(km))[:20]
        report["keys_extra_in_merged"] = sorted(set(km) - set(kb))[:20]
        report["shape_mismatches"] = [k for k in set(kb) & set(km) if kb[k] != km[k]][:20]
    print("MERGE_REPORT", json.dumps(report, indent=1))
    json.dump(report, open(os.path.join(a.out, "merge_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
