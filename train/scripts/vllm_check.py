#!/usr/bin/env python
"""Load a (merged) checkpoint in vLLM 0.34 and compare its prompt logprobs with HF transformers on the same
multimodal token ids. Run the HF half first (writes a reference file), then the vLLM half, in separate processes,
so the two never share the 8 GB GPU:

  python scripts/vllm_check.py --model runs/merged --phase hf   --ref runs/merged/ref.pt
  python scripts/vllm_check.py --model runs/merged --phase vllm --ref runs/merged/ref.pt
Optionally --lora <adapter dir> for the vLLM phase: base + LoRA served by vLLM's LoRA path (no merge).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
import torch.nn.functional as F

from cuatrain import encode as E
from cuatrain import losses as L
from cuatrain import modeling as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", choices=["hf", "vllm"], required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--target-tokens", type=int, default=8000)
    ap.add_argument("--gpu-util", type=float, default=0.75)
    ap.add_argument("--data", default=None, help="agent_steps result-dir glob: use a REAL agent step instead of the fake sample")
    ap.add_argument("--data-index", type=int, default=0)
    ap.add_argument("--compile", action="store_true", help="allow torch.compile/CUDA graphs (default eager: less RAM)")
    a = ap.parse_args()
    path = M.resolve_model_path(a.model)
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(path)
    enc = E.Encoder(proc)
    if a.data:
        from cuatrain import holo_format as H
        s = H.samples_from_glob(a.data)[a.data_index]
    else:
        from scripts.sft import build_fake
        s = build_fake(enc, a.target_tokens, 1, seed=11)[0]
    b = enc.encode(s, loss_on="last")
    ids = b["input_ids"][0].tolist()
    lab = b["labels"][0]
    positions = (lab[1:] != E.IGNORE).nonzero()[:, 0] + 1
    if a.phase == "hf":
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                                attn_implementation="sdpa")
        model.eval()
        bb = M.to_device({k: v for k, v in b.items() if torch.is_tensor(v)})
        with torch.no_grad():
            h = L.backbone_hidden(model, bb)
            hs, tgt, _ = L.select_predicting(h, bb["labels"])
            lp = torch.log_softmax(F.linear(hs, L.lm_head_weight(model)).float(), -1)
            tok_lp = lp.gather(-1, tgt[:, None])[:, 0].cpu()
            top1 = lp.argmax(-1).cpu()
        torch.save({"ids": ids, "positions": positions, "tok_lp": tok_lp, "top1": top1}, a.ref)
        print("HF ref saved", len(ids), "tokens", len(positions), "rows; mean lp", float(tok_lp.mean()))
        return
    ref = torch.load(a.ref)
    assert ref["ids"] == ids
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    kw = {}
    if a.lora:
        kw = dict(enable_lora=True, max_lora_rank=64, max_loras=1)
    llm = LLM(model=path, max_model_len=max(len(ids) + 256, 8192), gpu_memory_utilization=a.gpu_util,
              max_logprobs=20, limit_mm_per_prompt={"image": 5, "video": 0}, max_num_seqs=2,
              enforce_eager=not a.compile, **kw)
    images = E.collect_images(s["messages"])
    start = int(positions[0]) - 1
    req = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        req = LoRARequest("adapter", 1, a.lora)
    # vLLM 0.34 re-expands every <|image_pad|> in a TokensPrompt (measured: 12410 ids -> 18527 = +3 x 2039), so the
    # HF-expanded ids must be collapsed to one pad per image; vLLM's own expansion must give back the HF ids.
    from scripts.teacher_score import collapse_image_pads
    send = collapse_image_pads(ids, enc.tok.convert_tokens_to_ids("<|image_pad|>"))
    out = llm.generate(TokensPrompt(prompt_token_ids=send, multi_modal_data={"image": images}),
                       SamplingParams(max_tokens=1, prompt_logprobs=1, prompt_logprob_start=start,  # engine-side (expanded) index
                                      detokenize=False),
                       lora_request=req, use_tqdm=False)[0]
    same_ids = list(out.prompt_token_ids) == ids
    v_lp = torch.tensor([out.prompt_logprobs[p][ids[p]].logprob for p in positions.tolist()])
    v_top1 = torch.tensor([min(out.prompt_logprobs[p].items(), key=lambda kv: kv[1].rank)[0] for p in positions.tolist()])
    d = (v_lp - ref["tok_lp"]).abs()
    res = {"vllm_ids_identical": same_ids, "rows": len(positions), "max_abs_dlogp": float(d.max()),
           "mean_abs_dlogp": float(d.mean()), "top1_agreement": float((v_top1 == ref["top1"]).float().mean()),
           "hf_mean_lp": float(ref["tok_lp"].mean()), "vllm_mean_lp": float(v_lp.mean()), "lora": a.lora}
    torch.save({"v_lp": v_lp, "v_top1": v_top1}, a.ref + (".lora" if a.lora else "") + ".vllm.pt")
    print("VLLM_CHECK", json.dumps(res))
    json.dump(res, open(a.ref + (".lora" if a.lora else "") + ".vllm.json", "w"), indent=1)


if __name__ == "__main__":
    main()
