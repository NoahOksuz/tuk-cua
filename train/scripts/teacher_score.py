#!/usr/bin/env python
"""Teacher scoring with vLLM 0.34 (offline LLM API) -> teacher files for scripts/distill.py; and a top-k probe.

The teacher prefills the student's exact token ids (TokensPrompt + images) once with max_tokens=1 and returns
  --mode topk     : prompt_logprobs=k  (teacher's own top-k at each scored row; cap = --max-logprobs, -1 = vocab)
  --mode student  : prompt_logprob_token_ids = the student's top-K ids per row (vLLM gathers on GPU, numpy out)
Only rows from prompt_logprob_start (= first labelled position - 1) are scored, so the system prompt, tools and
image tokens cost prefill only, never logprob serialisation.

  python scripts/teacher_score.py --teacher Hcompany/Holo4-27B-NVFP4 --rollouts runs/rollouts --out runs/teacher --k 64
  python scripts/teacher_score.py --teacher Hcompany/Holo-3.1-0.8B --probe --ks 1,20,100,1000,10000 --out runs/probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch

from cuatrain import encode as E
from cuatrain import modeling as M


def collapse_image_pads(ids, pad_id):
    """[.., pad x n, ..] -> [.., pad, ..] per image (vLLM re-expands from the image itself)."""
    out, prev = [], None
    for t in ids:
        if t == pad_id and prev == pad_id:
            continue
        out.append(t)
        prev = t
    return out


def score(llm, ids, images, start, k=None, cand=None, pad_id=None, collapse=True):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    send = collapse_image_pads(ids, pad_id) if collapse else ids
    shift = len(ids) - len(send)
    kw = dict(max_tokens=1, prompt_logprob_start=start, detokenize=False)  # index in the expanded prompt
    if cand is not None:
        kw["prompt_logprob_token_ids"] = cand
    else:
        kw["prompt_logprobs"] = k
    t0 = time.time()
    out = llm.generate(TokensPrompt(prompt_token_ids=send, multi_modal_data={"image": images}),
                       SamplingParams(**kw), use_tqdm=False)[0]
    dt = time.time() - t0
    return out, dt


def to_teacher_file(out, ids, positions, k):
    """prompt_logprobs (list of dict id->Logprob | None, one per prompt token) -> dense arrays at positions."""
    pl = out.prompt_logprobs
    assert len(pl) == len(ids), (len(pl), len(ids))
    N = len(positions)
    tid = torch.full((N, k), -1, dtype=torch.int32)
    tlp = torch.full((N, k), -float("inf"))
    tok = torch.empty(N)
    for i, p in enumerate(positions.tolist()):
        d = pl[p]
        items = sorted(d.items(), key=lambda kv: kv[1].rank)
        top = [(t, lp.logprob) for t, lp in items if lp.rank <= k][:k]
        for j, (t, lp) in enumerate(top):
            tid[i, j], tlp[i, j] = t, lp
        tok[i] = d[ids[p]].logprob
    return {"input_ids": torch.tensor(ids), "positions": positions, "topk_ids": tid, "topk_logprobs": tlp,
            "token_logprob": tok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--rollouts", default=None, help="dir of *.pt {input_ids, labels, images}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--mode", choices=["topk", "student"], default="topk")
    ap.add_argument("--max-logprobs", type=int, default=4096)  # -1 = vocab: preallocates batched_tokens x 248320 x 4 B at init
    ap.add_argument("--max-model-len", type=int, default=24576)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048,
                    help="prompt-logprob scoring materialises [batched tokens x 248,320] fp32 logits: 1 GB per 1024")
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--ks", default="1,20,100,1000")
    ap.add_argument("--token-ids-ks", default=None, help="K list for prompt_logprob_token_ids (default: --ks)")
    ap.add_argument("--target-tokens", type=int, default=16000)
    ap.add_argument("--no-collapse-pads", dest="collapse_pads", action="store_false",
                    help="vLLM 0.34 re-expands every <|image_pad|> of a TokensPrompt, so collapsing is required")
    ap.add_argument("--kv-cache-dtype", default="auto")
    ap.add_argument("--enforce-eager", action="store_true")
    a = ap.parse_args()
    from transformers import AutoProcessor
    from vllm import LLM
    path = M.resolve_model_path(a.teacher)
    proc = AutoProcessor.from_pretrained(path)
    enc = E.Encoder(proc)
    pad_id = enc.tok.convert_tokens_to_ids("<|image_pad|>")
    llm = LLM(model=path, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
              max_logprobs=a.max_logprobs, limit_mm_per_prompt={"image": 5, "video": 0},
              enable_prefix_caching=True, kv_cache_dtype=a.kv_cache_dtype, enforce_eager=a.enforce_eager,
              max_num_seqs=4, max_num_batched_tokens=a.max_num_batched_tokens)
    if a.probe:
        from scripts.sft import build_fake
        import psutil
        s = build_fake(enc, a.target_tokens, 1, seed=7)[0]
        b = enc.encode(s, loss_on="last")
        ids = b["input_ids"][0].tolist()
        lab = b["labels"][0]
        positions = (lab[1:] != E.IGNORE).nonzero()[:, 0] + 1
        start = int(positions[0]) - 1
        images = E.collect_images(s["messages"])
        res = {"seq_tokens": len(ids), "scored_rows": len(positions), "runs": []}
        # alignment: does vLLM see the same expanded ids?
        out, dt = score(llm, ids, images, start, k=1, pad_id=pad_id, collapse=a.collapse_pads)
        res["vllm_prompt_len"] = len(out.prompt_token_ids)
        res["ids_identical"] = list(out.prompt_token_ids) == ids
        for k in [int(x) for x in a.ks.split(",") if x]:
            rss0 = psutil.Process().memory_info().rss
            try:
                out, dt = score(llm, ids, images, start, k=k, pad_id=pad_id, collapse=a.collapse_pads)
                n_entries = sum(len(d) for d in out.prompt_logprobs if d)
                res["runs"].append({"api": "prompt_logprobs", "k": k, "ok": True, "s": round(dt, 3),
                                    "entries": n_entries, "rss_delta_mb": (psutil.Process().memory_info().rss - rss0) >> 20})
            except Exception as e:
                res["runs"].append({"api": "prompt_logprobs", "k": k, "ok": False, "err": str(e)[:300]})
            print(json.dumps(res["runs"][-1]), flush=True)
        for K in [int(x) for x in (a.token_ids_ks or a.ks).split(",") if x]:
            cand = np.random.default_rng(0).integers(0, 248000, size=(len(ids) - 1 - start, K)).astype(np.int32)
            cand[:, 0] = np.array(ids[start + 1:], dtype=np.int32)
            try:
                out, dt = score(llm, ids, images, start, cand=cand, pad_id=pad_id, collapse=a.collapse_pads)
                m = out.prompt_token_id_logprobs
                res["runs"].append({"api": "prompt_logprob_token_ids", "K": K, "ok": True, "s": round(dt, 3),
                                    "shape": list(np.asarray(m).shape)})
            except Exception as e:
                res["runs"].append({"api": "prompt_logprob_token_ids", "K": K, "ok": False, "err": str(e)[:300]})
            print(json.dumps(res["runs"][-1]), flush=True)
        # consistency: actual-token logprob from both APIs at the scored rows
        out1, _ = score(llm, ids, images, start, k=1, pad_id=pad_id, collapse=a.collapse_pads)
        cand = np.array(ids[start + 1:], dtype=np.int32)[:, None]
        out2, _ = score(llm, ids, images, start, cand=cand, pad_id=pad_id, collapse=a.collapse_pads)
        lp1 = np.array([out1.prompt_logprobs[p][ids[p]].logprob for p in positions.tolist()])
        lp2 = np.asarray(out2.prompt_token_id_logprobs)[positions.numpy() - start - 1, 0]
        res["api_consistency_max_abs"] = float(np.abs(lp1 - lp2).max())
        res["teacher_mean_token_logprob"] = float(lp1.mean())
        print("PROBE", json.dumps(res), flush=True)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        return

    os.makedirs(a.out, exist_ok=True)
    for f in sorted(os.listdir(a.rollouts)):
        r = torch.load(os.path.join(a.rollouts, f))
        ids = r["input_ids"].tolist()
        lab = r["labels"]
        positions = (lab[1:] != E.IGNORE).nonzero()[:, 0] + 1
        # Optional teacher-native prefix (e.g. rendered with Holo4's own template: empty <think> blocks in history,
        # its system-turn additions). It must end with the same target tokens; rows are aligned from the end.
        if r.get("teacher_input_ids") is not None:
            tids = r["teacher_input_ids"].tolist()
            off = len(tids) - len(ids)
            assert tids[int(positions[0]) + off:] == ids[int(positions[0]):], "teacher ids must end with the target"
            stud_ids, ids, positions = ids, tids, positions + off
        start = int(positions[0]) - 1
        images = [E.load_image(p) for p in r["images"]]
        if a.mode == "topk":
            out, dt = score(llm, ids, images, start, k=a.k, pad_id=pad_id, collapse=a.collapse_pads)
            t = to_teacher_file(out, ids, positions, a.k)
        else:
            cand = r["student_topk_ids"].numpy().astype(np.int32)  # [rows from start, K]
            out, dt = score(llm, ids, images, start, cand=cand, pad_id=pad_id, collapse=a.collapse_pads)
            m = torch.from_numpy(np.asarray(out.prompt_token_id_logprobs))
            rows = positions - start - 1
            t = {"input_ids": torch.tensor(ids), "positions": positions, "topk_ids": r["student_topk_ids"][rows].int(),
                 "topk_logprobs": m[rows], "token_logprob": None}
        if r.get("teacher_input_ids") is not None:  # store against the student's sequence
            t["input_ids"], t["positions"] = torch.tensor(stud_ids), positions - off
        torch.save(t, os.path.join(a.out, f))
        print(f"{f}: {len(ids)} tokens, {len(positions)} rows, {dt:.2f}s", flush=True)


if __name__ == "__main__":
    main()
