#!/usr/bin/env python
"""P2 SFT-v1 format check: mix samples encode to exactly the layout the agent uses at inference.

  ~/cua22/envs/train/bin/python scripts/sft_v1_format_check.py --mix ~/cua22/p2/mix_v1/pilot.jsonl \
      --pools ~/cua22/p2/mix_v1 --n 12

Per sampled mix row (stratified by kind):
  1. cua22_traj render_check (the H7 check) with the student's own chat_template.jinja: generation prompt is a prefix
     of the full render, no reasoning in history, #<|image_pad|> == meta.n_images_in_prompt, one think block in the
     target, ends with <|im_end|>;
  2. layout: <= 3 images, the last user message is an <observation> with one image, system prompt == the student's
     protocol-P inference prompt up to the date line, tools identical, thinking on;
  3. token-exact against inference: len(Encoder.encode_prompt(sample)) with the training processor ==
     usage.prompt_tokens that the student's vLLM reported for the same request -- for student steps the logged
     agent step itself (agent_steps.jsonl), for teacher steps the prefilter request (same messages, student server);
  4. loss mask: trained tokens == the target turn only; with --reasoning-weight the action/reasoning split.
Writes <mix>_format_check.json; exit 1 on any failure.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.expanduser("~/cua22/build/orchestrate"))

DATE_RE = re.compile(r"The current date is [^.\n]*\.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--n", type=int, default=12, help="samples per kind")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reasoning-weight", type=float, default=0.4)
    a = ap.parse_args()
    from transformers import AutoProcessor
    from cua22_traj import render_check as R
    from cuatrain import encode as E
    from cuatrain import holo_format as H
    from cuatrain import modeling as M
    from scripts.sft_v1_mix import inference_static

    path = M.resolve_model_path("Hcompany/Holo-3.1-4B")
    proc = AutoProcessor.from_pretrained(path)
    enc = E.Encoder(proc)
    tpl = R.load_template(os.path.join(path, "chat_template.jinja"))
    ref = inference_static()
    ref_sys = DATE_RE.sub("DATE", ref["system_prompt"])
    eps = {}
    for line in open(os.path.join(a.pools, "episodes.jsonl")):
        e = json.loads(line)
        eps[e["key"]] = e
    pf = {}
    pfp = os.path.join(a.pools, "prefilter", "results.jsonl")
    if os.path.exists(pfp):
        for line in open(pfp):
            r = json.loads(line)
            if r.get("prompt_tokens"):
                pf[r["sample_id"]] = r["prompt_tokens"]
    by = collections.defaultdict(list)
    for line in open(a.mix):
        s = json.loads(line)
        by[s["meta"]["kind"]].append(s)
    rng = random.Random(a.seed)
    rows, fails = [], 0
    for kind, ss in sorted(by.items()):
        cand = ss
        if kind == "teacher":   # prefer steps the prefilter already sent to the student (token-exact check)
            cand = [s for s in ss if s["sample_id"] in pf] or ss
        for raw in rng.sample(cand, min(a.n, len(cand))):
            row = {"sample_id": raw["sample_id"], "kind": kind, "problems": []}
            pr = R.check_sample(tpl, raw)
            row["problems"] += pr
            msgs = raw["messages"]
            n_img = sum(1 for m in msgs if isinstance(m.get("content"), list)
                        for c in m["content"] if c.get("type") in ("image", "image_url"))
            row["images"] = n_img
            if n_img > 3:
                row["problems"].append(f"{n_img} images > 3")
            last_user = [m for m in msgs[:-1] if m["role"] == "user"][-1]
            if not (isinstance(last_user["content"], list) and "<observation>" in json.dumps(last_user["content"])
                    and sum(c.get("type") in ("image", "image_url") for c in last_user["content"]) == 1):
                row["problems"].append("last user message is not an observation with one image")
            if kind != "grounding":
                if DATE_RE.sub("DATE", msgs[0]["content"]) != ref_sys:
                    row["problems"].append("system prompt != inference prompt (modulo date)")
            if raw["tools"] != ref["tools"]:
                row["problems"].append("tools != inference tools")
            if not (raw.get("chat_template_kwargs") or {}).get("enable_thinking"):
                row["problems"].append("thinking off")
            if True:
                import tempfile
                with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
                    f.write(json.dumps(raw) + "\n")
                s = H.samples_from_traj_jsonl(f.name)[0]
                os.unlink(f.name)
            # generation prompt = the request without the target turn, exactly as vLLM tokenizes it
            p = enc.encode_prompt({**s, "messages": s["messages"][:-1]})
            n_prompt = int(p["input_ids"].shape[1])
            b = enc.encode(s, reasoning_weight=a.reasoning_weight)
            T = int(b["input_ids"].shape[1])
            if not bool((b["input_ids"][0][:n_prompt] == p["input_ids"][0]).all()):
                same_but_last = bool((b["input_ids"][0][:n_prompt - 1] == p["input_ids"][0][:-1]).all())
                if kind == "grounding" and same_but_last:
                    # H7-identical grounding target "<think>\n\n</think>": "\n\n" is one token, the inference
                    # prompt ends "<think>", "\n". Only the empty think block is affected; image, prompt and
                    # action tokens match.
                    row["note"] = "empty-think token boundary (as H7)"
                else:
                    row["problems"].append("training ids do not start with the inference prompt ids")
            row.update(prompt_tokens_train=n_prompt, seq_tokens=T, trained_tokens=b["n_loss_tokens"],
                       action_tokens=b["n_action_tokens"])
            # trained tokens decode to exactly the target turn of the render (after the last "assistant\n")
            lab = b["labels"][0]
            trained = enc.tok.decode(b["input_ids"][0][lab != E.IGNORE].tolist())
            tail = enc.render(s).rsplit("<|im_start|>assistant\n", 1)[1].rstrip("\n")
            if trained != tail:
                row["problems"].append("loss mask != target turn")
            ref_n = None
            if kind != "grounding" and raw["meta"].get("role") == "student":
                e = eps[raw["meta"]["episode"]]
                for line in open(os.path.join(e["task_dir"], "agent_steps.jsonl")):
                    st = json.loads(line)
                    if st["step"] == raw["meta"]["step"]:
                        ref_n = (st.get("usage") or {}).get("prompt_tokens")
                        row["ref"] = "logged student step"
                        break
            elif raw["sample_id"] in pf:
                ref_n = pf[raw["sample_id"]]
                row["ref"] = "prefilter request to the student server"
            row["prompt_tokens_inference"] = ref_n
            if ref_n is not None and ref_n != n_prompt:
                row["problems"].append(f"prompt tokens train {n_prompt} != inference {ref_n}")
            fails += bool(row["problems"])
            rows.append(row)
            print(json.dumps(row), flush=True)
    rep = {"checked": len(rows), "failed": fails,
           "token_exact_checked": sum(1 for r in rows if r.get("prompt_tokens_inference") is not None),
           "token_exact_equal": sum(1 for r in rows if r.get("prompt_tokens_inference") is not None
                                    and r["prompt_tokens_inference"] == r["prompt_tokens_train"]),
           "rows": rows}
    out = a.mix[:-6] + "_format_check.json"
    json.dump(rep, open(out, "w"), indent=1)
    print("FORMAT_CHECK", json.dumps({k: v for k, v in rep.items() if k != "rows"}), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
