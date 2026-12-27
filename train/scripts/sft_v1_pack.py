#!/usr/bin/env python
"""Pack an SFT mix for another training host: rewrite every image path under ~/cua22/ to <dest>/files/<same
relative path> (bytes copied unchanged), write the file list for rsync, and estimate each sample's sequence length
(text tokens of the student-template render + image tokens from the processor's smart_resize) so a memory test can
use the longest samples.

  ~/cua22/envs/train/bin/python scripts/sft_v1_pack.py --mix ~/cua22/p2/mix_v1/pilot.jsonl \
      --dest /path/to/cua22/p2/pack/pilot --out ~/cua22/p2/pack/pilot [--n-longest 48]
  rsync -a --files-from=<out>/files.txt ~/cua22/ <host>:<dest>/files/
Writes <out>/{mix.jsonl, files.txt, lengths.json, longest.jsonl}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROOT = os.path.expanduser("~/cua22") + "/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", required=True)
    ap.add_argument("--dest", required=True, help="absolute pack dir on the TARGET host")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-longest", type=int, default=48)
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from cuatrain import holo_format as H
    from cuatrain import modeling as M
    proc = AutoProcessor.from_pretrained(M.resolve_model_path("Hcompany/Holo-3.1-4B"))
    ip = proc.image_processor
    factor = ip.patch_size * ip.merge_size
    mn = getattr(ip, "min_pixels", None) or ip.size.get("shortest_edge")
    mx = getattr(ip, "max_pixels", None) or ip.size.get("longest_edge")
    tok = proc.tokenizer
    os.makedirs(a.out, exist_ok=True)
    files, ntok_img, rows = set(), {}, []

    def rel(p):
        assert p.startswith(ROOT), p
        files.add(p[len(ROOT):])
        if p not in ntok_img:
            with Image.open(p) as im:
                w, h = im.size
            hh, ww = smart_resize(h, w, factor=factor, min_pixels=mn, max_pixels=mx)
            ntok_img[p] = (hh // factor) * (ww // factor)
        return os.path.join(a.dest, "files", p[len(ROOT):]), ntok_img[p]

    with open(a.mix) as f, open(os.path.join(a.out, "mix.jsonl"), "w") as g:
        for line in f:
            s = json.loads(line)
            n_img_tok = 0
            for m in s["messages"]:
                if isinstance(m.get("content"), list):
                    for c in m["content"]:
                        if c.get("type") == "image_url":
                            u = c["image_url"]["url"]
                            u = u[7:] if u.startswith("file://") else u
                            c["image_url"]["url"], n = rel(u)
                            n_img_tok += n
                        elif c.get("type") == "image":
                            c["image"], n = rel(c["image"])
                            n_img_tok += n
            g.write(json.dumps(s, ensure_ascii=False) + "\n")
            msgs = H.normalize_messages([dict(m) for m in s["messages"]])
            text = tok.apply_chat_template(msgs, tools=s["tools"], tokenize=False,
                                           **{"enable_thinking": True, **(s.get("chat_template_kwargs") or {})})
            n_text = len(tok(text, add_special_tokens=False)["input_ids"])
            rows.append({"sample_id": s["sample_id"], "kind": s["meta"]["kind"],
                         "seq_tokens_est": n_text - text.count("<|image_pad|>") + n_img_tok})
    with open(os.path.join(a.out, "files.txt"), "w") as f:
        f.write("\n".join(sorted(files)) + "\n")
    rows.sort(key=lambda r: -r["seq_tokens_est"])
    lens = [r["seq_tokens_est"] for r in rows]
    top = {r["sample_id"] for r in rows[:a.n_longest]}
    with open(os.path.join(a.out, "mix.jsonl")) as f, open(os.path.join(a.out, "longest.jsonl"), "w") as g:
        for line in f:
            if json.loads(line)["sample_id"] in top:
                g.write(line)
    rep = {"samples": len(rows), "files": len(files), "max": lens[0], "p99": lens[len(lens) // 100],
           "median": lens[len(lens) // 2], "mean": round(sum(lens) / len(lens), 1), "n_longest": a.n_longest,
           "longest_min": lens[min(a.n_longest, len(lens)) - 1], "top10": rows[:10]}
    json.dump(rep, open(os.path.join(a.out, "lengths.json"), "w"), indent=1)
    print("PACK", json.dumps({k: v for k, v in rep.items() if k != "top10"}), flush=True)


if __name__ == "__main__":
    main()
