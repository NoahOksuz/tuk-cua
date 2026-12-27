"""Tiny Holo-3.1 for the CPU dry run: the real 0.8B checkpoint cut to 4 text layers (3 linear + 1 full attention)
and 2 vision blocks; same tokenizer, processor, chat template, vocab, head dims and LoRA target names."""
import glob, os, shutil, sys
sys.path.insert(0, os.path.expanduser("~/cua22/build/train"))
import torch
from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
from cuatrain import modeling as M
src = M.resolve_model_path("Hcompany/Holo-3.1-0.8B")
out = os.path.expanduser("~/cua22/p2/dry/tiny")
cfg = AutoConfig.from_pretrained(src)
cfg.text_config.num_hidden_layers = 4
cfg.text_config.layer_types = cfg.text_config.layer_types[:4]
cfg.vision_config.depth = 2
m = Qwen3_5ForConditionalGeneration.from_pretrained(src, config=cfg, dtype=torch.float32, device_map="cpu")
m.save_pretrained(out, safe_serialization=True)
for f in os.listdir(src):
    if not f.endswith(".safetensors") and not f.endswith(".json.index") and f not in ("config.json",) and "safetensors" not in f:
        if os.path.isfile(os.path.join(src, f)) and not os.path.exists(os.path.join(out, f)):
            shutil.copy(os.path.join(src, f), os.path.join(out, f))
print("tiny", out, sum(p.numel() for p in m.parameters()) / 1e6, "M params", sorted(os.listdir(out)))
