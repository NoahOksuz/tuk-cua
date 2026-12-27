"""Model loading for Qwen3.5 / Holo-3.1 students: LoRA or full FT, frozen vision, checkpointing, optimizers."""
from __future__ import annotations

import inspect
import os
import re
from typing import Any, Dict, List, Optional

import torch

# Text-model linear layers. Gated DeltaNet layers: linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj};
# full-attention layers: self_attn.{q,k,v,o}_proj; MLP: {gate,up,down}_proj. vLLM 0.34 packs
# in_proj_qkv+in_proj_z -> in_proj_qkvz and in_proj_b+in_proj_a -> in_proj_ba (packed_modules_mapping), so
# LoRA on any of these is loadable there. in_proj_b/a (rank-limited 16-wide outputs) are left out by default.
LORA_TEXT_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)$"


def resolve_model_path(name: str) -> str:
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    return snapshot_download(name, local_files_only=True)


def kernel_status() -> Dict[str, Any]:
    """Which implementation transformers bound for each Gated DeltaNet op (package kernel vs torch fallback)."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    st: Dict[str, Any] = {}
    for name in ["causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
                 "torch_recurrent_gated_delta_rule"]:
        fn = getattr(M, name, None)
        if fn is None:
            st[name] = "missing"
            continue
        try:
            nl = inspect.getclosurevars(fn).nonlocals
            impl = nl.get("implementation")
            st[name] = (f"{impl.__module__}.{impl.__name__}" if nl.get("is_new_implementation") else "TORCH FALLBACK")
        except Exception as e:  # decorator layout changed
            st[name] = f"unknown ({e})"
    for mod in ["fla", "causal_conv1d", "bitsandbytes", "flash_attn"]:
        try:
            m = __import__(mod)
            st[f"pkg:{mod}"] = getattr(m, "__version__", "installed")
        except Exception as e:
            st[f"pkg:{mod}"] = f"not importable ({type(e).__name__})"
    return st


def load_student(name: str, mode: str = "lora", lora_r: int = 64, lora_alpha: int = 128, lora_dropout: float = 0.0,
                 train_vision: bool = False, grad_ckpt: bool = True, attn: str = "sdpa",
                 dtype: torch.dtype = torch.bfloat16, device: str = "cuda", lora_targets: str = LORA_TEXT_TARGETS,
                 train_embeddings: bool = False, lora_fp32: bool = False, load_4bit: bool = False):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    path = resolve_model_path(name)
    qkw = {}
    if load_4bit:  # QLoRA (sft9b_v1 fallback, 2026-12-22): NF4 base for the LM linears only; off by default
        assert mode == "lora", "load_4bit needs mode lora"
        from transformers import BitsAndBytesConfig
        qkw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=[".*visual", "lm_head", "in_proj_a", "in_proj_b"])  # re.match from the start or suffix
    model = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=dtype, attn_implementation=attn,
                                                            device_map=device, low_cpu_mem_usage=True, **qkw)
    processor = AutoProcessor.from_pretrained(path)
    model.config.use_cache = False
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if mode == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, target_modules=lora_targets,
                         bias="none", task_type="CAUSAL_LM")
        # PEFT's default upcasts adapters to fp32, which turns every LoRA matmul into an fp32 GEMM plus fp32 casts of
        # the [T, H] activations (measured: +2.4 s of a 9.9 s step at 16k on 0.8B). bf16 adapters by default.
        model = get_peft_model(model, cfg, autocast_adapter_dtype=lora_fp32)
    elif mode == "full":
        for n, p in model.named_parameters():
            p.requires_grad_(True)
        if not train_vision:
            for n, p in model.named_parameters():
                if ".visual." in f".{n}" or n.startswith("model.visual"):
                    p.requires_grad_(False)
        if not train_embeddings:
            model.get_input_embeddings().weight.requires_grad_(False)  # tied with lm_head on 0.8B/4B
    else:
        raise ValueError(mode)
    model.train()  # from_pretrained returns eval mode, where HF skips gradient checkpointing
    return model, processor


def param_report(model) -> Dict[str, float]:
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total_M": tot / 1e6, "params_trainable_M": tr / 1e6}


def make_optimizer(model, kind: str = "adamw8bit", lr: float = 1e-5, wd: float = 0.0, betas=(0.9, 0.999)):
    params = [p for p in model.parameters() if p.requires_grad]
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas, fused=True)
    import bitsandbytes as bnb
    if kind == "adamw8bit":
        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=wd, betas=betas)
    if kind == "paged_adamw8bit":
        return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=wd, betas=betas)
    if kind == "paged_adamw":
        return bnb.optim.PagedAdamW(params, lr=lr, weight_decay=wd, betas=betas)
    raise ValueError(kind)


def make_optimizer_any(model, kind: str, lr: float, wd: float = 0.0, betas=(0.9, 0.999)):
    """Adds torchao options for pure-bf16 full fine-tuning: 'ao_adamw8bit_sr' / 'ao_adamw_sr' use bf16 stochastic
    rounding on the weight update, so small updates are not rounded away without an fp32 master copy."""
    if kind.startswith("ao_"):
        import torchao.optim as ao
        params = [p for p in model.parameters() if p.requires_grad]
        if kind == "ao_adamw8bit_sr":
            return ao.AdamW8bit(params, lr=lr, weight_decay=wd, betas=betas, bf16_stochastic_round=True)
        if kind == "ao_adamw_sr":
            return ao._AdamW(params, lr=lr, weight_decay=wd, betas=betas, bf16_stochastic_round=True)
        raise ValueError(kind)
    return make_optimizer(model, kind, lr, wd, betas)


def to_device(batch: Dict[str, Any], device="cuda") -> Dict[str, Any]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


class GPUStats:
    """Peak VRAM and a guard that aborts if someone else holds GPU memory."""

    def __init__(self, device: int = 0):
        self.dev = device

    def reset(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(self.dev)

    def peak_gb(self) -> float:
        return torch.cuda.max_memory_allocated(self.dev) / 2**30

    def reserved_gb(self) -> float:
        return torch.cuda.max_memory_reserved(self.dev) / 2**30

    @staticmethod
    def foreign_mib() -> Optional[int]:
        """MiB used by other processes (compute apps) per nvidia-smi; None if unavailable."""
        import subprocess
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return None
        me = os.getpid()
        tot = 0
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) != me:
                tot += int(parts[1]) if parts[1].isdigit() else 0
        return tot


def gpu_guard(max_foreign_mib: int = 600):
    max_foreign_mib = int(os.environ.get("CUA_GPU_GUARD_MIB", max_foreign_mib))  # raise when our own vLLM shares the GPU
    f = GPUStats.foreign_mib()
    if f is not None and f > max_foreign_mib:
        raise SystemExit(f"GPU busy: {f} MiB held by other processes -- aborting (laptop may be in use)")


def host_rss_gb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**30
