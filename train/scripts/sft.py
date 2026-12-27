#!/usr/bin/env python
"""(a) SFT on multi-turn, multi-image Holo function-calling samples; loss only on assistant tokens.

Data: --data fake            -> synthetic Holo-format requests built with real OSWorld screenshots
      --data '<glob>'        -> every agent_steps.jsonl matched (one sample per model call)
Example (laptop, 0.8B LoRA, measuring):
  python scripts/sft.py --model Hcompany/Holo-3.1-0.8B --mode lora --steps 6 --target-tokens 16000 --out runs/sft.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from cuatrain import encode as E
from cuatrain import holo_format as H
from cuatrain import losses as L
from cuatrain import modeling as M


def build_fake(enc: E.Encoder, target_tokens: int, n: int, seed: int = 0):
    """Fake samples whose token length is close to target_tokens (grow history steps until reached)."""
    screens = H.find_screens()
    out = []
    for i in range(n):
        steps = 4
        while True:
            s = H.fake_trajectory_sample(screens[i * 7:] + screens, n_steps=steps, seed=seed + i)
            ids = enc.tok(enc.render(s), add_special_tokens=False)["input_ids"]
            # each image is one <|image_pad|> in text; add the expansion (n_img x tokens per image)
            n_img = sum(1 for m in s["messages"] if isinstance(m["content"], list) for c in m["content"] if c.get("type") == "image")
            approx = len(ids) + n_img * (enc_tokens_per_image(enc) - 1)
            if approx >= target_tokens or steps > 200:
                break
            steps += 2
        out.append(s)
    return out


_TPI = {}


def enc_tokens_per_image(enc: E.Encoder) -> int:
    if "v" not in _TPI:
        from PIL import Image
        im = Image.new("RGB", (1920, 1080))
        r = enc.proc.image_processor(images=[im], return_tensors="pt", **enc.img_kw)
        g = r["image_grid_thw"][0]
        _TPI["v"] = int(g.prod()) // (enc.proc.image_processor.merge_size ** 2)
    return _TPI["v"]


class WandB:
    """Optional Weights & Biases logging that can never stop training: online -> offline -> no-op on any failure.
    Logs scalars and the config only (no data, images, code or checkpoints)."""

    def __init__(self, project, name, config):
        self.run, self.errors = None, 0
        if not project:
            return
        os.environ.setdefault("WANDB_DISABLE_CODE", "true")
        try:
            import wandb
        except Exception as e:  # noqa: BLE001
            print(f"WANDB disabled (import failed: {type(e).__name__}: {e})", flush=True)
            return
        for mode in ([os.environ["WANDB_MODE"]] if os.environ.get("WANDB_MODE") else ["online", "offline"]):
            try:
                self.run = wandb.init(project=project, name=name, config=config, mode=mode, save_code=False,
                                      settings=wandb.Settings(init_timeout=120))
                print(f"WANDB {mode} run {getattr(self.run, 'url', None) or self.run.id}", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"WANDB init ({mode}) failed: {type(e).__name__}: {e}", flush=True)
        if self.run is None:
            print("WANDB disabled (no-op)", flush=True)

    def log(self, d, step):
        if self.run is None:
            return
        try:
            self.run.log(d, step=step)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            if self.errors <= 3 or self.errors % 100 == 0:
                print(f"WANDB log error #{self.errors}: {type(e).__name__}: {e}", flush=True)
            if self.errors >= 1000:
                self.run = None

    def summary(self, d):
        if self.run is None:
            return
        try:
            for k, v in d.items():
                self.run.summary[k] = v
        except Exception:  # noqa: BLE001
            pass

    def finish(self):
        if self.run is None:
            return
        try:
            self.run.finish()
        except Exception as e:  # noqa: BLE001
            print(f"WANDB finish error: {type(e).__name__}: {e}", flush=True)


def run_config(a, n_samples, lr, model):
    """Everything that defines the run, for the W&B config: args, code and data identity, memory settings."""
    import hashlib
    import subprocess
    cfg = {"args": vars(a), "lr_effective": lr, "n_samples": n_samples,
           "memory": {"micro_batch": 1, "grad_accum": a.grad_accum, "effective_batch": a.grad_accum,
                      "grad_ckpt": not a.no_grad_ckpt, "loss_chunk": a.chunk, "max_pixels": a.max_pixels,
                      "attn": a.attn, "optim": a.optim, "dtype": a.dtype, "lora_fp32": a.lora_fp32,
                      "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
           "params": M.param_report(model)}
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        cfg["train_git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                                                 text=True, timeout=10).stdout.strip()
        cfg["train_git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                                     cwd=here, capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    if os.path.isfile(a.data):
        h = hashlib.sha256()
        with open(a.data, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        cfg["data_sha256"] = h.hexdigest()
    try:
        import peft
        import transformers
        cfg["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
        if torch.cuda.is_available():
            cfg["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    if a.wandb_extra:
        try:
            cfg["extra"] = json.load(open(a.wandb_extra))
        except Exception as e:  # noqa: BLE001
            cfg["extra_error"] = f"{type(e).__name__}: {e}"
    return cfg


def save_ckpt(root: str, k: int, step: int, model, opt, keep: int) -> None:
    """<root>/ckpt-<k>: LoRA adapter (save_pretrained) + optimizer state + the next sample step."""
    import glob
    import shutil
    d = os.path.join(root, f"ckpt-{k:06d}")
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    torch.save({"step": step, "opt_step": k, "optimizer": opt.state_dict()}, os.path.join(tmp, "trainer_state.pt"))
    os.replace(tmp, d)
    for old in sorted(glob.glob(os.path.join(root, "ckpt-*[0-9]")))[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    print(f"checkpoint {d} (sample step {step})", flush=True)


def load_ckpt(d: str, model, opt) -> int:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(os.path.join(d, "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    assert not getattr(res, "unexpected_keys", None), res.unexpected_keys
    st = torch.load(os.path.join(d, "trainer_state.pt"), map_location="cpu", weights_only=False)
    opt.load_state_dict(st["optimizer"])
    return int(st["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    ap.add_argument("--mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--data", default="fake")
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--image-root", default=None, help="base dir for relative image paths in a .jsonl")
    ap.add_argument("--max-target-tokens", type=int, default=None,
                    help="drop samples whose trained tokens exceed this (e.g. very long teacher reasoning)")
    ap.add_argument("--target-tokens", type=int, default=16000)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--optim", default="adamw8bit", choices=["adamw", "adamw8bit", "paged_adamw8bit", "paged_adamw", "ao_adamw8bit_sr", "ao_adamw_sr"])
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-fp32", action="store_true")
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA: NF4 base (LM linears), bf16 LoRA; default off")
    ap.add_argument("--loss-on", default="last", choices=["last", "all"])
    ap.add_argument("--max-pixels", type=int, default=None)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--train-vision", action="store_true")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--show-mask", action="store_true")
    ap.add_argument("--save", default=None, help="save adapter / full model here at the end")
    # real training runs (P0 H7 canary): epochs over the data, shuffled, warmup + cosine schedule, quiet logging
    ap.add_argument("--epochs", type=float, default=0.0, help=">0: steps = epochs * len(samples) (overrides --steps)")
    ap.add_argument("--shuffle", type=int, default=None, help="shuffle samples with this seed (each epoch)")
    ap.add_argument("--schedule", choices=["const", "cosine"], default="const")
    ap.add_argument("--warmup", type=int, default=0, help="optimizer steps of linear warmup")
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--out", default=None, help="write measurements json here")
    # P2 SFT-v1 options (defaults keep the H7 behaviour)
    ap.add_argument("--reasoning-weight", type=float, default=None,
                    help="per-token loss weight on reasoning tokens (action tokens 1.0; see Encoder.token_weights). "
                         "Default: unweighted (H7)")
    ap.add_argument("--weight-norm", choices=["tokens", "weights"], default="tokens",
                    help="with --reasoning-weight: divide the weighted CE sum by #labelled tokens (action tokens keep "
                         "their H7 gradient) or by the weight sum")
    ap.add_argument("--device", default="cuda", help="cuda (default) or cpu (dry runs only)")
    ap.add_argument("--dtype", default="bfloat16", help="model dtype; float32 for CPU dry runs (no bf16 backward there)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="optimizer steps between checkpoints (<save>/ckpt-<k>: adapter + optimizer + step); 0 = end only")
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--guard-nonfinite", action="store_true",
                    help="skip the backward of a sample with a non-finite loss and an optimizer step with a non-finite "
                         "grad norm (logged NONFINITE); exit 3 after 3 non-finite samples in a row")
    ap.add_argument("--wandb-project", default=None, help="log to Weights & Biases (unset = off)")
    ap.add_argument("--wandb-run", default=None, help="W&B run name")
    ap.add_argument("--wandb-extra", default=None, help="JSON file merged into the W&B config (e.g. mix/dataset ids)")
    ap.add_argument("--log-opt-steps", action="store_true",
                    help="one OPT json line per optimizer step: mean sample loss of the window, grad norm, lr")
    ap.add_argument("--resume", default=None, help="checkpoint dir written by --save-every (same args otherwise)")
    ap.add_argument("--init-adapter", default=None,
                    help="start the LoRA from this adapter dir (adapter_model.safetensors, same r/targets) instead of "
                         "a fresh init; the optimizer starts fresh (P3 option B: continue from SFT-v1)")
    a = ap.parse_args()
    lr = a.lr or (1e-4 if a.mode == "lora" else 1e-5)

    cuda = a.device.startswith("cuda")
    if cuda:
        M.gpu_guard()
    else:  # CPU dry runs: the causal_conv1d / fla kernels are CUDA-only; make transformers bind its torch fallbacks
        for pkg in ("causal_conv1d", "fla"):
            sys.modules[pkg] = None
    torch.manual_seed(0)
    t0 = time.time()
    model, proc = M.load_student(a.model, mode=a.mode, lora_r=a.lora_r, lora_alpha=2 * a.lora_r,
                                 grad_ckpt=not a.no_grad_ckpt, attn=a.attn, train_vision=a.train_vision,
                                 lora_fp32=a.lora_fp32, device=a.device, dtype=getattr(torch, a.dtype),
                                 **({"load_4bit": True} if a.load_4bit else {}))
    print("kernels:", json.dumps(M.kernel_status()), flush=True)
    print("params:", M.param_report(model), f"load {time.time() - t0:.1f}s", flush=True)
    enc = E.Encoder(proc, max_pixels=a.max_pixels)
    if a.init_adapter:
        assert a.mode == "lora", "--init-adapter needs --mode lora"
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        acfg = json.load(open(os.path.join(a.init_adapter, "adapter_config.json")))
        assert int(acfg.get("r", a.lora_r)) == a.lora_r, (acfg.get("r"), a.lora_r)
        sd = load_file(os.path.join(a.init_adapter, "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, sd)
        assert not getattr(res, "unexpected_keys", None), res.unexpected_keys
        n_lora = sum(1 for k, _ in model.named_parameters() if "lora_" in k)
        print(f"init adapter {a.init_adapter}: {len(sd)} tensors loaded into {n_lora} LoRA params", flush=True)

    if a.data == "fake":
        samples = build_fake(enc, a.target_tokens, a.n_samples)
    elif a.data.endswith(".jsonl"):  # cua22_traj sft-holo output
        samples = H.samples_from_traj_jsonl(a.data, image_root=a.image_root)
    else:  # raw HoloAgent result dirs
        samples = H.samples_from_glob(a.data)
    print(f"{len(samples)} samples", flush=True)

    opt = M.make_optimizer_any(model, a.optim, lr=lr)
    if a.epochs > 0:
        a.steps = int(round(a.epochs * len(samples)))
    order = list(range(len(samples)))
    if a.shuffle is not None:
        import random as _r
        rng = _r.Random(a.shuffle)
        order = []
        while len(order) < a.steps:
            o = list(range(len(samples)))
            rng.shuffle(o)
            order += o
    n_opt = max(1, a.steps // a.grad_accum)
    import math as _m

    def lr_at(k):  # k = optimizer step index
        if a.warmup and k < a.warmup:
            return lr * (k + 1) / a.warmup
        if a.schedule == "cosine":
            prog = min(1.0, (k - a.warmup) / max(1, n_opt - a.warmup))
            return lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + _m.cos(_m.pi * prog)))
        return lr
    def set_lr(v):  # torchao optimizers keep lr as a tensor and refuse a float
        for g in opt.param_groups:
            if torch.is_tensor(g["lr"]):
                g["lr"].fill_(v)
            else:
                g["lr"] = v
    start = 0
    if a.resume:
        start = load_ckpt(a.resume, model, opt)
        print(f"resumed from {a.resume} at sample step {start}", flush=True)
    set_lr(lr_at(start // a.grad_accum))
    print(f"training: {a.steps} sample steps, {n_opt} optimizer steps, lr {lr} {a.schedule} warmup {a.warmup}"
          f"{'' if a.reasoning_weight is None else f', reasoning weight {a.reasoning_weight} (norm {a.weight_norm})'}",
          flush=True)
    model.train()
    gs = M.GPUStats() if cuda else None
    if gs:
        gs.reset()
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    rows = []
    wsum = {"sample_weight": 0.0, "token_weight": 0.0, "loss_tokens": 0, "action_tokens": 0}
    win, bad_run, n_bad = [], 0, {"samples": 0, "opt_steps": 0}
    wb = WandB(a.wandb_project, a.wandb_run, run_config(a, len(samples), lr, model) if a.wandb_project else None)
    want_parts = bool(a.wandb_project or a.log_opt_steps)
    parts_w = {"act": 0.0, "n_act": 0, "rea": 0.0, "n_rea": 0}
    t_win = time.time()
    for step in range(start, a.steps):
        s = samples[order[step % len(order)]]
        tc = time.time()
        b = enc.encode(s, loss_on=a.loss_on, reasoning_weight=a.reasoning_weight)
        if step == 0 and a.show_mask:
            print(E.debug_render_mask(enc.tok, b["input_ids"], b["labels"]))
        t_cpu = time.time() - tc
        nloss, nimg, T = b.pop("n_loss_tokens"), b.pop("n_image_tokens"), b["input_ids"].shape[1]
        nact = b.pop("n_action_tokens", nloss)
        lw = b.pop("loss_weights", None)
        b = M.to_device(b, a.device)
        sync()
        t1 = time.time()
        if a.max_target_tokens and nloss > a.max_target_tokens:
            print(f"skip step {step}: {nloss} target tokens", flush=True)
            continue
        if lw is None:
            loss, n = L.sft_loss(model, b, chunk=a.chunk)
        else:
            if want_parts:
                loss, n, info = L.sft_loss(model, b, chunk=a.chunk, weights=lw, norm=a.weight_norm, parts=True)
                if bool(torch.isfinite(loss.detach())):
                    parts_w["act"] += info["act_ce_sum"]
                    parts_w["n_act"] += info["n_act"]
                    parts_w["rea"] += info["rea_ce_sum"]
                    parts_w["n_rea"] += info["n_rea"]
            else:
                loss, n = L.sft_loss(model, b, chunk=a.chunk, weights=lw, norm=a.weight_norm)
            wsum["token_weight"] += float(lw.sum())
        sw = s.get("weight", 1.0)
        wsum["sample_weight"] += sw
        wsum["loss_tokens"] += nloss
        wsum["action_tokens"] += nact
        finite = bool(torch.isfinite(loss.detach()))
        if a.guard_nonfinite and not finite:
            bad_run += 1
            n_bad["samples"] += 1
            print(f"NONFINITE loss at sample step {step} ({s['meta'].get('sample_id')}); backward skipped", flush=True)
            if bad_run >= 3:
                print("NONFINITE 3 samples in a row: aborting (resume from the last checkpoint)", flush=True)
                sys.exit(3)
        else:
            bad_run = 0
            win.append(float(loss.detach()))
            (loss * sw / a.grad_accum).backward()
        if (step + 1) % a.grad_accum == 0:
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            if a.guard_nonfinite and not bool(torch.isfinite(gn)):
                n_bad["opt_steps"] += 1
                print(f"NONFINITE grad norm at optimizer step {(step + 1) // a.grad_accum}; step skipped", flush=True)
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            if want_parts:
                sync()
                dtw = time.time() - t_win
                ks = (step + 1) // a.grad_accum
                rec = {"opt_step": ks, "sample_step": step + 1,
                       "loss_mean": round(sum(win) / max(1, len(win)), 4),
                       "loss_action": round(parts_w["act"] / max(1, parts_w["n_act"]), 4),
                       "loss_reasoning": round(parts_w["rea"] / max(1, parts_w["n_rea"]), 4) if parts_w["n_rea"] else None,
                       "grad_norm": round(float(gn), 4), "lr": float(opt.param_groups[0]["lr"]),
                       "s_per_step": round(dtw, 2), "samples_per_s": round(a.grad_accum / max(dtw, 1e-6), 4),
                       "peak_alloc_gb": round(gs.peak_gb(), 2) if gs else 0.0,
                       "peak_reserved_gb": round(gs.reserved_gb(), 2) if gs else 0.0,
                       "t": time.strftime("%H:%M:%S", time.gmtime())}
                if a.log_opt_steps:
                    print("OPT " + json.dumps(rec), flush=True)
                wb.log({"train/loss": rec["loss_mean"], "train/loss_action": rec["loss_action"],
                        **({"train/loss_reasoning": rec["loss_reasoning"]} if rec["loss_reasoning"] is not None else {}),
                        "train/lr": rec["lr"], "train/grad_norm": rec["grad_norm"],
                        "train/sample_step": step + 1, "train/epoch": (step + 1) / max(1, len(samples)),
                        "perf/s_per_step": rec["s_per_step"], "perf/samples_per_s": rec["samples_per_s"],
                        "mem/peak_alloc_gb": rec["peak_alloc_gb"], "mem/peak_reserved_gb": rec["peak_reserved_gb"],
                        "train/nonfinite_samples": n_bad["samples"], "train/nonfinite_opt_steps": n_bad["opt_steps"]},
                       step=ks)
                parts_w = {"act": 0.0, "n_act": 0, "rea": 0.0, "n_rea": 0}
                t_win = time.time()
            win = []
            set_lr(lr_at((step + 1) // a.grad_accum))
            k = (step + 1) // a.grad_accum
            if a.save_every and a.save and k % a.save_every == 0 and step + 1 < a.steps:
                save_ckpt(a.save, k, step + 1, model, opt, a.keep_ckpts)
        sync()
        dt = time.time() - t1
        r = {"step": step, "seq_tokens": T, "image_tokens": nimg, "loss_tokens": nloss, "loss": round(loss.item(), 4),
             "gpu_s": round(dt, 3), "cpu_encode_s": round(t_cpu, 3), "tok_per_s": round(T / dt, 1),
             "peak_alloc_gb": round(gs.peak_gb(), 3) if gs else 0.0,
             "peak_reserved_gb": round(gs.reserved_gb(), 3) if gs else 0.0,
             "host_rss_gb": round(M.host_rss_gb(), 2), "sample_weight": sw, "action_tokens": nact}
        rows.append(r)
        if step % a.log_every == 0 or step == a.steps - 1:
            print(json.dumps({**r, "lr": float(opt.param_groups[0]["lr"])}), flush=True)
        del b, loss
        if cuda:
            M.gpu_guard()
    steady = rows[1:] or rows
    summary = {"model": a.model, "mode": a.mode, "optim": a.optim, "lora_fp32": a.lora_fp32,
               "target_tokens": a.target_tokens, "lora_r": a.lora_r if a.mode == "lora" else None,
               "grad_ckpt": not a.no_grad_ckpt, "params": M.param_report(model), "kernels": M.kernel_status(),
               "mean_seq_tokens": sum(r["seq_tokens"] for r in steady) / len(steady),
               "mean_step_s": sum(r["gpu_s"] for r in steady) / len(steady),
               "mean_tok_per_s": sum(r["tok_per_s"] for r in steady) / len(steady),
               "peak_alloc_gb": max(r["peak_alloc_gb"] for r in rows),
               "peak_reserved_gb": max(r["peak_reserved_gb"] for r in rows),
               "max_host_rss_gb": max(r["host_rss_gb"] for r in rows), "losses": [r["loss"] for r in rows],
               "reasoning_weight": a.reasoning_weight, "weight_norm": a.weight_norm, "weight_sums": wsum,
               "start_step": start, "nonfinite": n_bad, "rows": rows}
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
    wb.summary({"mean_step_s": summary["mean_step_s"], "peak_alloc_gb": summary["peak_alloc_gb"],
                "peak_reserved_gb": summary["peak_reserved_gb"], "nonfinite": n_bad, "weight_sums": wsum})
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(summary, open(a.out, "w"), indent=1)
    if a.save:
        model.save_pretrained(a.save)
        proc.save_pretrained(a.save)
        print("saved", a.save)
    wb.finish()


if __name__ == "__main__":
    main()
