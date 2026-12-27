# tuk-cua: Totally Useable Komputer

<h3 align="center">Turn a 4B model into a computer-use agent that beats every other GUI-only model its size.*<br>One consumer GPU. Plain SFT. Zero OSWorld data.</h3>

<p align="center">
<img src="https://img.shields.io/badge/OSWorld--Verified%20(GUI--only)-57.1-2ea44f">
<img src="https://img.shields.io/badge/params-4B%20%7C%209B-blue">
<img src="https://img.shields.io/badge/license-Apache%202.0-lightgrey">
<img src="https://img.shields.io/badge/OSWorld%20data%20in%20training-none-orange">
</p>

![OSWorld-Verified GUI-only success vs. parameter count](assets/score_vs_size.png)
<sub>OSWorld-Verified success vs. parameter count, GUI-only results only. Filled markers: measured in our harness under protocol P (error bars: SD over 3 runs). Hollow markers: numbers reported by their authors, not directly comparable.</sub>

> Give it a screenshot and a task. It clicks, types, scrolls and drags its way through Chrome, LibreOffice,
> GIMP, VS Code, Thunderbird and the rest of an Ubuntu desktop. **No terminal, no accessibility tree, no APIs:**
> pixels in, mouse and keyboard out.

| | |
|:--:|:--|
| **50.1 → 57.1** | OSWorld-Verified (GUI-only, 50 steps, mean of 3) for Holo-3.1-4B → tuk-cua-4B |
| **59.9** | the same recipe on the 9B sibling |
| **1 × RTX 5090** | all training and teacher serving |
| **0** | OSWorld tasks, states or trajectories in training |

### What's in here

- 🧪 **Task generator**: 108 desktop task families written as code, each with a programmatic checker. No benchmark data needed.
- 🎥 **Trajectory collection**: runs a 27B teacher on those tasks in real Ubuntu VMs and keeps only checker-verified episodes.
- 🏋️ **Training**: the exact LoRA SFT recipe behind tuk-cua-4B and tuk-cua-9B.
- 📏 **Evaluation**: our OSWorld-Verified harness (protocol P) and scorer, which reproduces EvoCUA-8B's published number within 0.4 points.

### Just want the model?

```bash
hf download noahoksuz/tuk-cua-4B --local-dir tuk-cua-4B
vllm serve Hcompany/Holo-3.1-4B --enable-lora --max-lora-rank 64 \
  --lora-modules tuk-cua-4B=$PWD/tuk-cua-4B \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

Weights: [noahoksuz/tuk-cua-4B](https://huggingface.co/noahoksuz/tuk-cua-4B) · [noahoksuz/tuk-cua-9B](https://huggingface.co/noahoksuz/tuk-cua-9B)

<sub>* Among GUI-only OSWorld-Verified results we could find at ≤5B parameters. Comparators were not re-run in our harness and our runs are not yet maintainer-verified; see the caveats below.</sub>

---

## About
Code for **tuk-cua-4B**, a 4B-parameter computer-use model built on
[Holo-3.1-4B](https://huggingface.co/Hcompany/Holo-3.1-4B) with plain supervised fine-tuning (LoRA) on trajectories
from a [Holo4-27B](https://huggingface.co/Hcompany/Holo4-27B) teacher, on tasks we generated ourselves, trained on
one RTX 5090. Nothing from OSWorld was used in training. On OSWorld-Verified (GUI-only, 50 steps, mean of 3 runs)
it scores **57.14 ± 2.06**, up from 50.10 ± 1.18 for its base model. The same recipe on Holo-3.1-9B gives
tuk-cua-9B at 59.91 ± 1.00.

- Weights (LoRA adapters): [noahoksuz/tuk-cua-4B](https://huggingface.co/noahoksuz/tuk-cua-4B) ·
  [noahoksuz/tuk-cua-9B](https://huggingface.co/noahoksuz/tuk-cua-9B)
- Paper: *Totally Useable Komputer (tuk-cua)*, arXiv ID TBD

## Results

OSWorld-Verified under protocol P (360 tasks, GUI-only, 50 steps). Mean ± SD over 3 runs, with each run listed.
Feasible: 334 tasks; infeasible: 26 tasks.

| Model | Score | Runs | Feasible | Infeasible |
|---|---|---|---|---|
| Holo-3.1-4B (base) | 50.10 ± 1.18 | 49.97 / 51.34 / 49.00 | 51.2 | 35.9 |
| **tuk-cua-4B** | **57.14 ± 2.06** | 58.57 / 54.77 / 58.07 | 54.6 | 89.8 |
| tuk-cua-9B | 59.91 ± 1.00 | 58.75 / 60.49 / 60.48 | 57.2 | 94.9 |
| Holo4-27B (teacher, 1 run) | 73.58 | – | 71.8 | 96.2 |

- tuk-cua-4B gains 7.0 points over its base (paired per task, 95% CI [+3.3, +10.7]). Malformed tool calls drop
  from 3.44% of steps to 0.09% on our held-out tasks.
- tuk-cua-9B is **not** significantly better than the 4B: +2.76 points paired per task, 95% CI [−0.40, +5.91],
  sign test p = 0.08.
- More than half of the 4B's gain comes from the 26 infeasible tasks (recognising impossible tasks). On feasible
  tasks the 4B closes about 17% of the gap to the teacher, the 9B about 29%.
- Our harness reproduces EvoCUA-8B's reported 46.1 (we get 45.7).

**Caveats.** Among models at ≤5B parameters, the best GUI-only OSWorld-Verified numbers we could find are
GUI-Owl-1.5-4B at 48.2 and GUI-WEdit-4B at 48.0 with partial credit (46.5 strict, weights not released), so to the
best of our knowledge tuk-cua-4B is the strongest GUI-only model at ≤5B. Those comparators were **not** re-run in
our harness. With a terminal, Mage-VL-Cowork-4B reports 66.0; run by us GUI-only (its own serving stack and agent,
its prompt minus the bash tool, protocol P) it scores 52.21 in a single run (feasible 52.7, infeasible 46.2). None
of our runs have been verified by the OSWorld maintainers yet. Everything is on one benchmark, in one harness.

## Repository layout

| path | what |
|---|---|
| `tasks/` | task generator: code-defined task families with programmatic checkers (LibreOffice Calc/Writer/Impress, Chrome, GIMP, VS Code, Thunderbird, VLC, the OS), a multi-app composer, infeasible tasks with feasible twins, VM validation and an OSWorld contamination guard (`scripts/contamination_guard.py`) |
| `collect/` | rollout infrastructure (queue, workers, VM hosts), trajectory store, checker-verified filtering and SFT converters; see `collect/README.md` |
| `train/` | `cuatrain/` (Holo format encoding, loss masks and token weights, model loading incl. QLoRA) and `scripts/`: `sft.py` (trainer), `sft_v1_mix.py` (mix builder), `sft_v1_prefilter.py` (student-agreement prefilter), `sft_v1_format_check.py`, `sft_v1_pack.py`, `merge_export.py`, `vllm_check.py`; `env/` (pinned environment) |
| `configs/` | `m1_4b.sh` (the tuk-cua-4B recipe), `m1_9b.sh` (tuk-cua-9B, QLoRA), `serve_vllm.sh` (vLLM serving with the adapter) |
| `eval/osworld/` | our OSWorld harness: the Holo function-calling agent (`holo/`), `run_multienv_holo.py`, `lib_run_single_cua22.py`, a small patch to OSWorld (`osworld_tracked.diff`, base commit in `status.txt`), tests, `install.sh` |
| `eval/run_protocol_p.sh`, `eval/score_p.py` | one protocol-P run, and the protocol-P scorer |

Not included: datasets, trajectories, screenshots, model weights, logs, run outputs and per-task OSWorld results.

## Quickstart

### 1. Install

```bash
git clone https://github.com/NoahOksuz/tuk-cua && cd tuk-cua
VENV=$PWD/.venv bash train/env/setup_train_env.sh   # Python 3.12, torch 2.14 (cu130), transformers 5.22, peft 0.22, vllm 0.34
```

`setup_train_env.sh` expects a `causal-conv1d` wheel in `train/env/wheels/` (we built it for sm_120 with
`train/env/build_causal_conv1d.sh`); build it for your GPU first.

### 2. Generate tasks and collect data

```bash
cd tasks
python scripts/generate.py --gen v1 --root /path/to/data/tasks/v1    # feasible families
python scripts/generate.py --gen v2 --root /path/to/data/tasks/v2    # generator v2 + infeasible pool (with twins)
python scripts/vm_validate.py --help                                 # validate tasks in real VMs
```

Then collect student-first / teacher-on-failure rollouts and build the SFT mix as described in
[`collect/README.md`](collect/README.md). The released adapters were trained on a 13,000-sample mix: 59% teacher
steps, 15% verified student steps (down-weighted), 10% grounding replay, 8% infeasible declarations and 8% feasible
twins.

### 3. Train (M1 recipe)

```bash
DATA=/path/to/mix/full.jsonl OUT=runs/tuk-cua-4B PY=$PWD/.venv/bin/python bash configs/m1_4b.sh
# 9B: same data and hyperparameters, base loaded in 4-bit (QLoRA)
DATA=/path/to/mix/full.jsonl OUT=runs/tuk-cua-9B PY=$PWD/.venv/bin/python bash configs/m1_9b.sh
```

LoRA r=64, α=128 on the language model's linear layers (`q/k/v/o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`,
`gate/up/down_proj`), vision tower frozen, lr 5e-5 cosine, 1.5 epochs (≈2,400 optimizer steps), reasoning tokens
weighted 0.4 against action tokens. About 16 hours on one RTX 5090 at 17 GB peak memory.

### 4. Serve

```bash
hf download noahoksuz/tuk-cua-4B --local-dir weights/tuk-cua-4B
ADAPTER=$PWD/weights/tuk-cua-4B NAME=tuk-cua-4B bash configs/serve_vllm.sh   # OpenAI-compatible API on :8000
```

### 5. Evaluate (protocol P) and score

Protocol P: OSWorld-Verified `test_nogdrive` (360 tasks), GUI-only (no shell, no accessibility tree, no APIs),
50 steps, one model response per step, temperature 0.8, the state evaluated as-is at the step cap (no forced final
action), and an infeasible declaration counts wherever the marker appears in the answer. Every number is the mean
± SD of 3 full runs.

```bash
bash eval/osworld/install.sh /path/to/OSWorld          # Docker provider
for r in 1 2 3; do
  OSWORLD_DIR=/path/to/OSWorld MODEL=tuk-cua-4B OPENAI_BASE_URL=http://127.0.0.1:8000/v1 RUN=$r \
    OUT=$PWD/results/protocol_p/run$r bash eval/run_protocol_p.sh
done
python eval/score_p.py \
  --run r1=results/protocol_p/run1/pyautogui/screenshot/tuk-cua-4B \
  --run r2=results/protocol_p/run2/pyautogui/screenshot/tuk-cua-4B \
  --run r3=results/protocol_p/run3/pyautogui/screenshot/tuk-cua-4B \
  --meta /path/to/OSWorld/evaluation_examples/test_nogdrive.json \
  --examples /path/to/OSWorld/evaluation_examples --osworld --json results/protocol_p/score.json
```

## Notes

- The agent loop is H Company's documented Holo function-calling loop: last 3 screenshots kept, integer
  coordinates on a [0, 1000] grid, mouse and keyboard tools plus `zoom`, `update_plan` and an `answer` tool that
  ends the episode. Our system prompt was rebuilt from H Company's public OSWorld trajectories
  (`eval/osworld/holo/prompts.py`).
- Teacher trajectories come from Holo4-27B, which is released under CC-BY-NC-4.0. Check its terms before using the
  data pipeline or its outputs commercially.
- Generated tasks reference VM files by absolute path; `tasks/scripts/relocate.py` rewrites them for a new root.

## Citation

```bibtex
@misc{oksuz2026tukcua,
  title         = {Totally Useable Komputer (tuk-cua)},
  author        = {Noah Deniz {\"O}ks{\"u}z},
  year          = {2026},
  eprint        = {TBD},
  archivePrefix = {arXiv},
  note          = {arXiv identifier TBD}
}
```
