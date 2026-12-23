# Distilling Mathematical Reasoning into Small Language Model

**Accuracy, computational cost, and training stability of ten post-training recipes, compared under one protocol.**

[![CI](https://github.com/Samreth99/math-post-training/actions/workflows/ci.yml/badge.svg)](https://github.com/Samreth99/math-post-training/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
[![Report](https://img.shields.io/badge/report-PDF-B31B1B)](docs/report.pdf)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-5.23-FFD21E)](https://github.com/huggingface/transformers)
[![TRL](https://img.shields.io/badge/🤗_TRL-1.19-FFD21E)](https://github.com/huggingface/trl)
[![PEFT](https://img.shields.io/badge/🤗_PEFT_%28LoRA%29-0.22-FFD21E)](https://github.com/huggingface/peft)
[![vLLM](https://img.shields.io/badge/vLLM-0.34-30A2FF)](https://github.com/vllm-project/vllm)
[![Math-Verify](https://img.shields.io/badge/Math--Verify-0.9.0-6E40C9)](https://github.com/huggingface/Math-Verify)
[![Ruff](https://img.shields.io/badge/code_style-ruff-D7FF64?logo=ruff&logoColor=black)](https://github.com/astral-sh/ruff)

This project transfers mathematical reasoning from **Qwen3-8B-AWQ** (teacher) to **Qwen3-1.7B-Base** (student). Every method
starts from the same supervised checkpoint, trains on the same question pool and is graded by the same frozen verifier on
MATH-500. The comparison covers:

- supervised fine-tuning on human and on teacher-generated solutions;
- off-policy and on-policy knowledge distillation;
- two self-distillation methods (OPSD, SDPO);
- reinforcement learning with verifiable rewards (DAPO).

The research was first run in 15 Colab notebooks ([`notebooks/`](notebooks/)). This repository turns them into a tested
Python package with a single CLI. The full write-up, an unpublished course report, is in
[`docs/report.pdf`](docs/report.pdf).

## Key results

| Method                             | Updates |   Greedy |    Avg@4 |   Pass@4 | Truncated | Train GPU-h |
| ---------------------------------- | ------: | -------: | -------: | -------: | --------: | ----------: |
| Qwen3-8B-AWQ (teacher)             |       – |     83.6 |     83.2 |     92.8 |       6.0 |           – |
| Qwen3-1.7B-Base (student)          |       – |     37.8 |     26.5 |     57.6 |      31.0 |           – |
| SFT on human solutions             |     126 |     38.0 |     32.0 |     55.0 |       9.0 |        0.09 |
| **SFT on teacher solutions (S1)**  |     126 |     61.8 |     63.2 |     78.8 |      16.0 |        0.11 |
| Continued SFT                      |     208 |     64.6 |     63.2 |     79.6 |      14.4 |        0.29 |
| Off-policy KD (reverse KL)         |     208 |     63.8 |     65.4 |     80.2 |      15.8 |        0.42 |
| **On-policy KD (reverse KL)**      |     208 | **66.6** | **68.0** | **82.8** |      14.4 |        6.29 |
| OPSD, pointwise-clipped forward KL |     208 |     43.2 |     41.8 |     54.8 |      20.8 |        7.11 |
| OPSD, no clipping                  |     208 |     62.8 |     60.9 |     79.0 |      20.0 |        7.76 |
| SDPO, frozen self-teacher          |   1,660 |     63.2 |     62.0 |     78.8 |      20.0 |        9.54 |
| DAPO (G=4)                         |   1,660 |     65.0 |     62.7 |     78.2 |      18.8 |        6.54 |
| DAPO + dynamic sampling (G=8)      |   1,000 |     65.8 |     65.6 |     80.0 |      15.2 |       14.32 |

Scores are percentages on MATH-500. Avg@4 and Pass@4 use four samples at T=0.6. The cap is 4,096 new tokens, and a truncated
answer counts as wrong. Every model after the S1 row starts from S1 (SFT on teacher solutions). Machine-readable version,
with Hugging Face revisions: [`results/math500_results.csv`](results/math500_results.csv).

<p align="center">
  <img src="assets/accuracy_vs_compute.png" width="70%" alt="MATH-500 greedy accuracy against cumulative training GPU hours for each method">
</p>

## What we learned

1. **Teacher traces beat human solutions for cold-start SFT, by a wide margin.**
   - Same 1,000 problems, same 126 updates: +24.0 pp greedy for teacher traces, +0.2 pp for human solutions.
   - Missing `\boxed{}` answers fall from 15.2% to 0%.
   - Caveat: the teacher traces hold 3.5× more answer tokens (648k against 188k), so the source of the solutions is not
     the only variable.

2. **On-policy distillation is the best recipe, at a cost.** It leads on all three metrics, but its extra stage costs
   about **15×** the GPU hours of off-policy KD (6.29 against 0.42) for +2.8 pp greedy. Off-policy KD and continued SFT
   capture most of the gain for under half a GPU hour.

3. **Pointwise KL clipping turns OPSD's gradient against it.**
   - Clipping each vocabulary term of the forward KL at τ=1e-6 changes the logit gradient from $q_k - p_k$ to
     $q_k\sum_{v\in A}p_v - p_k\mathbb{1}[k\in A]$. Clipped entries lose their corrective pull.
   - During training, the clipped loss stayed small and negative while the true forward KL _rose_ (0.911 → 1.241) and
     rollout accuracy fell (65.6% → 44.3%).
   - Removing the clip recovers **+19.6 pp** greedy accuracy.

4. **An EMA self-teacher makes SDPO collapse; a frozen one does not.**
   - SDPO only learns from groups that contain at least one correct peer answer. Once the student starts rambling into
     the token limit, no group succeeds, the gradient is exactly zero, and nothing can pull it back.
   - With an EMA teacher, collapse (10-batch moving truncation rate reaching 50%) hits at step **114** (rate 0.05) or
     **348** (rate 0.01). The EMA-0.05 run had zero signal in 898 of its 1,060 updates.
   - A frozen teacher runs all 1,660 steps stably. It improves stability more than accuracy (+1.4 pp greedy over S1).

<p align="center">
  <img src="assets/sdpo_training_dynamics.png" width="85%" alt="SDPO rollout accuracy, truncation, reprompt rate and gradient norm for EMA 0.05, EMA 0.01 and frozen teachers">
</p>

5. **RL improves greedy decoding before it improves sampling.**
   - Plain DAPO raises greedy accuracy by 3.2 pp but _lowers_ Avg@4 and Pass@4.
   - Dynamic sampling with G=8 improves all three metrics in fewer updates. It needs 2.9× more generated responses
     (38,176 against 13,280), and 50.5% of the sampled groups carry no signal.
   - On-policy KD still beats it on every metric at less than half the cost.

6. **Running out of tokens is a major failure mode.** For frozen SDPO, truncated answers make up 54.3% of its errors.
   Accuracy on the answers that do finish is 79.0%, against 63.2% overall.

## Pipeline

```mermaid
flowchart LR
    A[MATH 12.5k] -->|dedup + TF-IDF<br/>near-dup vs MATH-500| B[Clean pool 11,878]
    B --> C[SFT candidates]
    B --> D[KD candidates]
    C & D -->|Qwen3-8B-AWQ, vLLM<br/>Math-Verify filter| E[Teacher traces]
    E --> S1T[S1: SFT on teacher traces]
    C --> S1H[S1: SFT on human solutions]
    S1T --> S2[Off-policy KD]
    S1T --> S3[On-policy KD]
    S1T --> S6[Continued SFT]
    S1T --> S4[OPSD ± clip]
    S1T --> S5[SDPO: EMA / frozen]
    S1T --> R[DAPO: G=4 / dynamic G=8]
    S1H & S2 & S3 & S6 & S4 & S5 & R --> EV[MATH-500 eval<br/>frozen grader]
```

| Stage                                  | Notebook         | Config                                | Command                     |
| -------------------------------------- | ---------------- | ------------------------------------- | --------------------------- |
| Leakage-free partitions                | `00`             | `configs/data.yaml`                   | `mpt prepare-data`          |
| Teacher traces (resumable, sharded)    | `02`             | `configs/teacher_generation.yaml`     | `mpt generate-teacher`      |
| Cold-start SFT (S1)                    | `03`             | `configs/s1_sft_{teacher,human}.yaml` | `mpt train-sft`             |
| Training pools (hash-checked)          | `05`–`08`        | –                                     | `mpt build-pools`           |
| Off-/on-policy KD, OPSD, continued SFT | `05`–`07b`, `09` | `configs/s{2,3,4,4b,6}_*.yaml`        | `mpt distill`               |
| DAPO (± dynamic sampling)              | `04`, `04c`      | `configs/rl_dapo_*.yaml`              | `mpt train-dapo`            |
| SDPO (EMA 0.05 / 0.01 / frozen)        | `08`–`08c`       | `configs/s5*_sdpo_*.yaml`             | `mpt train-sdpo`            |
| MATH-500 generation and grading        | `10`             | `configs/eval_math500.yaml`           | `mpt evaluate`, `mpt grade` |
| Figures and tables in this README      | `10`             | –                                     | `mpt report`                |

## Quickstart

### CPU only: tests, grading, figures

```bash
git clone <this-repo> && cd math-post-training
uv venv && source .venv/bin/activate          # or: python -m venv .venv
uv pip install -e ".[dev,data]"
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install transformers peft             # for the CPU trainer tests

pytest                    # about 140 tests, about 10 s
mpt verify-grader         # grader hash c903b0fddaab9927 | OK
mpt report                # rebuilds assets/*.png and results/sdpo_steps_400_459.csv
```

### GPU: reproduce a run

The full-logit KD stack and the vLLM/TRL RL stack pin different PyTorch builds, so they live in **separate
environments** (declared as conflicting extras in `pyproject.toml`):

```bash
uv pip install -e ".[kd]"   # off/on-policy KD, OPSD, SFT: transformers + gptqmodel
uv pip install -e ".[rl]"   # DAPO, SDPO, teacher generation, evaluation: vLLM + TRL
```

Every command takes a YAML config, and `--set` overrides any field with a dotted key:

```bash
mpt prepare-data      --config configs/data.yaml
mpt generate-teacher  --config configs/teacher_generation.yaml
mpt train-sft         --config configs/s1_sft_teacher.yaml
mpt build-pools       --traces runs/teacher_traces --data-dir data --model runs/s1_teacher/final
mpt distill           --config configs/s3_kd_onpolicy.yaml                  # resumes from the last checkpoint
mpt distill           --config configs/s3_kd_onpolicy.yaml --stage merge    # merge, with a log-prob check
mpt train-dapo        --config configs/rl_dapo_dynamic_g8.yaml --set max_steps=200
mpt train-sdpo        --config configs/s5c_sdpo_frozen.yaml
mpt evaluate          --config configs/eval_math500.yaml --model kd_onpolicy
mpt grade             --config configs/eval_math500.yaml
```

`build-pools` reports whether each rebuilt pool matches the hash of the pool used in the reported runs.

## Repository layout

```
src/math_post_training/
├── grading.py              # frozen Math-Verify grader (source hash checked by a test)
├── constants.py            # prompt template, token IDs, pinned dataset/model revisions
├── config.py               # typed dataclass configs: YAML + --set overrides, unknown keys rejected
├── losses.py               # chunked, checkpointed FP32 reverse KL / clipped forward KL / CE
├── rewards.py              # correctness + soft overlong reward for GRPO/DAPO
├── dynamic_sampling.py     # bounded DAPO dynamic sampling over vLLM rollouts
├── data/                   # cleaning, dedup, stratified partitioning, training pools
├── teacher/                # resumable vLLM teacher generation and quota-based selection
├── training/               # SFT, shared distillation loop, DAPO, SDPO, LoRA merge
├── evaluation/             # MATH-500 generation, metrics, SDPO diagnostics, plots
└── cli.py                  # `mpt` entry point
configs/      15 YAML files, one per experiment in the report
results/      final metrics CSV and raw SDPO training diagnostics
notebooks/    the original Colab notebooks, with outputs
tests/        unit tests and CPU integration tests
```

## Notes

- **One grader everywhere.** The four grading functions are copied byte for byte from the notebooks, and a test pins
  their source hash. A score computed here means the same as one in the report.
- **Leakage control is code, not a promise.** Exact and character-n-gram TF-IDF near-duplicates of MATH-500 are removed
  before partitioning, and `assert_disjoint` checks partitions on both normalized text and IDs.
- **Distillation over the full 151,669-token vocabulary in bounded memory.**
  - KL terms are computed in FP32 chunks with activation checkpointing, and the 267 padded logit columns are excluded.
  - A column permutation maps the teacher's `<|im_end|>` onto the student's native `<|endoftext|>`, so end-of-answer
    mass is distilled correctly.
- **One training loop for four objectives.** Off-policy KD, on-policy KD, OPSD and continued SFT differ only in where the
  trajectory comes from and in the per-token loss.
  - The loop resumes from checkpoints and refuses to resume under a changed config.
  - It checks that the LoRA merge preserved the model, by comparing log-probabilities on a fixed probe.
- **Every number has a test.**
  - Table 3 of the report (SDPO steps 400–459), the collapse steps and the zero-signal counts are recomputed from the
    raw training logs in `results/sdpo_diagnostics/`.
  - A tiny Llama model exercises train, resume and merge for all four distillation methods on CPU.
- **Everything is pinned.** Every model and dataset is referenced by Hugging Face commit hash, and training pools are
  content-hashed.

## Limitations

- **Narrow scope.** One seed, one teacher–student pair, one benchmark (MATH-500), LoRA only, non-thinking mode only.
- **Approximate costs.** GPU hours were measured on A100 40 GB and 80 GB machines and are not hardware-normalized.
- **Confounded comparisons.**
  - The DAPO dynamic-sampling run changes the group size, batch size and step count at once.
  - The human and teacher SFT data differ in length as well as source.
- **Partly tested.** The GPU code paths (vLLM generation, the TRL trainers) are exercised only by the original notebook
  runs. The CPU tests cover the logic around them.
