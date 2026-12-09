# Track A experiment proposal — `PLEInjection` Pre-Norm (`--ple-pre-norm`)

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Single-factor iso-parameter architectural ablation (`ablation_a4_ple_pre_norm`).
- **Research question** — Does replacing the post-projection `out_norm` in `PLEInjection` with pre-gate normalization (`x_norm`) — while keeping `out_proj` initialized at `std=0.02` — lower frozen full-vocabulary CE at exactly 2,999,910,400 next-token targets?
- **Hypothesis and mechanism** — In baseline [model.py](../model.py), `PLEInjection(x, ple)` feeds unnormalized residual activations `x` (whose RMS grows with depth from `2.45` to `31.40` in baseline activation diagnostics) into `GELU(gate(x))`, and then applies post-norm `out_norm(out_proj(gate * ple_norm(ple)))`. This creates three defects quantified in [Experiments.md](../Experiments.md): (1) at step 0, `out_norm` rescales 18 random PLE layers to unit variance, injecting `18.0` variance vs `0.256` clean `x_0` variance (`98.6%` noise); (2) large unnormalized `x` pushes `GELU(gate(x))` into piecewise-linear saturation (`RMS 9.74–54.01`); (3) post-`out_norm` cancels gate magnitude scaling and makes `ple.out_proj` scale-invariant, neutralizing Muon weight decay (`0.1`). Moving `RMSNorm(640)` before `gate(x_norm(x))` and dropping `out_norm` while preserving `std=0.02` on `out_proj` cuts step-0 PLE noise variance ~440× (`18.0 → 0.041`), keeps `gate` RMS in `O(1)`, and restores gating sparsity and Muon weight decay. *(Note: clean `x_18` stays ~92.8% aligned with `x_0` at step 0, so initial tied-head CE starts around `~12.14` vs `10.52` before decaying in ~10 warmup steps.)*
- **Metric and falsification** — Full-vocabulary next-token CE on the frozen `128 × 2,048` validation set via `scripts/evaluate_loss.py` at 2,999,910,400 training targets. Candidate-minus-control ΔCE ≤ −0.010 nats relative to `horizon_lr_control` (`3.008138969540596`) — or a clean directional win ≤ −0.007 nats with `ple_gate_rms_by_layer` in `O(1)` (`~0.5–2.5`) and stable `ple_out_proj_rms_by_layer` — supports the hypothesis. ΔCE > −0.007 or `out_proj` norm divergence falsifies it.
- **Control and treatment** — `horizon_lr_control` uses `--no-ple-pre-norm` (post-`out_norm`). `ablation_a4_ple_pre_norm` sets `--ple-pre-norm` (`x_norm` before `gate`, no `out_norm`), holding scratch init, seed `1337`, AdamW `6e-4`, Muon `8e-4`, `n_kv_heads=2`, `d_ff=3072`, `local_window=256`, `global_rope_fraction=0.0`, `ple_static_scale=none`, PR360 before cooldown, linear WSD, BF16, and Modal H100 class fixed.
- **Parameters / expected VRAM** — **146,496,016** exact total, trainable, and deployed parameters (`Δ = 0`: `-11,520` `out_norm` weights replaced by `+11,520` `x_norm` weights across 18 layers): **87,736,320** in Muon (`wd=0.1`) and **58,759,696** in AdamW (`wd=0.0`, including `ple.x_norm.weight`). Zero auxiliary heads; **108,748,432** active-per-token scalars. Teammate recovery (`d5d5b0d`) confirmed `ablation_a4_ple_pre_norm` logged exact parameter counts, **19.30 GiB** peak allocated VRAM, **470,090.98** tok/s (step 12,810), and **418,375.08** tok/s (final window). The pilot peaked at **19.29 GiB allocated**. Peak reserved VRAM remains missing.
- **Start / data / budget** — Random initialization, seed `1337`, zero inherited weights/tokens. Pilot uses `/vol/data/pilot_32m` (`32,768,000` targets = 200 updates); full run uses `/vol/data/ultrafineweb_3b` (`2,999,910,400` targets = 18,310 updates, 250-update eval grid). Teammate recovery (`d5d5b0d`) confirmed `ablation_a4_ple_pre_norm` started once at step 0 (`resume=null`), consumed **2,999,910,400** exact exposures (0 logged replays), used seed `1337`, matched `/vol/data/ultrafineweb_3b` (`fp=2d5d8beb...`, `metadata.json` SHA256 `72b2c7cd...`), and logged layer RMS at step 250 and final (with initial `--eval-at-start` disabled on the full run). The recovered pilot log records seed `1337`, fingerprint `ab06ee45…`, 32,768,000 exposures in one segment, and initial validation at step 0.
- **GPU allocation and cost** — `ablation_a4_ple_pre_norm` ran on **one NVIDIA H100 80GB HBM3 GPU via Modal** (`modal_run.py`, persistent volumes `/vol/data/ultrafineweb_3b` and `/vol/runs`; `env.txt`: driver `620.70.06`, CUDA UMD `13.5`, PyTorch `2.8.0+cu128`, CUDA `12.8`, FlashAttention `2.8.3.post1`), maintaining single-GPU matched-hardware controls, for **7,258.0951 s** (**2.01614** logged trainer GPU-hours). The pilot recorded the same hardware and software versions and ran for **1,637.0612 s (0.45474 GPU-h)** from trainer start to completion. GPU UUID, billed USD, and evaluation costs remain missing.
- **Pilot, correctness and ablation** — Mandatory 200-step engineering pilot `pilot_200_a4_ple_pre_norm` completed and reached standalone frozen CE **5.217235580086708** (below the `5.6` gate, with trainer CE `12.144058048725128` at step 0 and `5.217243820428848` at step 200). CPU unit tests [test_ple_pre_norm.py](../tests/test_ple_pre_norm.py) cover legacy `out_norm` parity, exact `146,496,016` params (`x_norm` routed to AdamW `wd=0.0` not Muon), `>100×` step-0 variance reduction and scale-invariant `gate` RMS under `20×` input scaling, causality + non-zero step-0 gradients, eager `ple_diagnostics` preservation, `--ple-pre-norm` CLI/resume guard, and `modal_run.py` wiring. These tests passed in the full WSL CPU suite at `63681d4`.
- **Stopping and saving** — Stop at 200 updates (`pilot_200_a4_ple_pre_norm`) or 18,310 updates (`ablation_a4_ple_pre_norm`) and save `final_l3_mix.pt`. Preserve all interrupted/failed attempts and log any replay if resumed.
- **Final evaluation and held-out plan** — The full run has local batch-20 frozen CE, position-bucket CE, and unlimited benchmarks. The batch-20 Horizon control recheck is archived at [validation_check.json](../submission/runs/horizon_lr_control/evaluations/2026-12-08/validation_check.json) and agrees with the trainer endpoint (its original standalone JSON uses batch 1; see the [control recheck](PROPOSAL.md#standalone-horizon-control-recheck)). The pilot's CE and position-bucket JSONs are archived under [pilot_200_a4_ple_pre_norm](../submission/runs/pilot_200_a4_ple_pre_norm/). Instructor-held-out evaluation awaits the split.
- **Primary code revisions** — `PLEInjection` pre-norm, `ple_diagnostics`, `tests/test_ple_pre_norm.py`, and evaluation JSONs landed in Git `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe`. Exact deployed training commit/dirty diff and Modal image ID are **Missing locally**.
- **Risks and decision** — Pre-norm is a preliminary iso-parameter improvement on frozen CE. The practical margin is small, and benchmark performance moves in the opposite direction. The logged gate and output RMS help interpret the change. They do not measure separate pre-norm, GELU, and weight-decay effects.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns cover the observed trainer segments. Timing ends at completion or the last logged event of an interrupted segment. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/metrics.jsonl) · AdamW 1× / Muon 1× control | [3.008139048](../submission/runs/horizon_lr_control/validation_check.json) (1) | 20.249681 | 2,999,910,400 | 1.91754 | 19.29 | 423,242 |
| [ablation_a4_ple_pre_norm](../submission/runs/ablation_a4_ple_pre_norm/metrics.jsonl) · PLE pre-norm | [2.998088904](../submission/runs/ablation_a4_ple_pre_norm/validation_check.json) (20) | 20.047188 | 2,999,910,400 | 2.01614 | 19.30 | 418,375 |

Pre-norm was below the Horizon control at **all 74** scheduled checks and finishes **−0.010050** nats lower using the batch-20 control recheck. It clears the practical threshold by about **0.000050** nats. The 256–2047 bucket improves by **0.008956** nats and the benchmark average falls from **44.485% to 43.826%**.

### Validation curves

These values come from the trainer at microbatch 20. The cooldown boundary is step `12,817` at `2,099,937,280` targets. [Comparison CSV](../evaluate/output/comparison.csv) · [Full curves and cooldown zoom](../evaluate/output/comparison.png)

| Run | Points | 1,500 | 12,750 | 13,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `horizon_lr_control` | 74 | 3.689730 | 3.188721 | 3.158484 | 3.008251 | 3.008139 |
| `ablation_a4_ple_pre_norm` | 74 | 3.658528 | 3.176318 | 3.144392 | 2.998283 | 2.998089 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/position_bucket_ce.json) | 3.219460 | 3.016520 | 2.979329 | 2.967619 | 2.977950 |
| [ablation_a4_ple_pre_norm](../submission/runs/ablation_a4_ple_pre_norm/position_bucket_ce.json) | 3.201749 | 2.995294 | 2.969123 | 2.962355 | 2.968995 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/evaluation.json) | 29.695 / 33.031 | 64.255 / 63.166 | 54.461 / 47.980 | 23.038 / 26.195 | 44.485 |
| [ablation_a4_ple_pre_norm](../submission/runs/ablation_a4_ple_pre_norm/evaluation.json) | 29.835 / 33.509 | 63.003 / 63.493 | 53.451 / 45.833 | 21.843 / 25.341 | 43.826 |

### Historical pilot and mechanism diagnostics

`pilot_200_a4_ple_pre_norm` logged 32,768,000 targets from scratch, CE **5.217235580086708** at batch 20, **19.29 GiB** peak allocated, and **0.45474** trainer GPU-hours. Its archived evaluator reports final SHA256 `f2289b2150550c8eb74d0ad53f9bb3dc075341295f8050564e26706b8bcfd24d` ([pilot_200_a4_ple_pre_norm](../submission/runs/pilot_200_a4_ple_pre_norm/)). Both its start and end diagnostics are historical evidence. The full-run `metrics.jsonl` contains per-layer RMS for all 74 validation points.

### Per-layer RMS from validation logs

The tables use the `ple_gate_rms_by_layer` and `ple_out_proj_rms_by_layer` arrays in each run's `metrics.jsonl`, rounded to six decimal places. The full run first logged validation at step 250 because `eval_at_start=false`.

**200-step pilot, steps 0 and 200**

| Layer (1–18) | Gate RMS, first | Gate RMS, final | Out-projection weight RMS, first | Out-projection weight RMS, final |
|---:|---:|---:|---:|---:|
| 1 | 0.297755 | 0.376572 | 0.020010 | 0.022871 |
| 2 | 0.300057 | 0.413143 | 0.019830 | 0.022743 |
| 3 | 0.290987 | 0.437840 | 0.019954 | 0.023286 |
| 4 | 0.291446 | 0.442998 | 0.019942 | 0.023708 |
| 5 | 0.290137 | 0.457273 | 0.020052 | 0.024149 |
| 6 | 0.297556 | 0.502083 | 0.019992 | 0.024197 |
| 7 | 0.293934 | 0.525944 | 0.020081 | 0.024532 |
| 8 | 0.292668 | 0.548160 | 0.019949 | 0.024532 |
| 9 | 0.293857 | 0.589795 | 0.020052 | 0.024794 |
| 10 | 0.290134 | 0.548704 | 0.019992 | 0.024773 |
| 11 | 0.292543 | 0.636994 | 0.020125 | 0.024925 |
| 12 | 0.293972 | 0.632634 | 0.019977 | 0.024859 |
| 13 | 0.298851 | 0.637552 | 0.019929 | 0.024784 |
| 14 | 0.292175 | 0.620195 | 0.019965 | 0.025046 |
| 15 | 0.287031 | 0.617950 | 0.019989 | 0.025137 |
| 16 | 0.287924 | 0.611862 | 0.020021 | 0.025127 |
| 17 | 0.289666 | 0.599727 | 0.020010 | 0.025117 |
| 18 | 0.290364 | 0.617751 | 0.019985 | 0.025057 |

**Full run, steps 250 and 18,310**

| Layer (1–18) | Gate RMS, first | Gate RMS, final | Out-projection weight RMS, first | Out-projection weight RMS, final |
|---:|---:|---:|---:|---:|
| 1 | 0.352342 | 0.293664 | 0.022868 | 0.056448 |
| 2 | 0.377120 | 0.312941 | 0.022664 | 0.053152 |
| 3 | 0.407363 | 0.513499 | 0.023207 | 0.049236 |
| 4 | 0.412623 | 0.616844 | 0.023572 | 0.048594 |
| 5 | 0.438833 | 0.651663 | 0.024072 | 0.049313 |
| 6 | 0.484920 | 0.960431 | 0.024126 | 0.051493 |
| 7 | 0.506495 | 1.208136 | 0.024473 | 0.051455 |
| 8 | 0.539527 | 1.857476 | 0.024467 | 0.052625 |
| 9 | 0.568894 | 2.247635 | 0.024711 | 0.053811 |
| 10 | 0.541143 | 1.843732 | 0.024729 | 0.053505 |
| 11 | 0.614155 | 2.620247 | 0.024841 | 0.054322 |
| 12 | 0.576835 | 3.156633 | 0.024856 | 0.056419 |
| 13 | 0.609629 | 4.558047 | 0.024777 | 0.057419 |
| 14 | 0.610019 | 4.017459 | 0.024998 | 0.057439 |
| 15 | 0.581471 | 3.610632 | 0.025077 | 0.060202 |
| 16 | 0.578709 | 3.779937 | 0.025206 | 0.060312 |
| 17 | 0.562532 | 2.611963 | 0.025208 | 0.061089 |
| 18 | 0.599936 | 2.405412 | 0.025144 | 0.064113 |

Keep the completed pre-norm run as an exploratory single-seed result and preserve the existing pilot evidence. The final Track A result uses AdamW-only. Skip new pre-norm pilots and follow-ups for this hand-in. [Final report](../submission/REPORT.md)

## Training and evaluation commands

Exact historic outer launch stdout/shell logs are **Missing locally**. The commands below match [modal_run.py](../modal_run.py) and [EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md](../EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md) at revision `8d656ee`:

```bash
# Modal H100 (intended/documented workflow)
modal run modal_run.py --action prepare --pilot
modal run --detach modal_run.py --action train --gpu H100 --pilot \
  --run-name pilot_200_a4_ple_pre_norm --ple-pre-norm --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 \
  --run-name pilot_200_a4_ple_pre_norm --no-run-benchmarks

modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 \
  --run-name ablation_a4_ple_pre_norm --ple-pre-norm --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 \
  --run-name ablation_a4_ple_pre_norm

# Local Linux/CUDA reproduction command
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
GPU_ID="${GPU_ID:?Set assigned GPU}" OUT_DIR=runs/confirm_a4_ple_pre_norm \
  bash scripts/train.sh --ple-pre-norm
```
