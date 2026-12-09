# Track A experiment proposal — Scale MiniPLE's static PLE branch

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Complete 3-point PLE static-scale dose-response (`none`, `ple_dim`, `d_model`).
- **Research question** — Can scaling the FP32 static PLE lookup by √`d_model` (`α=√640≈25.30`) or √`ple_dim` (`α=√64=8.0`) before casting reduce final frozen CE relative to the unscaled PLE model (`none`, `α=1.0`)?
- **Hypothesis and mechanism** — At initialization, the static lookup (`std=0.02`, `RMS=0.020`) and `contextual` projection (`RMS=0.506`) differ by `25.3:1` (~4.7 bits), causing BF16 right-shift truncation when added in `_build_ple`. `d_model` (`α=√640`) eliminates step-0 amplitude mismatch, while `ple_dim` (`α=√64=8.0`, `RMS(s_0)=0.160`) tests an intermediate scaling dose designed to fix BF16 truncation while reducing cooldown overfitting between undecayed `ple_embedding` (`wd=0.0`) and Muon-decayed `ple_context_proj` (`wd=0.1`). Effective AdamW step ratios and trained branch RMS on final checkpoints remain unmeasured.
- **Metric and falsification** — Compare the scaling arms with unscaled `ple_scale_none` at 2,999,910,400 actual exposures and the same frozen settings. The Horizon control is a secondary reference. Δ ≤ −0.010 nats with stable gradients supports a practical improvement. Trained static/context RMS would test the BF16-scale mechanism. Δ ≥ +0.010 or persistent instability counts against it.
- **Control and treatment** — The family control `ple_scale_none` uses α=1. The arms `ablation_a2_ple_scale_ple_dim` and `ple_scale_d_model` use α=8 and α=√640. The logs show the same H100 class, seed, corpus fingerprint, mixture, FFN, optimizer and linear WSD.
- **Parameters / expected VRAM** — **146,496,016** total, trainable, and deployed (**87,736,320** Muon, **58,759,696** AdamW), zero auxiliary heads, **108,748,432** active-per-token scalars. All three full runs (`none`, `ple_dim`, `d_model`) logged **19.29 GiB** peak allocated VRAM (`ablation_a2_ple_scale_ple_dim` final throughput **425,758.73** tok/s, **474,288.56** tok/s at step 12,810).
- **Starts and data** — Seed `1337` from random weights in all three full runs. All three full runs match `/vol/data/ultrafineweb_3b`.
- **Budget and schedule** — Full arms use the common 18,310-update plan (`2,999,910,400` targets).
- **GPU allocation and cost** — **One NVIDIA H100 80GB HBM3 GPU per run via Modal** (`modal_run.py`, persistent volumes `/vol/data/ultrafineweb_3b` and `/vol/runs`), maintaining single-GPU matched-hardware controls (`2.41558` h control, `2.18410` h `ple_dim`, `≥ 2.27124` h `d_model`).
- **Correctness and ablation** — [PLE tests](../tests/test_ple_static_scale.py) passed for legacy parity, parameter count, initialization variance balance, BF16 sensitivity, checkpoint guards, and launcher wiring. Full `ablation_a2_ple_scale_ple_dim` (`α=8.0`) completed the 3-point scaling dose ablation.
- **Stopping and saving** — Save exact-budget final `final_l3_mix.pt` at update 18,310.
- **Final evaluation** — The three downloaded family checkpoints have batch-20 frozen CE, position-bucket CE and unlimited zero-shot suites. Retain the public development-set interpretation.
- **Risks and decision** — √64 clears 0.010 nats against its family control, with a smaller gain against the Horizon control. √640 has the lowest terminal CE in this family and extra exposures. The available results support the √64 comparison and an exploratory √640 observation.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns report the totals available in the training logs. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [ple_scale_none](../submission/runs/ple_scale_none/metrics.jsonl) · Static PLE ×1 control | [3.009510323](../submission/runs/ple_scale_none/validation_check.json) (20) | 20.277468 | 2,999,910,400 | 2.41558 | 19.29 | 418,651 |
| [ablation_a2_ple_scale_ple_dim](../submission/runs/ablation_a2_ple_scale_ple_dim/metrics.jsonl) · Static PLE ×8 | [2.999326475](../submission/runs/ablation_a2_ple_scale_ple_dim/validation_check.json) (20) | 20.072013 | 2,999,910,400 | 2.18410 | 19.29 | 425,759 |
| [ple_scale_d_model](../submission/runs/ple_scale_d_model/metrics.jsonl) · Static PLE ×√640 | [2.995970488](../submission/runs/ple_scale_d_model/validation_check.json) (20) | 20.004765 | ≥3,268,608,000 | ≥2.27124 | 19.29 | 429,859 |
| [horizon_lr_control](../submission/runs/horizon_lr_control/metrics.jsonl) · AdamW 1× / Muon 1× control | [3.008139048](../submission/runs/horizon_lr_control/validation_check.json) (1) | 20.249681 | 2,999,910,400 | 1.91754 | 19.29 | 423,242 |

Both scaled arms were below the family control at **all 74** retained points. The √64 arm finishes **−0.010184** versus `ple_scale_none` at exact exposure and **−0.008812** versus the Horizon recheck. The √640 arm ends **−0.013540** versus the family control with at least 268,697,600 additional target exposures. Its terminal score describes the saved trajectory with extra exposure. Both scaled arms had similar `Avg4` values near **44.23%**, below **44.414%** for the family control.

### Validation curves

These values come from the trainer at microbatch 20. The cooldown boundary is step `12,817` at `2,099,937,280` targets. [Comparison CSV](../evaluate/output/comparison.csv) · [Full curves and cooldown zoom](../evaluate/output/comparison.png)

| Run | Points | 1,500 | 12,750 | 13,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ple_scale_none` | 74 | 3.690084 | 3.191069 | 3.157749 | 3.009661 | 3.009510 |
| `ablation_a2_ple_scale_ple_dim` | 74 | 3.679375 | 3.180801 | 3.145412 | 2.999571 | 2.999326 |
| `ple_scale_d_model` | 74 | 3.676177 | 3.172958 | 3.142234 | 2.996241 | 2.995970 |
| `horizon_lr_control` | 74 | 3.689730 | 3.188721 | 3.158484 | 3.008251 | 3.008139 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ple_scale_none](../submission/runs/ple_scale_none/position_bucket_ce.json) | 3.220392 | 3.015897 | 2.978799 | 2.970549 | 2.979384 |
| [ablation_a2_ple_scale_ple_dim](../submission/runs/ablation_a2_ple_scale_ple_dim/position_bucket_ce.json) | 3.200735 | 2.999154 | 2.971144 | 2.963109 | 2.970554 |
| [ple_scale_d_model](../submission/runs/ple_scale_d_model/position_bucket_ce.json) | 3.202775 | 2.994983 | 2.965850 | 2.959576 | 2.966427 |
| [horizon_lr_control](../submission/runs/horizon_lr_control/position_bucket_ce.json) | 3.219460 | 3.016520 | 2.979329 | 2.967619 | 2.977950 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ple_scale_none](../submission/runs/ple_scale_none/evaluation.json) | 29.367 / 33.240 | 63.928 / 62.840 | 54.377 / 46.633 | 21.587 / 26.109 | 44.414 |
| [ablation_a2_ple_scale_ple_dim](../submission/runs/ablation_a2_ple_scale_ple_dim/evaluation.json) | 29.884 / 33.161 | 64.581 / 63.330 | 53.577 / 46.044 | 22.782 / 25.597 | 44.229 |
| [ple_scale_d_model](../submission/runs/ple_scale_d_model/evaluation.json) | 29.944 / 33.469 | 63.711 / 63.384 | 53.872 / 45.497 | 24.659 / 25.853 | 44.226 |
| [horizon_lr_control](../submission/runs/horizon_lr_control/evaluation.json) | 29.695 / 33.031 | 64.255 / 63.166 | 54.461 / 47.980 | 23.038 / 26.195 | 44.485 |

## Training commands

The Modal commands below use [modal_run.py](../modal_run.py):

```bash
modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --run-name track_a_ple_scale_none --ple-static-scale none --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name ablation_a2_ple_scale_ple_dim --ple-static-scale ple_dim --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name track_a_ple_scale_d_model --ple-static-scale d_model --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 --run-name ablation_a2_ple_scale_ple_dim
```
