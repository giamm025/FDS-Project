# Track A experiment proposal — Iso-parameter SwiGLU FFN

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Does an iso-parameter SwiGLU FFN lower exact-budget frozen CE compared with ReLU²?
- **Hypothesis and mechanism** — Replace two bias-free ReLU² matrices at width 3,072 with three bias-free SwiGLU matrices at width 2,048. A SiLU gate modulates a parallel up projection before the down projection. The residual output projection is zero-initialized in both arms. Gating may improve feature selection. Matrix shapes and Muon update geometry also change, so the treatment is the whole FFN design at equal parameter count. [Shazeer, arXiv:2002.05202v1](https://arxiv.org/abs/2002.05202v1) · [So et al., arXiv:2109.08668v2](https://arxiv.org/abs/2109.08668v2)
- **Metric and falsification** — Compare final frozen CE at exactly 2,999,910,400 targets. Δ ≤ −0.010 nats supports the hypothesis, Δ ≥ +0.010 is a deterioration, and the interval between them is inconclusive. The historical CE is separate context.
- **Control and treatment** — Both arms run on `NVIDIA H100 80GB HBM3` (`torch 2.8.0+cu128`, `cuda 12.8`, `flash_attn 2.8.3.post1`) using `/vol/data/ultrafineweb_3b`, `seed=1337`, identical batch geometry, BF16/compiler settings, and the PR360/WSD recipe. The matched controls (`horizon_lr_control` and `track_a_ple_scale_none`) use ReLU² with `d_ff=3072`; the treatment (`track_a_swiglu_d2048_h100`) uses `swiglu` with `d_ff=2048`.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, zero auxiliary, and the same active parameter count under a shared accounting convention. Each arm has 70,778,880 FFN matrix weights across 18 layers plus 11,520 FFN norm weights. Gate and up activations affect memory independently of parameter count. `track_a_swiglu_d2048_h100` logged a `19.31 GiB` allocated peak (vs `19.29 GiB` on both H100 ReLU² controls).
- **Start / data / budget** — Random weights, `seed=1337`, zero inherited targets, zero resumes on all three H100 full runs. See [data provenance](PROPOSAL.md#data-provenance) for the Modal 3B fingerprint and common hashes. All full runs used the 250-update validation grid, PR360 before cooldown, and full-vocabulary CE during cooldown.
- **GPU allocation and cost** — One `NVIDIA H100 80GB HBM3` per run (`2.15570` logged GPU-hours = `7,760.52` s for `track_a_swiglu_d2048_h100`, vs `1.91754` h for `horizon_lr_control` and `2.41558` h for `track_a_ple_scale_none`). Process-level / Modal Dec billing USD, peak reserved VRAM, and prep/eval costs remain pending.
- **Pilot, correctness and ablation** — [SwiGLU tests](../tests/test_swiglu.py) passed, covering iso-parameter and optimizer-group counts, gate equations, causal forward behavior, gradients, accumulation, and resume guards. `ReGLU²` width 2,048 (`track_a_reglu2_d2048`) holds gating and FFN geometry fixed while changing its activation and was deferred after screening.
- **Stopping and saving** — Save checkpoints at the planned `2,999,910,400`-token budget (`step 18,310`). Preserve all failed attempts and stop an unstable run on nonfinite loss or persistent failures.
- **Final evaluation and held-out plan** — The downloaded `swiglu_d2048` is the completed H100 run `track_a_swiglu_d2048_h100`. Its local batch-20 validation and position-bucket JSONs and unlimited four-task benchmark are complete. The original evaluation call was `fc-01M9803BQ1EW7SPAGHJ87512N3`. Instructor-held-out evaluation awaits the split.
- **Primary code revisions** — Implementation origin `0ed31c09bcbdfe223080b53f4a764d11034ff7bf` and [model implementation](../model.py). `track_a_swiglu_d2048_h100` launched from Git `5d1cb69d35e072533f9653e0b7c4b210aa607ca0` with the local [modal_run.py](../modal_run.py) launcher update (`modal deploy modal_run.py`).
- **Risks and decision** — SwiGLU is slightly worse than the H100 ReLU² controls on both final CE and benchmark average. Its CE differences are inside the inconclusive range. Keep ReLU² and remove ReGLU² from the current plan.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns cover the observed trainer segments. Timing ends at completion or the last logged event of an interrupted segment. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/metrics.jsonl) · ReLU² / NoPE / PR360 / linear control | [3.007856965](../submission/runs/baseline/validation_check.json) (20) | 20.243970 | 2,999,910,400 | 2.01642 | 19.30 | 422,537 |
| [horizon_lr_control](../submission/runs/horizon_lr_control/metrics.jsonl) · AdamW 1× / Muon 1× control | [3.008139048](../submission/runs/horizon_lr_control/validation_check.json) (1) | 20.249681 | 2,999,910,400 | 1.91754 | 19.29 | 423,242 |
| [ple_scale_none](../submission/runs/ple_scale_none/metrics.jsonl) · Static PLE ×1 control | [3.009510323](../submission/runs/ple_scale_none/validation_check.json) (20) | 20.277468 | 2,999,910,400 | 2.41558 | 19.29 | 418,651 |
| [swiglu_d2048](../submission/runs/swiglu_d2048/metrics.jsonl) · SwiGLU, width 2,048 | [3.011842333](../submission/runs/swiglu_d2048/validation_check.json) (20) | 20.324811 | 2,999,910,400 | 2.15570 | 19.31 | 397,548 |

SwiGLU finishes **+0.003985** nats above the downloaded H100 PR360 baseline, **+0.003703** above the Horizon batch-20 recheck and **+0.002332** above the PLE-scale control. The validation curves end close together. The SwiGLU benchmark average of **44.022%** is below all three controls. The results are inconclusive under ±0.010 nats and support keeping ReLU² as the reference.

### Validation curves

These values come from the trainer at microbatch 20. The cooldown boundary is step `12,817` at `2,099,937,280` targets. [Comparison CSV](../evaluate/output/comparison.csv) · [Full curves and cooldown zoom](../evaluate/output/comparison.png)

| Run | Points | 1,500 | 12,750 | 13,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 74 | 3.689929 | 3.188957 | 3.156509 | 3.008138 | 3.007857 |
| `horizon_lr_control` | 74 | 3.689730 | 3.188721 | 3.158484 | 3.008251 | 3.008139 |
| `ple_scale_none` | 74 | 3.690084 | 3.191069 | 3.157749 | 3.009661 | 3.009510 |
| `swiglu_d2048` | 74 | 3.685310 | 3.194648 | 3.160555 | 3.012095 | 3.011842 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/position_bucket_ce.json) | 3.216363 | 3.017374 | 2.977498 | 2.968530 | 2.978070 |
| [horizon_lr_control](../submission/runs/horizon_lr_control/position_bucket_ce.json) | 3.219460 | 3.016520 | 2.979329 | 2.967619 | 2.977950 |
| [ple_scale_none](../submission/runs/ple_scale_none/position_bucket_ce.json) | 3.220392 | 3.015897 | 2.978799 | 2.970549 | 2.979384 |
| [swiglu_d2048](../submission/runs/swiglu_d2048/position_bucket_ce.json) | 3.222441 | 3.014279 | 2.985603 | 2.971703 | 2.981757 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/evaluation.json) | 29.606 / 33.091 | 64.581 / 63.547 | 52.988 / 47.896 | 23.294 / 26.109 | 44.192 |
| [horizon_lr_control](../submission/runs/horizon_lr_control/evaluation.json) | 29.695 / 33.031 | 64.255 / 63.166 | 54.461 / 47.980 | 23.038 / 26.195 | 44.485 |
| [ple_scale_none](../submission/runs/ple_scale_none/evaluation.json) | 29.367 / 33.240 | 63.928 / 62.840 | 54.377 / 46.633 | 21.587 / 26.109 | 44.414 |
| [swiglu_d2048](../submission/runs/swiglu_d2048/evaluation.json) | 29.715 / 32.762 | 64.363 / 63.874 | 53.451 / 45.875 | 23.038 / 25.512 | 44.022 |

### Historical evidence and remaining work

The initial H100 attempt (`ap-WIEQaUg1kDp5B36J59ZyUX`) stopped at step 30 with `RemoteError: Function call was cancelled by user or a failure`. Its partial volume directory was removed before the clean relaunch (`fc-01M963Y6FK0N28JK8RFPVX52QW`). Recover its runtime and cost from the original job records if possible.

Historical L4 `track_a_swiglu_d2048` scored **3.0135404616594315** and logged **21.66157** trainer GPU-hours. L4 `pilot_swiglu` scored **5.715727001428604** in trainer validation and logged **0.44089** trainer GPU-hours. The L4 finals' evaluations and the H100 originals survive in Git `cf07bb1^`. Recover the L4 text logs for the ledger if needed. Skip the pilot standalone CE, ReGLU² arm, L4 matched repeat and any new H100 SwiGLU repeat. [Remaining evidence and decisions](../MISSING_DATA.md)

## Training commands

Historical commands for the completed H100 run. Use a fresh run directory if reproducing it.

```bash
# Hardware-matched H100 full-budget run (launched from 5d1cb69d35e072533f9653e0b7c4b210aa607ca0 + modal_run.py update; Modal call fc-01M963Y6FK0N28JK8RFPVX52QW):
modal deploy modal_run.py
python modal_run.py --action train --run-name track_a_swiglu_d2048_h100 --gpu H100 --ffn-type swiglu --d-ff 2048 --seed 1337
python modal_run.py --action eval --run-name track_a_swiglu_d2048_h100 --gpu H100  # Modal call fc-01M9803BQ1EW7SPAGHJ87512N3
```
