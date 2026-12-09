# Track A experiment proposal — AdamW-only 4× peak

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Fourth arm of the 2×2 AdamW × Muon horizon-LR factorial ablation (`horizon_lr_adamw_x4`).
- **Research question** — Does raising only the AdamW peak to `0.0024` retain (or exceed) the joint 4× recipe's gain when Muon stays at `0.0008`?
- **Hypothesis and mechanism** — Raising AdamW peak LR (`wd=0.0`) by 4× accelerates updates on `token_embedding`, `ple_embedding`, all `nn.RMSNorm` gains (including QK-norm), and `sink_logits` over the 3B horizon without increasing Muon's integrated weight decay (`sum(eta_t * lambda) = 1.2426` vs `4.9706` at 4× Muon). Comparing `horizon_lr_adamw_x4` with `horizon_lr_control`, `horizon_lr_x4`, and `horizon_lr_muon_x4` isolates the AdamW contribution from the Muon effect. [Horizon experiment](PROPOSAL_HORIZON_LR.md)
- **Metric and falsification** — Full-vocabulary next-token CE on the frozen `128 × 2,048` validation set via `scripts/evaluate_loss.py` at 2,999,910,400 training targets. A reduction ΔCE ≤ −0.010 nats versus `horizon_lr_control` (**3.008138969540596**) supports the AdamW-only hypothesis; ΔCE > −0.010 is inconclusive and ΔCE ≥ +0.010 or persistent instability falsifies it. `horizon_lr_x4` (**2.9946908336132765**) is the joint-scaling reference.
- **Control and treatment** — `horizon_lr_control` uses AdamW `6e-4` / Muon `8e-4`. `horizon_lr_adamw_x4` raises only AdamW to `2.4e-3` (`4×`) while holding Muon (`8e-4`), model architecture (`146,496,016` params), seed (`1337`), data order, mixture, batch geometry, PR360/WSD schedule, and Modal H100 class fixed.
- **Parameters / expected VRAM** — **146,496,016** total, trainable, and deployed parameters (**87,736,320** Muon, **58,759,696** AdamW), zero auxiliary heads, **108,748,432** active-per-token scalars. The archived [trainer logs](../submission/runs/horizon_lr_adamw_x4/metrics.jsonl) confirm exact parameter counts, **19.29 GiB** peak allocated VRAM, and **430,376.85** tok/s in the final window (`482,285.04` at step 12,750; `432,930.70` at step 18,000). Peak reserved VRAM was not logged by the trainer.
- **Start / data / budget** — Random weights, seed `1337`, zero inherited weights/tokens, `18,310` updates (`2,999,910,400` exact exposures, 0 logged replays, 250-update evaluation grid). `horizon_lr_adamw_x4` used `/vol/data/ultrafineweb_3b` matching the verified [Modal corpus manifest](../submission/evidence/corpus/metadata.json) (`fp=2d5d8beb...`, `metadata.json` SHA256 `72b2c7cd...`), and [comparison.csv](../evaluate/output/comparison.csv) records all 74 validation points (`s250=5.060133`, `s1000=3.804426`, `s12750=3.169105`, `s18310=2.989155`).
- **GPU allocation and cost** — `horizon_lr_adamw_x4` ran on **one NVIDIA H100 80GB HBM3 GPU via Modal** (`modal_run.py`, persistent volumes `/vol/data/ultrafineweb_3b` and `/vol/runs`; `env.txt`: driver `620.70.06`, CUDA UMD `13.5`, PyTorch `2.8.0+cu128`, CUDA `12.8`, FlashAttention `2.8.3.post1`), maintaining single-GPU matched-hardware controls, for **7,514.7694 s** (**2.08744** logged trainer GPU-hours), compared with `horizon_lr_control` (`1.91754` h). Modal usage costs were **$9.37660871** for the selected training job and **$0.37831575** for its evaluation ([per-app ledger](../submission/evidence/modal_usage_by_app.csv)). Physical GPU UUID was not captured by the default `nvidia-smi` banner, and cross-attempt billing across all exploratory runs was not consolidated into a single export.
- **Pilot, correctness and ablation** — [Group peak and optimizer resume tests](../tests/test_peak_lr.py) and [launcher tests](../tests/test_modal_peak_lr.py) passed. The 1,500-step control and joint-peak pilots completed. The AdamW-only pilot was skipped after its full-budget arm completed. The reversal for 4× Muon at the full budget explains why short pilots are engineering checks.
- **Stopping and saving** — Completed at update `18,310` (`2,999,910,400` tokens) and saved `/vol/runs/horizon_lr_adamw_x4/final_l3_mix.pt`.
- **Final evaluation and held-out plan** — All full checkpoints have local reloaded frozen CE, position-bucket CE, and unlimited four-task zero-shot scores. The batch-20 Horizon control recheck is archived at [validation_check.json](../submission/runs/horizon_lr_control/evaluations/2026-12-08/validation_check.json) and agrees with the trainer endpoint (its original standalone JSON uses batch 1; see the [control recheck](PROPOSAL.md#standalone-horizon-control-recheck)). Instructor-held-out scores depend on the instructor providing the split.
- **Primary code revisions** — Base snapshot `ebe227526730a1f17c2a6a80bfc2bafafcdb64fa`; convenience `--adamw-x4` flag in `6b97ea6ee56c6f9d91a855c3561d87899e8e4480`; evaluation outputs and updated `comparison.csv` / `comparison.png` in `9b85a28d1805fb608d51cdd008945c6f9ca6d177`. Modal image IDs (`im-dsg9ubLbXlyBcV4EuzQreN` for training, `im-rYeD0OcxUPNwZYgQfv3z2S` for evaluation) are recorded in [result.json](../submission/result.json).
- **Risks and decision** — The team selected AdamW-only as its main Track A result. The peak change clears the 0.010-nat threshold with no logged replay and stable gradients (maximum logged pre-clip norm after step 10 was 0.9384). The gain exceeds the joint 4× gain in this seed. The Muon-only 4× arm had interruptions and extra exposure.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns cover the observed trainer segments. Timing ends at completion or the last logged event of an interrupted segment. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/metrics.jsonl) · AdamW 1× / Muon 1× control | [3.008139048](../submission/runs/horizon_lr_control/validation_check.json) (1) | 20.249681 | 2,999,910,400 | 1.91754 | 19.29 | 423,242 |
| [horizon_lr_adamw_x4](../submission/runs/horizon_lr_adamw_x4/metrics.jsonl) · AdamW 4× / Muon 1× | [2.989155143](../submission/runs/horizon_lr_adamw_x4/validation_check.json) (20) | 19.868889 | 2,999,910,400 | 2.08744 | 19.29 | 430,377 |
| [horizon_lr_x4](../submission/runs/horizon_lr_x4/metrics.jsonl) · AdamW 4× / Muon 4× | [2.994690834](../submission/runs/horizon_lr_x4/validation_check.json) (1) | 19.979182 | 2,999,910,400 | 1.89717 | 19.29 | 429,349 |
| [horizon_lr_muon_x4](../submission/runs/horizon_lr_muon_x4/metrics.jsonl) · AdamW 1× / Muon 4× | [3.019187573](../submission/runs/horizon_lr_muon_x4/validation_check.json) (1) | 20.474651 | ≥3,119,513,600 | ≥2.05302 | 19.29 | 423,612 |
| [ablation_a1_muon_2x](../submission/runs/ablation_a1_muon_2x/metrics.jsonl) · AdamW 1× / Muon 2× | [3.002951153](../submission/runs/ablation_a1_muon_2x/validation_check.json) (20) | 20.144900 | 2,999,910,400 | 1.97818 | 19.29 | 434,768 |

AdamW-only beat the Horizon control at all 74 scheduled points, from **5.060133 vs 5.436888** at step 250 to **2.989155 vs 3.008139** at the budget. The batch-20 control recheck gives ΔCE **−0.018984**. The AdamW-only run improved the CE and had a lower benchmark average (**44.043% vs 44.485%**). The Muon-only comparator replayed at least 119,603,200 targets, so its exposure is a lower bound.

### Validation curves

These values come from the trainer at microbatch 20. The cooldown boundary is step `12,817` at `2,099,937,280` targets. [Comparison CSV](../evaluate/output/comparison.csv) · [Full curves and cooldown zoom](../evaluate/output/comparison.png)

| Run | Points | 1,500 | 12,750 | 13,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `horizon_lr_control` | 74 | 3.689730 | 3.188721 | 3.158484 | 3.008251 | 3.008139 |
| `horizon_lr_adamw_x4` | 74 | 3.654392 | 3.169105 | 3.137253 | 2.989366 | 2.989155 |
| `horizon_lr_x4` | 74 | 3.625915 | 3.241292 | 3.204918 | 2.995047 | 2.994691 |
| `horizon_lr_muon_x4` | 74 | 3.674831 | 3.269167 | 3.236121 | 3.019554 | 3.019188 |
| `ablation_a1_muon_2x` | 74 | 3.656680 | 3.213817 | 3.178444 | 3.003164 | 3.002951 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/position_bucket_ce.json) | 3.219460 | 3.016520 | 2.979329 | 2.967619 | 2.977950 |
| [horizon_lr_adamw_x4](../submission/runs/horizon_lr_adamw_x4/position_bucket_ce.json) | 3.198796 | 2.988334 | 2.961018 | 2.951019 | 2.959206 |
| [horizon_lr_x4](../submission/runs/horizon_lr_x4/position_bucket_ce.json) | 3.197484 | 2.997804 | 2.963327 | 2.958896 | 2.965720 |
| [horizon_lr_muon_x4](../submission/runs/horizon_lr_muon_x4/position_bucket_ce.json) | 3.236671 | 3.023814 | 2.986105 | 2.980202 | 2.988119 |
| [ablation_a1_muon_2x](../submission/runs/ablation_a1_muon_2x/position_bucket_ce.json) | 3.211988 | 3.014657 | 2.970487 | 2.963998 | 2.973089 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/evaluation.json) | 29.695 / 33.031 | 64.255 / 63.166 | 54.461 / 47.980 | 23.038 / 26.195 | 44.485 |
| [horizon_lr_adamw_x4](../submission/runs/horizon_lr_adamw_x4/evaluation.json) | 30.104 / 33.380 | 64.037 / 62.786 | 52.988 / 46.465 | 22.355 / 25.768 | 44.043 |
| [horizon_lr_x4](../submission/runs/horizon_lr_x4/evaluation.json) | 29.884 / 33.280 | 64.581 / 63.819 | 55.177 / 48.022 | 22.696 / 26.365 | 44.851 |
| [horizon_lr_muon_x4](../submission/runs/horizon_lr_muon_x4/evaluation.json) | 29.536 / 33.031 | 63.439 / 62.949 | 54.040 / 47.854 | 23.805 / 26.451 | 44.240 |
| [ablation_a1_muon_2x](../submission/runs/ablation_a1_muon_2x/evaluation.json) | 29.626 / 32.713 | 63.656 / 62.731 | 54.798 / 48.990 | 22.696 / 24.573 | 43.935 |

### Status and scope

The selected result is finalized. A Modal demo reproduced CE **2.9891551434993744** from the archived checkpoint, and both the matched control and joint 4× ablation are complete. The planned 1,500-step AdamW-only pilot (`pilot_1500_horizon_lr_adamw_x4`) was omitted once the full 3B arm completed, while the completed 1,500-step Horizon pilots remain in [historical_attempts.md](../submission/evidence/historical_attempts.md). A clean zero-replay Muon-only repeat would be needed for an exact-exposure claim at that setting. [Final report](../submission/REPORT.md) · [Recorded demo](../submission/evidence/demo.json)

## Training commands

The selected run was launched via `modal run --detach modal_run.py --action train --adamw-x4` and evaluated via `modal run --detach modal_run.py --action eval --adamw-x4` (Modal image IDs recorded in [result.json](../submission/result.json)). The commands below show the explicit equivalent settings for [modal_run.py](../modal_run.py) and local Linux/CUDA reproduction:

```bash
modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --adamw-x4 --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 --adamw-x4

# Local Linux/CUDA reproduction command
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
GPU_ID="${GPU_ID:?Set assigned GPU}" OUT_DIR=runs/confirm_horizon_adamw_x4 \
  bash scripts/train.sh --lr 2.4e-3 --muon-lr 8e-4
```
