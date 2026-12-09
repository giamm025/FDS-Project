# Track A experiment proposal — Horizon-scaled peak learning rates

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Four AdamW × Muon factorial arms and an intermediate 2× Muon arm completed. The 4× Muon-only arm has replay.
- **Research question** — Does scaling AdamW and/or Muon peak learning rates relative to the `50B` defaults (`6e-4` / `8e-4`) improve quality at the fixed 3B horizon (`18,310` updates), and which optimizer group drives the gain?
- **Hypothesis and mechanism** — The historical 3B and 50B runs use identical group peaks (`6e-4` / `8e-4`) despite a 16.7× shorter horizon. Raising AdamW peak LR (`wd=0.0`) accelerates embedding, PLE-table, norm, and sink learning. Raising Muon peak LR (`wd=0.1`) also increases integrated weight decay (`sum(eta_t * lambda) = 1.2426` at `1×`, `2.4853` at `2×`, `4.9706` at `4×`): `1×` may under-decay initial weights (`tau=12,500` steps), whereas `4×` (`tau=3,125`) overshoots; `2×` (`1.6e-3`, `tau=6,250`) tests the intermediate horizon-scaling sweet spot. [Historical 3B](../baselines/3b/metrics.jsonl) · [Historical 50B](../baselines/50b/metrics.jsonl) · [MuonAdamW code](../muon.py) · [AdamW 4× proposal](PROPOSAL_ADAM.md)
- **Metric and falsification** — Candidate-minus-control frozen CE ≤ −0.010 nats at 2,999,910,400 targets with stable gradients supports the hypothesis. Smaller gains are inconclusive. Persistent instability or Δ ≥ +0.010 falsifies it. The threshold is practical and single-seed.
- **Control and treatment** — Five full-budget arms on Modal H100: `horizon_lr_control` (`6e-4` / `8e-4`), `horizon_lr_x4` (`2.4e-3` / `3.2e-3`), `horizon_lr_muon_x4` (`6e-4` / `3.2e-3`), `horizon_lr_adamw_x4` (`2.4e-3` / `8e-4`), and `ablation_a1_muon_2x` (`6e-4` / `1.6e-3`). Hold the dense ReLU² model (`146,496,016` params), data order and mixture, batch geometry, BF16, PR360, 250-update validation cadence, linear WSD, and optimizer coefficients fixed.
- **Parameters / expected VRAM** — **146,496,016** total, trainable, and deployed, zero auxiliary heads, **108,748,432** active-per-token scalars. Logs for all four non-2× arms (`control`, `x4`, `muon_x4`, `adamw_x4`) and `ablation_a1_muon_2x` report **87,736,320** in Muon, **58,759,696** in AdamW, and **19.29 GiB** peak allocated VRAM. Final-window throughput: `430,376.85` tok/s (`adamw_x4`) and `434,767.50` tok/s (`a1_muon_2x`, `486,224.26` at step 12,810). Peak reserved VRAM remains **Missing**.
- **Starting lineage / data** — Random weights at seed `1337`, zero inherited targets at initial launch; `0` logged replays for `control`, `x4`, `adamw_x4`, and `a1_muon_2x` (`2,999,910,400` exact exposures). Only `horizon_lr_muon_x4` restarted (`latest.pt` at step `12,000`, `≥ 119,603,200` replayed targets). See [data provenance](PROPOSAL.md#data-provenance) for corpus fingerprints (`fp=2d5d8beb...`, `metadata.json` SHA256 `72b2c7cd...`) and frozen hashes.
- **Budget and schedule** — Full runs use 18,310 updates and 2,999,910,400 retained targets. The four recorded 1,500-step pilots used their own shorter schedule. The full-run step-1,500 points measure an earlier checkpoint on the 3B schedule.
- **GPU allocation and cost** — **One NVIDIA H100 80GB HBM3 GPU per run via Modal** (`modal_run.py`, persistent volumes `/vol/data/ultrafineweb_3b` and `/vol/runs`), maintaining single-GPU matched-hardware controls (`1.91754` h control, `1.89717` h joint 4×, `≥ 2.05302` h Muon-only 4×, `2.08744` h AdamW-only 4×, `1.97818` h Muon 2×). GPU UUIDs, prep cost, and billed USD remain **Missing**.
- **Pilot, correctness and ablation** — [Peak LR tests](../tests/test_peak_lr.py) and [launcher tests](../tests/test_modal_peak_lr.py) passed for optimizer-group peaks, schedule, resume safety, and CLI forwarding. All four 2×2 factorial arms (`control`, `x4`, `muon_x4`, `adamw_x4`) plus the `ablation_a1_muon_2x` (`2×` Muon) intermediate ablation have now completed full 3B training and evaluation.
- **Stopping and saving** — End at `18,310` updates and save `final_l3_mix.pt`. Preserve logs, checkpoints, and costs of all interrupted segments.
- **Final evaluation and held-out plan** — All full checkpoints have local reloaded frozen CE, position-bucket CE, and unlimited four-task zero-shot scores. The batch-20 Horizon control recheck is archived at [validation_check.json](../submission/runs/horizon_lr_control/evaluations/2026-12-08/validation_check.json) and agrees with the trainer endpoint (its original standalone JSON uses batch 1; see the [control recheck](PROPOSAL.md#standalone-horizon-control-recheck)). Instructor-held-out scores depend on the instructor providing the split.
- **Primary code revisions** — First peak-LR plan `018ab07107a2a0a8f9534713453bc9273e41ae78`; first three eval reports `cb4ddd13ecf18b981dd77624c44804b21b4fb3ad`; `adamw_x4` eval `9b85a28d1805fb608d51cdd008945c6f9ca6d177`; `ablation_a1_muon_2x` eval `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe`. Exact training/resume checkouts and diffs are **Missing locally**.
- **Risks and decision** — Retain AdamW 4× with Muon 1× as the iso-parameter candidate. Muon 2× shows an inconclusive change. Muon 4× was worse at both AdamW peaks in the observed results. Replay in the Muon-only 4× arm limits the inference at AdamW 1×. The optimizer-group results do not directly measure the proposed weight-decay mechanism.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns cover the observed trainer segments. Timing ends at completion or the last logged event of an interrupted segment. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/metrics.jsonl) · AdamW 1× / Muon 1× control | [3.008139048](../submission/runs/horizon_lr_control/validation_check.json) (1) | 20.249681 | 2,999,910,400 | 1.91754 | 19.29 | 423,242 |
| [horizon_lr_adamw_x4](../submission/runs/horizon_lr_adamw_x4/metrics.jsonl) · AdamW 4× / Muon 1× | [2.989155143](../submission/runs/horizon_lr_adamw_x4/validation_check.json) (20) | 19.868889 | 2,999,910,400 | 2.08744 | 19.29 | 430,377 |
| [horizon_lr_x4](../submission/runs/horizon_lr_x4/metrics.jsonl) · AdamW 4× / Muon 4× | [2.994690834](../submission/runs/horizon_lr_x4/validation_check.json) (1) | 19.979182 | 2,999,910,400 | 1.89717 | 19.29 | 429,349 |
| [horizon_lr_muon_x4](../submission/runs/horizon_lr_muon_x4/metrics.jsonl) · AdamW 1× / Muon 4× | [3.019187573](../submission/runs/horizon_lr_muon_x4/validation_check.json) (1) | 20.474651 | ≥3,119,513,600 | ≥2.05302 | 19.29 | 423,612 |
| [ablation_a1_muon_2x](../submission/runs/ablation_a1_muon_2x/metrics.jsonl) · AdamW 1× / Muon 2× | [3.002951153](../submission/runs/ablation_a1_muon_2x/validation_check.json) (20) | 20.144900 | 2,999,910,400 | 1.97818 | 19.29 | 434,768 |

Relative to the batch-20 Horizon control recheck, the final CE deltas are **−0.018984** (AdamW-only 4×), **−0.013448** (joint 4×), **−0.005188** (Muon-only 2×), and **+0.011049** (Muon-only 4×). The joint 4× run had the highest benchmark average of the 16 downloaded runs (**44.851%**). The Muon-only 4× run leads the control by **0.014899** at step 1,500 and trails by **0.011049** at final. Its first segment logged through step 12,730 and restarted from step 12,000, so it trained on at least 119,603,200 replayed targets. The archived batch-1 evaluations of the joint and Muon-only arms agree with their batch-20 trainer endpoints to less than `5e-8` nats.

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

### Historical 1,500-step Horizon pilots

All four started from random weights with seed `1337`, shared data fingerprint `0adf6e6a0e8716fab8a53c9afb8223aaaf94a6a80803cd501e3df60b13917f1b`, and logged 245,760,000 targets each without resumes on H100 80GB HBM3. CE is from the trainer. The times span each trainer start to completion and total **1.34149 GPU-h**.

| Pilot | AdamW / Muon peak LR | Final CE | Trainer GPU-h | Peak allocated GiB |
|---|---|---:|---:|---:|
| `horizon_lr_pilot_control` | `0.0006 / 0.0008` | 3.587785393 | 0.33410 | 19.30 |
| `horizon_lr_pilot_x1_5` | `0.0009 / 0.0012` | 3.513128921 | 0.30826 | 19.29 |
| `horizon_lr_pilot_x2_5` | `0.0015 / 0.0020` | 3.464899465 | 0.34195 | 19.29 |
| `horizon_lr_pilot_x4` | `0.0024 / 0.0032` | 3.445844010 | 0.35718 | 19.29 |

The Horizon control and joint-4× checkpoint bytes match the archived evaluator hashes. The December 8 control rerun exactly reproduces batch-20 CE **3.008138969540596**. Original training job IDs for those two runs remain unavailable after the owner lookup. The pilot rows represent historical work, with raw artifacts and the short-corpus manifest outside the current download. Drop the deferred AdamW-only pilot. Keep the Muon-only restart and its documented exposure and time lower bounds. A clean repeat is conditional on claiming an exact-exposure Muon-4× effect. [Control recheck](../submission/runs/horizon_lr_control/evaluations/2026-12-08/validation_check.json)

## Training commands

Exact historical outer argv and image IDs are **Missing locally**. These commands match [modal_run.py](../modal_run.py) at HEAD `8d656ee`:

```bash
modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --run-name horizon_lr_control --lr 6e-4 --muon-lr 8e-4 --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name horizon_lr_x4 --lr 2.4e-3 --muon-lr 3.2e-3 --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name horizon_lr_muon_x4 --lr 6e-4 --muon-lr 3.2e-3 --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --adamw-x4 --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name ablation_a1_muon_2x --lr 6e-4 --muon-lr 1.6e-3 --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 --run-name ablation_a1_muon_2x
```
