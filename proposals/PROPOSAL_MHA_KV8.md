# Track A experiment proposal — Full Multi-Head Attention (`n_kv_heads=8`)

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Single-factor architectural ablation (`ablation_a3_mha_kv8`).
- **Research question** — Does removing the 4:1 GQA bottleneck (`n_kv_heads=2` → `8`, full MHA) across all 18 layers lower frozen full-vocabulary CE at exactly 2,999,910,400 next-token targets while staying inside the ±10% parameter band?
- **Hypothesis and mechanism** — Baseline MiniPLE ([model.py](../model.py)) uses 4:1 GQA (`n_heads=8`, `n_kv_heads=2`, `head_dim=64`), restricting every position's key/value width to `128` (`0.20 × d_model`). On the 6 global layers attending over 2,048 tokens, 4 query heads share each 64-dim K/V pair. Setting `--n-kv-heads 8` gives every query head an independent K/V head (`kv_width=512`), expands `qkv_proj` from `[768, 640]` to `[1536, 640]`, and merges Q/K/V slices in [muon.py](../muon.py) into one `54 × [512, 640]` Newton-Schulz bucket (reducing Muon buckets from 8 to 7). The trade-off is `+8,847,360` parameters (`+6.04%`, strictly within the `131,846,415–161,145,617` band) and higher K/V activation memory.
- **Metric and falsification** — Full-vocabulary next-token CE on the frozen `128 × 2,048` validation set via `scripts/evaluate_loss.py` at 2,999,910,400 training targets. Candidate-minus-control ΔCE ≤ −0.010 nats relative to `horizon_lr_control` (`3.008138969540596`), paired with position-bucket gains across `512–1023` and `1024–2047` (`256–2047_agg` gain ≥ 0.010 nats), supports the hypothesis. ΔCE > −0.010 or failure to improve `512–2047` buckets counts against the `+6.04%` parameter addition.
- **Control and treatment** — The Horizon control uses 2 KV heads and 146,496,016 parameters. The treatment uses 8 KV heads and 155,343,376 parameters. Both use scratch seed 1337, baseline AdamW/Muon peaks, ReLU² width 3,072, window 256, global NoPE, unscaled PLE, PR360 before linear cooldown, BF16 and one Modal H100. An equal-size GQA control with width 3,456 would test the capacity explanation. The 4-KV-head arm would measure an intermediate dose and would also change parameter count.
- **Parameters / expected VRAM** — **155,343,376** total, trainable, and deployed parameters (`+8,847,360` = `+6.04%`, `5,802,241` below the `161,145,617` Track A cap): **96,583,680** in Muon (`qkv_proj` across 18 layers adds `+8,847,360`) and **58,759,696** in AdamW (`q_norm`/`k_norm` remain shared `nn.RMSNorm(64)`). Zero auxiliary heads. Under the dense + 1 static PLE row active convention, active-per-token parameters are **117,595,792**. For `ablation_a3_mha_kv8`, teammate recovery (`d5d5b0d`) confirmed exact logged counts, **21.00 GiB** peak allocated VRAM, **442,907.95** tok/s (step 12,810) and **389,704.99** tok/s (final window). The pilot peaked at **21.00 GiB allocated**. Peak reserved VRAM remains missing.
- **Start / data / budget** — Random initialization, seed `1337`, zero inherited weights/tokens. Pilot uses `/vol/data/pilot_32m` (`32,768,000` targets = 200 updates); full run uses `/vol/data/ultrafineweb_3b` (`2,999,910,400` targets = 18,310 updates, 250-update eval grid). Teammate recovery (`d5d5b0d`) confirmed `ablation_a3_mha_kv8` started once at step 0 (`resume=null`), consumed **2,999,910,400** exact exposures (0 logged replays), used seed `1337`, and matched the recovered Modal manifest (`fp=2d5d8beb...`, `metadata.json` SHA256 `72b2c7cd...`). The recovered pilot log records seed `1337`, corpus fingerprint `ab06ee45…`, and a resume at step 150 from its own `stage1_end.pt`. The observed segments cover 32,768,000 targets with zero observed replay. The first attempt's unlogged tail and its checkpoint hash remain unknown.
- **GPU allocation and cost** — `ablation_a3_mha_kv8` ran on **one NVIDIA H100 80GB HBM3 GPU via Modal** (`modal_run.py`, persistent volumes `/vol/data/ultrafineweb_3b` and `/vol/runs`; `env.txt`: driver `620.70.06`, CUDA UMD `13.5`, PyTorch `2.8.0+cu128`, CUDA `12.8`, FlashAttention `2.8.3.post1`), maintaining single-GPU matched-hardware controls, for **7,471.6703 s** (**2.07546** logged trainer GPU-hours). Both pilot segments logged the same H100 environment and together account for at least **1,222.7364 s (0.33965 GPU-h)** of trainer time. GPU UUID, billed USD, the first attempt's exit reason, and evaluation costs remain missing.
- **Pilot, correctness and ablation** — The 200-step engineering pilot completed historically. [MHA tests](../tests/test_n_kv_heads.py) cover configuration, parameter and optimizer bucket counts, causality, gradients, checkpoint round-trip and resume guards. They passed in the current CPU suite.
- **Stopping and saving** — Stop at 200 updates (`pilot_200_a3_mha_kv8`) or 18,310 updates (`ablation_a3_mha_kv8`) and save `final_l3_mix.pt`. Preserve all interrupted/failed attempts and log any replay if resumed.
- **Final evaluation and held-out plan** — The full run has local batch-20 frozen CE, position-bucket CE, and unlimited benchmarks. The batch-20 Horizon control recheck is archived at [validation_check.json](../submission/runs/horizon_lr_control/evaluations/2026-12-08/validation_check.json) and agrees with the trainer endpoint (its original standalone JSON uses batch 1; see the [control recheck](PROPOSAL.md#standalone-horizon-control-recheck)). The pilot's CE and position-bucket JSONs are archived under [pilot_200_a3_mha_kv8](../submission/runs/pilot_200_a3_mha_kv8/). Instructor-held-out evaluation awaits the split.
- **Primary code revisions** — Plumbing, `tests/test_n_kv_heads.py`, and evaluation JSONs landed in Git `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe` (on top of `0fc3d5c853ba014359bdf8b0076578e9327edd3b`). Exact deployed training commit/dirty diff and Modal image ID are **Missing locally**.
- **Risks and decision** — The full-MHA configuration has the lowest frozen CE in the downloaded screen and stays within the parameter band. Its improvement includes the additional 8,847,360 parameters. The position buckets show where the CE improved, while the independent effect of KV-head diversity remains untested. Full MHA stays in the screening results alongside the selected AdamW-only experiment.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns cover the observed trainer segments. Timing ends at completion or the last logged event of an interrupted segment. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/metrics.jsonl) · AdamW 1× / Muon 1× control | [3.008139048](../submission/runs/horizon_lr_control/validation_check.json) (1) | 20.249681 | 2,999,910,400 | 1.91754 | 19.29 | 423,242 |
| [ablation_a3_mha_kv8](../submission/runs/ablation_a3_mha_kv8/metrics.jsonl) · Full MHA, 8 KV heads | [2.984170757](../submission/runs/ablation_a3_mha_kv8/validation_check.json) (20) | 19.770101 | 2,999,910,400 | 2.07546 | 21.00 | 389,705 |

The full-MHA run was lower than the Horizon control at **72 of 74** checks, beginning at step 750, and ends **−0.023968** nats lower using the batch-20 control recheck. The improvement includes **−0.022325** nats for positions 256–2047. Its **44.687%** benchmark average is **+0.201 percentage points** versus this control. The change increases model size by 6.04%.

### Validation curves

These values come from the trainer at microbatch 20. The cooldown boundary is step `12,817` at `2,099,937,280` targets. [Comparison CSV](../evaluate/output/comparison.csv) · [Full curves and cooldown zoom](../evaluate/output/comparison.png)

| Run | Points | 1,500 | 12,750 | 13,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `horizon_lr_control` | 74 | 3.689730 | 3.188721 | 3.158484 | 3.008251 | 3.008139 |
| `ablation_a3_mha_kv8` | 74 | 3.672477 | 3.164867 | 3.132821 | 2.984403 | 2.984171 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/position_bucket_ce.json) | 3.219460 | 3.016520 | 2.979329 | 2.967619 | 2.977950 |
| [ablation_a3_mha_kv8](../submission/runs/ablation_a3_mha_kv8/position_bucket_ce.json) | 3.183988 | 2.984811 | 2.954483 | 2.948900 | 2.955625 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../submission/runs/horizon_lr_control/evaluation.json) | 29.695 / 33.031 | 64.255 / 63.166 | 54.461 / 47.980 | 23.038 / 26.195 | 44.485 |
| [ablation_a3_mha_kv8](../submission/runs/ablation_a3_mha_kv8/evaluation.json) | 30.014 / 33.489 | 64.091 / 63.493 | 54.545 / 48.064 | 23.294 / 26.621 | 44.687 |

### Historical pilot and remaining work

`pilot_200_a3_mha_kv8` finished 200 updates with CE **5.673532426357269** at batch 20, **21.00 GiB** peak allocated and **≥0.33965** trainer GPU-hours. It resumed at step 150 from its own `stage1_end.pt`. The first-attempt tail, exit reason and resume-input SHA are unresolved. The evaluator's final SHA256 is `102aba193fc467775bb3eef6eabd229184528a7b611b172b9ebb3b3588b37e8b`, and the pilot reports are archived under [pilot_200_a3_mha_kv8](../submission/runs/pilot_200_a3_mha_kv8/). Preserve the pilot record and skip further pilot scoring.

Remove `ablation_a3_gqa_kv4` from the active plan. Keep `ablation_a3_iso_dff3456` conditional on a parameter-independent mechanism claim or a course ablation requirement. An allowed-size full-MHA recipe result can be reported with the capacity limitation. [Remaining evidence and decisions](../MISSING_DATA.md)

## Training and evaluation commands

Exact historic outer launch stdout/shell logs are **Missing locally**. The commands below match [modal_run.py](../modal_run.py) and [EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md](../EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md) at revision `8d656ee`:

```bash
# Modal H100 (intended/documented workflow)
modal run modal_run.py --action prepare --pilot
modal run --detach modal_run.py --action train --gpu H100 --pilot \
  --run-name pilot_200_a3_mha_kv8 --n-kv-heads 8 --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 \
  --run-name pilot_200_a3_mha_kv8 --no-run-benchmarks

modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 \
  --run-name ablation_a3_mha_kv8 --n-kv-heads 8 --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 \
  --run-name ablation_a3_mha_kv8

# Local Linux/CUDA reproduction command
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
GPU_ID="${GPU_ID:?Set assigned GPU}" OUT_DIR=runs/confirm_a3_mha_kv8 \
  bash scripts/train.sh --n-kv-heads 8
```
