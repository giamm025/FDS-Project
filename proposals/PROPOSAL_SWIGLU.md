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
- **Final evaluation and held-out plan** — `horizon_lr_control` and `track_a_ple_scale_none` have reloaded frozen CE and unlimited four-task results. For `track_a_swiglu_d2048_h100`, standalone `scripts/evaluate_loss.py`, optional `evaluate/position_bucket_ce.py`, and 4-task zero-shot evaluations (`scripts/evaluate.py`) are **Pending** (to be executed separately outside Modal on the downloaded `runs/track_a_swiglu_d2048_h100/final_l3_mix.pt`). Use the [common commands](PROPOSAL.md#final-artifacts-and-reproduction) and retain task metrics and standard errors. Instructor-held-out evaluation is pending.
- **Primary code revisions** — Implementation origin `0ed31c09bcbdfe223080b53f4a764d11034ff7bf` and [model implementation](../model.py). `track_a_swiglu_d2048_h100` launched from Git `5d1cb69d35e072533f9653e0b7c4b210aa607ca0` with the local [modal_run.py](../modal_run.py) launcher update (`modal deploy modal_run.py`).
- **Risks and decision** — On hardware-matched H100 (`track_a_swiglu_d2048_h100`), trainer full-vocabulary frozen CE reached **3.011842332780361** (`PPL 20.324810517950585`; step 12,750 CE `3.194648288190365`): its deltas vs H100 `horizon_lr_control` (`3.0081390477716923`) and `track_a_ple_scale_none` (`3.009510323405266`) are **+0.003703** and **+0.002332** nats respectively. On matched H100 hardware, SwiGLU fails to beat ReLU² (`risultato inconclusivo` / slight numerical deterioration within ±0.010). Run off-Modal standalone evaluations on `runs/track_a_swiglu_d2048_h100/final_l3_mix.pt`, keep ReLU², and defer ReGLU².

## Training commands

Prepare the shared 3B corpus on CPU once before training, then run `track_a_swiglu_d2048_h100` on `NVIDIA H100`:

```bash
modal run modal_run.py --action prepare

# Hardware-matched H100 full-budget run (launched from 5d1cb69d35e072533f9653e0b7c4b210aa607ca0 + modal_run.py update; Modal call fc-01M963Y6FK0N28JK8RFPVX52QW):
modal deploy modal_run.py
python modal_run.py --action train --run-name track_a_swiglu_d2048_h100 --gpu H100 --ffn-type swiglu --d-ff 2048 --seed 1337

# Deferred mechanism ablation (H100):
modal run --detach modal_run.py --action train --gpu H100 --run-name track_a_reglu2_d2048 --ffn-type reglu2 --d-ff 2048 --seed 1337
```

## Experiment ledger

Local `runs/track_a_swiglu_d2048_h100/` contains [env.txt](../runs/track_a_swiglu_d2048_h100/env.txt), [metrics.jsonl](../runs/track_a_swiglu_d2048_h100/metrics.jsonl), [train.log](../runs/track_a_swiglu_d2048_h100/train.log), `final_l3_mix.pt`, `stage1_end.pt`, `mix_start.pt`, and `latest.pt`. Raw directories for `horizon_lr_control` and `track_a_ple_scale_none` are **Missing locally** (retained on teammates' Modal volumes/machines, with H100 logs audited at `8a079d4`). [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol). Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. End-to-end throughput remains unreported. GPU-hours are derived from trainer timestamps.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `horizon_lr_control` | Matched H100 ReLU² control (`1×` AdamW / `1×` Muon) | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.91754 | 19.29 / 423242.00 | [3.0081390477716923](../evaluate/output/horizon_lr_control_validation.json) (`bs=1`) | `risultato inconclusivo · control`. Re-score at `bs=20`. |
| `track_a_ple_scale_none` | H100 ReLU² PLE control (`none` scale) | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 2.41558 | 19.29 / 418650.60 | [3.009510323405266](../evaluate/output/track_a_ple_scale_none_validation_check.json) | `risultato inconclusivo · control`. Secondary H100 comparator. |
| [track_a_swiglu_d2048_h100](../runs/track_a_swiglu_d2048_h100/metrics.jsonl) | SwiGLU FFN, width 2048 (H100 matched) | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 2.15570 | 19.31 / 397548.25 | 3.011842332780361 (trainer; standalone eval pending) | `risultato inconclusivo · numerical deterioration (+0.003703 vs horizon_lr_control)`. Run standalone evals off-Modal; keep ReLU². |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Zero-shot evidence |
|---|---|---|---|---|
| `horizon_lr_control` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1` | [Position](../evaluate/output/horizon_lr_control_position.json) · [Four tasks](../evaluate/output/horizon_lr_control_benchmarks.json) |
| `track_a_ple_scale_none` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `f5c36abad36cb0d80077621b4fa1f757c19b524b2ed8833aafcdbffb07ed18e2` | [Four tasks](../evaluate/output/track_a_ple_scale_none_evaluation.json) |
| `track_a_swiglu_d2048_h100` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume (Modal call `fc-01M963Y6FK0N28JK8RFPVX52QW`). | `d5734dd146cdd93209e0c4a8e01dd09e7a80dd4b93f0fe27041be4dbf5d34574` | Pending (off-Modal) |

Additional failed attempt: the initial `track_a_swiglu_d2048_h100` H100 launch (`ap-WIEQaUg1kDp5B36J59ZyUX`) stopped at step `30/18,310` (`448,387` tok/s, `19.30 GiB`) with `RemoteError: Function call was cancelled by user or a failure` (`run fallita`); its partial volume directory was removed before the clean relaunch (`fc-01M963Y6FK0N28JK8RFPVX52QW`).

### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput, and checkpoint SHA256 are **Not yet run**. Planned scratch runs start at zero inherited tokens and expect no restart.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `track_a_reglu2_d2048` | ReGLU² mechanism ablation (H100) | 1337 | 2,999,910,400 | Planned / Not yet run. Deferred after SwiGLU screening. |
