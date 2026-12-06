# Track A experiment proposal — Iso-parameter SwiGLU FFN

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Does an iso-parameter SwiGLU FFN lower exact-budget frozen CE compared with ReLU²?
- **Hypothesis and mechanism** — Replace two bias-free ReLU² matrices at width 3,072 with three bias-free SwiGLU matrices at width 2,048. A SiLU gate modulates a parallel up projection before the down projection. The residual output projection is zero-initialized in both arms. Gating may improve feature selection. Matrix shapes and Muon update geometry also change, so the treatment is the whole FFN design at equal parameter count. [Shazeer, arXiv:2002.05202v1](https://arxiv.org/abs/2002.05202v1) · [So et al., arXiv:2109.08668v2](https://arxiv.org/abs/2109.08668v2)
- **Metric and falsification** — Compare final frozen CE at exactly 2,999,910,400 targets. Δ ≤ −0.010 nats supports the hypothesis, Δ ≥ +0.010 is a deterioration, and the interval between them is inconclusive. The historical CE is separate context.
- **Control and treatment** — The intended control uses ReLU², `d_ff=3072`, on the same L4, corpus, seed, data order, BF16/compiler settings and PR360/WSD recipe. `track_a_swiglu_d2048` used `swiglu` and `2048`. The same-fingerprint H100 ReLU² control and the RTX 5070 Ti reference are exploratory comparisons. A matched L4 control is **Not yet run** in the local record.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, zero auxiliary, and the same active parameter count under a shared accounting convention. Each arm has 70,778,880 FFN matrix weights across 18 layers plus 11,520 FFN norm weights. Gate and up activations affect memory independently of parameter count. The full L4 run logged a 19.26 GiB allocated peak.
- **Start / data / budget** — Random weights, seed 1337, zero inherited targets, no recorded resume on the full run. See [data provenance](PROPOSAL.md#data-provenance) for the Modal 3B fingerprint and the common hashes. The 200-update pilot uses 32,768,000 planned targets and a separate short schedule. The full run kept the 250-update grid, PR360 before cooldown and full CE during cooldown.
- **GPU allocation and cost** — One L4 for the full run. Exact allocation approval, training-process and billed GPU-hours, and prep costs are missing locally. For the completed run, use the measured interval in the ledger.
- **Pilot, correctness and ablation** — `pilot_swiglu` completed 200 updates (`32,768,000` targets, `0.44089` logged GPU-hours) on Modal `NVIDIA L4` (`torch 2.8.0+cu128`, `cuda 12.8`, `flash_attn 2.8.3.post1`) with zero resumes, peak `19.26 GiB`, `41,337.01` Stage-1 / `37,158.30` Stage-2 tok/s, max `grad_norm` after step 10 = `0.7805` (0 clips > 1.0), and trainer frozen CE `5.715727001428604`. Raw logs (`runs/pilot_swiglu/`) are now pulled locally from Modal (`final_l3_mix.pt` remains on Modal). [SwiGLU tests](../tests/test_swiglu.py) passed, covering iso-parameter and optimizer-group counts, gate equations, causal forward behavior, gradients, accumulation and resume guards. ReGLU² width 2,048 holds gating and FFN geometry fixed while changing its activation. It was deferred after screening.
- **Stopping and saving** — Save the pilot and final checkpoint at their planned budgets. Keep all failed pilots and stop an unstable run on nonfinite loss or persistent failures.
- **Final evaluation and held-out plan** — The full SwiGLU artifact has reloaded frozen CE and unlimited four-task results. Use the [common commands](PROPOSAL.md#final-artifacts-and-reproduction) and retain task metrics and standard errors. Instructor-held-out evaluation is pending.
- **Primary code revisions** — Implementation origin `0ed31c09bcbdfe223080b53f4a764d11034ff7bf` and [model implementation](../model.py). Git `65091f5fc880117383fd9c253ef8ce8eb9611362` archives derived curves. Exact model launch source and diff are missing locally.
- **Risks and decision** — SwiGLU scored **3.0135404616594315**. Its differences versus the H100 ReLU² PLE control and local `pilot_5070ti` are **+0.004030** and **+0.004656** nats respectively, rounded. With unmatched training hardware and small effects, classify it as a numerical negative and inconclusive. Keep the result and defer ReGLU² unless the FFN study is reopened.

## Training commands

Exact historic outer argv is **Missing locally**. These current Modal commands reproduce the recorded SwiGLU configuration and specify the originally used L4. Run preparation before training. The prospective controls and ablation use the same prepared bytes.

```bash
modal run modal_run.py --action prepare --pilot
modal run --detach modal_run.py --action train --gpu L4 --pilot --run-name pilot_swiglu --ffn-type swiglu --d-ff 2048
modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu L4 --run-name track_a_swiglu_d2048 --ffn-type swiglu --d-ff 2048
modal run --detach modal_run.py --action train --gpu L4 --run-name track_a_control_l4 --ffn-type relu2 --d-ff 3072
modal run --detach modal_run.py --action train --gpu L4 --run-name track_a_reglu2_d2048 --ffn-type reglu2 --d-ff 2048
```

The `pilot_swiglu` logs (`runs/pilot_swiglu/{metrics.jsonl,train.log,env.txt}`) and checkpoint (`runs/pilot_swiglu/final_l3_mix.pt`, `1,407,287,519` bytes, SHA256 `940faf962434185cb4edef5c018c7db2a51d83d53cfa4946a3b9f5cc0e871a57`) were recovered from Modal `miniple-storage`: `32,768,000` targets (`200` steps), seed `1337`, zero resumes, `data_fingerprint=ab06ee4589f5f8bd151f5ecf83150a901eb2e764cce49d22c48c90927321ff8a`, trainer frozen CE `5.715727001428604`, peak `19.26 GiB`, `41,337.01` Stage-1 / `37,158.30` Stage-2 tok/s, and `0.44089` logged GPU-hours (`1587.216` s). Only a standalone `evaluate_loss.py` JSON is not generated (unneeded for a falsified smoke pilot). [Curve and diagnostics](../evaluate/output/confronta_swiglu.csv) compare with the RTX 5070 Ti run and are exploratory.

## Experiment ledger

Exact historical launch strings, run revision/diffs and prepared corpus metadata file hashes are **Missing locally** for recorded runs unless stated. Logs preserve the effective arguments and corpus fingerprint (`runs/pilot_5070ti/` and `runs/track_a_swiglu_d2048/` — plus [env.txt](../runs/track_a_swiglu_d2048/env.txt) confirming `NVIDIA L4`, `torch 2.8.0+cu128`, `cuda 12.8`, `flash_attn 2.8.3.post1` — are present locally; `runs/track_a_ple_scale_none/` is **Missing locally** and retained on Modal). [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol). Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. End-to-end throughput remains unreported. GPU-hours are derived from trainer timestamps. The H100 and RTX runs below are exploratory control rows. The primary L4 match is still planned.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| [pilot_5070ti](../runs/pilot_5070ti/metrics.jsonl) | Local linear ReLU² reference, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | RTX 5070 Ti (previous proposal) / 11.03939 | 4.48 / 76532.79 | [3.008884519338608](../evaluate/output/pilot_5070ti_validation_check.json) | risultato inconclusivo · reference. Use as exploratory cooldown comparison. |
| `track_a_ple_scale_none` | No PLE scale, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 2.41558 | 19.29 / 418650.60 | [3.009510323405266](../evaluate/output/track_a_ple_scale_none_validation_check.json) | risultato inconclusivo · control. Retain as PLE comparator. |
| [track_a_swiglu_d2048](../runs/track_a_swiglu_d2048/metrics.jsonl) | SwiGLU FFN, width 2048 | 1337 | 2,999,910,400 | 2,999,910,400 | L4 / 21.66157 | 19.26 / 35605.66 | [3.0135404616594315](../evaluate/output/track_a_swiglu_d2048_validation_check.json) | risultato inconclusivo · numerical deterioration. Defer ReGLU² and recover pilot evidence. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Zero-shot evidence |
|---|---|---|---|---|
| `pilot_5070ti` | `data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `ae1680185dcbd4d31d0f0d37da211c611ab6172bec781d3d82cbb208cced9ddf` | [Four tasks](../evaluate/output/pilot_5070ti_evaluation.json) |
| `track_a_ple_scale_none` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `f5c36abad36cb0d80077621b4fa1f757c19b524b2ed8833aafcdbffb07ed18e2` | [Four tasks](../evaluate/output/track_a_ple_scale_none_evaluation.json) |
| `track_a_swiglu_d2048` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `a3ec2ac89bae6d7964766c8312923e6d8100d44b9de2a80c808028d4cd9dffe9` | [Four tasks](../evaluate/output/track_a_swiglu_d2048_evaluation.json) |

| Run | Config and seed | Targets | GPU-hours | Result and action |
|---|---|---|---|---|
| `pilot_swiglu` | L4 (`env.txt`), SwiGLU `d_ff=2048`, seed `1337`, `/vol/data/pilot_32m` (`fp=ab06ee45...`), 0 resumes, peak `19.26 GiB`, `37,158.30` final tok/s (`41,337.01` S1), SHA256 `940faf962434185cb4edef5c018c7db2a51d83d53cfa4946a3b9f5cc0e871a57` | 32,768,000 | 0.44089 | `risultato inconclusivo`. Trainer frozen CE `5.715727001428604`. Standalone `evaluate_loss.py` JSON not run (superseded by full `track_a_swiglu_d2048`). |

### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput and checkpoint SHA256 are **Not yet run** in the local record. Planned scratch runs start at zero inherited tokens and expect no restart. Frozen reference hashes follow the common protocol. Prepared manifest file hashes are pending. The linear replay instead requires the recorded 12,817-step root and its missing SHA256.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `track_a_control_l4` | Full L4 ReLU² / NoPE control | 1337 | 2,999,910,400 | Planned / Not yet run. Run only if needed for FFN or RoPE confirmation. |
| `track_a_reglu2_d2048` | ReGLU² mechanism ablation | 1337 | 2,999,910,400 | Planned / Not yet run. Deferred after SwiGLU screening. |
