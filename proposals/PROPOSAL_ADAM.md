# Track A experiment proposal — AdamW-only 4× peak

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Follow-up ablation of the joint 4× learning-rate recipe.
- **Research question** — Does raising only the AdamW peak to 0.0024 retain the joint recipe's gain when Muon stays at 0.0008?
- **Hypothesis and mechanism** — Larger AdamW updates to the embeddings, norms and sinks may improve learning within the short horizon. Comparing the AdamW-only arm with baseline and joint 4× helps distinguish the AdamW effect from a group interaction. The archived full runs give context for the proposed factor split. [Horizon experiment](PROPOSAL_HORIZON_LR.md)
- **Metric and falsification** — For a matched 1,500-update pilot, require lower final frozen CE and stable gradients to promote. At full budget, a reduction of at least 0.010 nats versus `horizon_lr_control` supports the AdamW-only hypothesis. Use the unrounded control CE **3.0081390477716923**. The joint arm CE **2.9946908336132765** is the interaction reference. A gain smaller than 0.010 is inconclusive, and Δ ≥ +0.010 or persistent instability counts against the hypothesis.
- **Control and treatment** — Share `horizon_lr_pilot_control` for the short test and `horizon_lr_control` for the full test if their manifests and environment match. Hold everything except AdamW peak constant relative to each 1× control. Compare with joint and Muon-only arms for the factorial interpretation, retaining the Muon-only replay caveat.
- **Parameters and VRAM** — The full trainer logged 146,496,016 trainable parameters, 87,736,320 in Muon and 58,759,696 in AdamW. Peak allocated was 19.29 GiB. Peak reserved VRAM is Missing.
- **Start / data / budget** — The full run started from random weights at seed 1337 with zero inherited targets. Its `/vol/data/ultrafineweb_3b` fingerprint matches the control and recovered manifest. The pilot design uses `/vol/data/horizon_lr_1500`. [Data provenance](PROPOSAL.md#data-provenance)
- **Training schedule and allocation** — The full run used linear warmup/stable/cooldown and the default 250-step grid plus final. It completed exactly 2,999,910,400 targets on one NVIDIA H100 80GB HBM3. The 245,760,000-target pilot was planned. Pilot execution and course allocation approval are Missing.
- **Pilot, correctness and ablation** — [Group peak and optimizer resume tests](../tests/test_peak_lr.py) and [Modal wiring tests](../tests/test_modal_peak_lr.py) passed. This is the fourth arm of the 1×/4× AdamW × 1×/4× Muon comparison. Compare identical held-out scoring and record Muon-only replay when interpreting the interaction.
- **Stopping and saving** — The full run saved `final_l3_mix.pt` at update 18,310. The planned pilot stops and saves at update 1,500. Its outcome and the original full-run promotion rationale are Missing.
- **Final evaluation and held-out plan** — The full arm has archived frozen CE at batch size 20, position buckets and the complete four-task zero-shot suite. Use a common validation batch size for the factorial comparison. Instructor-held-out evaluation is pending. [Evaluator commands](PROPOSAL.md#final-artifacts-and-reproduction)
- **Primary code revisions** — Planned convenience flag in `6b97ea6ee56c6f9d91a855c3561d87899e8e4480`, compared against `0f215f6b4d4cd22d2bf6f23e5b13ac58e9d94de1`. Record the deployed training revision and diff before execution.
- **Risks and decision** — The full run is complete. Its archived CE is 2.9891551434993744 at batch size 20, recovered from both trainer validation and standalone evaluation. The batch-1 control's archived CE is 3.0081390477716923. The numerical difference is −0.018984 nats, rounded. Verify the 0.010 criterion under common evaluator geometry before making the matched claim. The Muon-only replay limits the factorial interpretation.

## Training commands

These are reproduction commands for the current launcher. Exact historical argv is **Missing**. The pilot commands describe the original plan. [Modal launcher](../modal_run.py)

```bash
modal run modal_run.py --action prepare --horizon-lr-pilot
modal run --detach modal_run.py --action train --gpu H100 --horizon-lr-pilot --run-name horizon_lr_pilot_control
modal run --detach modal_run.py --action train --gpu H100 --horizon-lr-pilot --adamw-x4

modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --adamw-x4
modal run --detach modal_run.py --action eval --gpu H100 --adamw-x4
```

## Experiment ledger

Exact historical launch strings and run revisions/diffs are **Missing locally**. Logs preserve the effective arguments and corpus fingerprint. Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. GPU-hours are derived from trainer timestamps. These are recorded Horizon reference arms. The AdamW-only statuses are below. [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol)

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `horizon_lr_control` | 1× AdamW / 1× Muon | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.91754 | 19.29 / 423242.00 | [3.0081390477716923](../evaluate/output/horizon_lr_control_validation.json) | risultato inconclusivo · control. Use as matched full comparator. |
| `horizon_lr_x4` | 4× AdamW / 4× Muon | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.89717 | 19.29 / 429348.84 | [2.9946908336132765](../evaluate/output/horizon_lr_x4_validation.json) | miglioramento · preliminary. Confirm selection and course hardware, finish provenance. |
| `horizon_lr_muon_x4` | 1× AdamW / 4× Muon | 1337 | 2,999,910,400 | ≥ 3,119,513,600 | H100 80GB HBM3 / ≥ 2.05302 | 19.29 / 423611.64 | [3.0191875733435154](../evaluate/output/horizon_lr_muon_x4_validation.json) | peggioramento · replayed ablation. Recover replay tails or repeat at exact exposure. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Zero-shot evidence |
|---|---|---|---|---|
| `horizon_lr_control` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1` | [Four tasks](../evaluate/output/horizon_lr_control_benchmarks.json) |
| `horizon_lr_x4` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `5e2323910cbc83694f291af96f5ab4cefe6995f0ff7d6ba7be67860167ab42e4` | [Four tasks](../evaluate/output/horizon_lr_x4_benchmarks.json) |
| `horizon_lr_muon_x4` | `/vol/data/ultrafineweb_3b` | Scratch then same-run `latest.pt` at 12,000. At least 119,603,200 replayed tokens. Historical resume SHA Missing locally. | `466a99af7024cfa1e74ec83493ff7c2f4a62f656d64704f74471973bee33ed74` | [Four tasks](../evaluate/output/horizon_lr_muon_x4_benchmarks.json) |

The evaluator records final checkpoint SHA256 `c223849c0d1862b7b9d4e6b0ba1e15b64e1a4482c8c1ba0d9141497bed6ab793`. Checkpoint bytes are **Missing** in the recovery locations. [Zero-shot suite](../evaluate/output/horizon_lr_adamw_x4_benchmarks.json) · [Position buckets](../evaluate/output/horizon_lr_adamw_x4_position.json)

### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput and checkpoint SHA256 are **Not yet run** in the local record. Planned scratch runs start at zero inherited tokens and expect no restart. Frozen reference hashes follow the common protocol. Prepared manifest file hashes are pending. The linear replay instead requires the recorded 12,817-step root and its missing SHA256.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `horizon_lr_pilot_control` | Horizon / Adam pilot, peaks 0.0006 / 0.0008 | 1337 | 245,760,000 | Planned / Not yet run. Recover if run remotely or use as matched pilot control. |
| `pilot_1500_horizon_lr_adamw_x4` | AdamW-only pilot, peaks 0.0024 / 0.0008 | 1337 | 245,760,000 | Planned / Not yet run. Advance only on stable lower CE than the pilot control. |

## Recovered full run

`horizon_lr_adamw_x4` starts once at step 0 with seed 1337 and no resume input. It completed 18,310 updates at 163,840 targets per update, with exactly 2,999,910,400 exposures and zero logged replay. The recorded peaks are AdamW 0.0024 and Muon 0.0008. The effective model uses ReLU², `d_ff=3072`, two KV heads, `ple_static_scale=none` and global RoPE fraction 0. The historical start fields omit `ple_pre_norm`. The data directory is `/vol/data/ultrafineweb_3b`. Its logged fingerprint matches the recovered manifest. [Data hashes](PROPOSAL.md#data-provenance)

The recorded trainer interval is 7,514.769438743591 seconds (2.087435955206553 GPU-hours) from `start` to `complete`. `env.txt` records NVIDIA H100 80GB HBM3, driver 620.70.06, CUDA UMD 13.5, PyTorch 2.8.0+cu128, PyTorch CUDA 12.8 and FlashAttention 2.8.3.post1. Final-window throughput was 430,376.84649607755 targets/s. The logged windows ending at steps 12,750 and 18,000 recorded 482,285.0443569356 and 432,930.6968368809 targets/s. The log shows one norm above 1.0 at step 1 and zero out of 1,830 samples after step 10. The highest sampled pre-clip norm after step 10 was 0.9384452104568481. No sampled losses or gradients were non-finite, and no OOM or training error was found in the log.

| Validation update | Frozen CE |
|---:|---:|
| 250 | 5.0601334273815155 |
| 1,000 | 3.8044257909059525 |
| 12,750 (last scheduled validation before cooldown) | 3.1691054552793503 |
| 18,310 | 2.9891551434993744 |

The local final checkpoint SHA256 `c223849c0d1862b7b9d4e6b0ba1e15b64e1a4482c8c1ba0d9141497bed6ab793` matches the standalone evaluation. The original launch revision and diff, outer CLI, reserved VRAM, GPU UUID and provider billing remain Missing. [Frozen validation](../evaluate/output/horizon_lr_adamw_x4_validation.json) · [Position buckets](../evaluate/output/horizon_lr_adamw_x4_position.json) · [Four tasks](../evaluate/output/horizon_lr_adamw_x4_benchmarks.json)
