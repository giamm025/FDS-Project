# Track A experiment proposal — AdamW-only 4× peak

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Follow-up ablation of the joint 4× learning-rate recipe.
- **Research question** — Does raising only the AdamW peak to 0.0024 retain the joint recipe's gain when Muon stays at 0.0008?
- **Hypothesis and mechanism** — Larger AdamW updates to the embeddings, norms and sinks may improve learning within the short horizon. Comparing the AdamW-only arm with baseline and joint 4× helps distinguish the AdamW effect from a group interaction. The archived full runs give context for the proposed factor split. [Horizon experiment](PROPOSAL_HORIZON_LR.md)
- **Metric and falsification** — For a matched 1,500-update pilot, require lower final frozen CE and stable gradients to promote. At full budget, a reduction of at least 0.010 nats versus `horizon_lr_control` supports the AdamW-only hypothesis. Use the unrounded control CE **3.0081390477716923**. The joint arm CE **2.9946908336132765** is the interaction reference. A gain smaller than 0.010 is inconclusive, and Δ ≥ +0.010 or persistent instability counts against the hypothesis.
- **Control and treatment** — Share `horizon_lr_pilot_control` for the short test and `horizon_lr_control` for the full test if their manifests and environment match. Hold everything except AdamW peak constant relative to each 1× control. Compare with joint and Muon-only arms for the factorial interpretation, retaining the Muon-only replay caveat.
- **Parameters / expected VRAM** — Planned 146,496,016 total, trainable and deployed, zero auxiliary and unchanged active use. Expected to share control memory geometry. The candidate's own allocated or reserved peak and throughput are **Not yet run**.
- **Start / data / budget** — Planned seed 1337 from random weights and zero inherited targets. Pilot uses the shared `/vol/data/horizon_lr_1500` corpus after preparation. Full run reuses `/vol/data/ultrafineweb_3b` with the control fingerprint in [data provenance](PROPOSAL.md#data-provenance). Hash prepared metadata before launch. No deliberate repeat exposure.
- **Training schedule and allocation** — 245,760,000 targets for the pilot and exactly 2,999,910,400 for the full run, linear warmup/stable/cooldown and default 250-step grid plus final. Prospective single H100 matches the full project's recorded control. Course GPU allocation and planned compute total require confirmation. Realized GPU-hours and measured VRAM are **Not yet run**.
- **Pilot, correctness and ablation** — [Group peak and optimizer resume tests](../tests/test_peak_lr.py) and [Modal wiring tests](../tests/test_modal_peak_lr.py) passed. This is the fourth arm of the 1×/4× AdamW × 1×/4× Muon comparison. Compare identical held-out scoring and record Muon-only replay when interpreting the interaction.
- **Stopping and saving** — Save at update 1,500 for pilot and 18,310 for full. Do not start the full arm until the pilot meets the advancement rule and GPU resources are authorized. If a compatible resume is used, log the input SHA256, inherited exposure and replay.
- **Final evaluation and held-out plan** — Score frozen CE, position buckets and the complete four-task zero-shot suite if the full arm is run. Current Modal defaults to frozen eval batch size 20. Use direct [evaluator commands](PROPOSAL.md#final-artifacts-and-reproduction) at batch size 1 for a match to the archived Horizon CE, or rerun that entire comparison at 20. Instructor-held-out evaluation is pending.
- **Primary code revisions** — Planned convenience flag in `6b97ea6ee56c6f9d91a855c3561d87899e8e4480`, compared against `0f215f6b4d4cd22d2bf6f23e5b13ac58e9d94de1`. Record the deployed training revision and diff before execution.
- **Risks and decision** — Local evidence for either AdamW-only execution is absent. Reserve the interpretation until matched pilot and full metrics are available. An LR interaction and effect of peak scaling on effective regularization remain possible.

## Training commands

These are **planned** commands, verified against the current [Modal launcher](../modal_run.py). Wait for preparation before launching the paired pilot. Reuse an existing planned control only after verifying its fingerprint and evaluation.

```bash
modal run modal_run.py --action prepare --horizon-lr-pilot
modal run --detach modal_run.py --action train --gpu H100 --horizon-lr-pilot --run-name horizon_lr_pilot_control
modal run --detach modal_run.py --action train --gpu H100 --horizon-lr-pilot --adamw-x4

modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --adamw-x4
modal run --detach modal_run.py --action eval --gpu H100 --adamw-x4
```

## Experiment ledger

Exact historical launch strings, run revision/diffs and prepared corpus metadata file hashes are **Missing locally** for recorded runs unless stated. Logs preserve the effective arguments and corpus fingerprint. [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol). Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. End-to-end throughput remains unreported. GPU-hours are derived from trainer timestamps. These are recorded Horizon reference arms. The AdamW-only statuses are below.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| [horizon_lr_control](../runs/horizon_lr_control/metrics.jsonl) | 1× AdamW / 1× Muon | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.91754 | 19.29 / 423242.00 | [3.0081390477716923](../evaluate/output/horizon_lr_control_validation.json) | risultato inconclusivo · control. Use as matched full comparator. |
| [horizon_lr_x4](../runs/horizon_lr_x4/metrics.jsonl) | 4× AdamW / 4× Muon | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.89717 | 19.29 / 429348.84 | [2.9946908336132765](../evaluate/output/horizon_lr_x4_validation.json) | miglioramento · preliminary. Confirm selection and course hardware, finish provenance. |
| [horizon_lr_muon_x4](../runs/horizon_lr_muon_x4/metrics.jsonl) | 1× AdamW / 4× Muon | 1337 | 2,999,910,400 | ≥ 3,119,513,600 | H100 80GB HBM3 / ≥ 2.05302 | 19.29 / 423611.64 | [3.0191875733435154](../evaluate/output/horizon_lr_muon_x4_validation.json) | peggioramento · replayed ablation. Recover replay tails or repeat at exact exposure. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Zero-shot evidence |
|---|---|---|---|---|
| `horizon_lr_control` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1` | [Four tasks](../evaluate/output/horizon_lr_control_benchmarks.json) |
| `horizon_lr_x4` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `5e2323910cbc83694f291af96f5ab4cefe6995f0ff7d6ba7be67860167ab42e4` | [Four tasks](../evaluate/output/horizon_lr_x4_benchmarks.json) |
| `horizon_lr_muon_x4` | `/vol/data/ultrafineweb_3b` | Scratch then same-run `latest.pt` at 12,000. At least 119,603,200 replayed tokens. Historical resume SHA Missing locally. | `466a99af7024cfa1e74ec83493ff7c2f4a62f656d64704f74471973bee33ed74` | [Four tasks](../evaluate/output/horizon_lr_muon_x4_benchmarks.json) |

### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput and checkpoint SHA256 are **Not yet run** in the local record. Planned scratch runs start at zero inherited tokens and expect no restart. Frozen reference hashes follow the common protocol. Prepared manifest file hashes are pending. The linear replay instead requires the recorded 12,817-step root and its missing SHA256.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `horizon_lr_pilot_control` | Horizon / Adam pilot, peaks 0.0006 / 0.0008 | 1337 | 245,760,000 | Planned / Not yet run. Recover if run remotely or use as matched pilot control. |
| `pilot_1500_horizon_lr_adamw_x4` | AdamW-only pilot, peaks 0.0024 / 0.0008 | 1337 | 245,760,000 | Planned / Not yet run. Advance only on stable lower CE than the pilot control. |
| `horizon_lr_adamw_x4` | AdamW-only full, peaks 0.0024 / 0.0008 | 1337 | 2,999,910,400 | Planned / Not yet run. Run after the pilot gate and allocation check. |
