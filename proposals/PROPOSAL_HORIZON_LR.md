# Track A experiment proposal — Horizon-scaled peak learning rates

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Does jointly raising the AdamW and Muon peak learning rates by four times improve quality at the fixed 3B horizon?
- **Hypothesis and mechanism** — The historical 3B and 50B runs use the same group peaks despite different horizons. Larger updates may improve learning over 18,310 updates. Muon learning rate also changes the integrated effect of Muon weight decay at a fixed coefficient. Joint peak scaling is the main recipe change. The 2× and 4× Muon-only arms probe dose, and the 4× AdamW-only arm probes which group drives the joint effect. [Historical 3B](../baselines/3b/metrics.jsonl) · [Historical 50B](../baselines/50b/metrics.jsonl) · [MuonAdamW code](../muon.py)
- **Metric and falsification** — Candidate-minus-control frozen CE ≤ −0.010 nats at 2,999,910,400 targets with stable gradients supports the hypothesis. Smaller gains are inconclusive. Persistent instability or Δ ≥ +0.010 counts against it. The threshold is practical and single-seed.
- **Control and treatment** — `horizon_lr_control` uses AdamW 0.0006 / Muon 0.0008, `horizon_lr_x4` uses 0.0024 / 0.0032, and `horizon_lr_muon_x4` uses 0.0006 / 0.0032. Keep the dense ReLU² model, data order and mixture, batch geometry, BF16, PR360, 250-update validation cadence, linear WSD and optimizer coefficients fixed. The recorded full arms used H100s of the same model.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, zero auxiliary and unchanged active use. The full logs report 87,736,320 in Muon and 58,759,696 in AdamW. Peak allocation is 19.29 GiB for each full arm. The proposal recorded no numerical VRAM forecast.
- **Starting lineage / data** — Random weights at seed 1337, no pretrained checkpoint and zero inherited targets at initial launch. Only the Muon-only arm restarted. See the [common provenance](PROPOSAL.md#data-provenance) for corpus fingerprints and frozen hashes. The prior local preflight recorded a `metadata.json` hash `d7b59a11f3b6755bdf9fb6cd882a4614de0060583c35f30ee5528c7959a68107`. There is no evidence tying those particular bytes to the Modal runs.
- **Budget and schedule** — 18,310 updates for full arms and 1,500 for planned short screens. The short recipe uses 1,000 stable updates including 62 warmup updates, mix after 714 updates and 500 cooldown updates. Compare short arms at updates 1,000, 1,250 and final 1,500 and log gradient norms and Muon weight RMS.
- **GPU allocation and cost** — Full results ran on one H100 80GB HBM3 per arm. The original paper trail for hardware approval, prep cost and GPU billing is missing locally. The single-segment intervals and the Muon ablation's partial timed segments are in the ledger.
- **Pilot, correctness and ablation** — Execution evidence for the 1×, 1.5×, 2.5× and 4× short runs and the full-run promotion rationale are Missing. The peak LR and launcher tests passed for optimizer-group peaks, schedule, resume safety and CLI forwarding. The Muon-4× ablation replayed targets. The AdamW-only full arm completed with zero logged replay. [Peak LR tests](../tests/test_peak_lr.py) · [Launcher tests](../tests/test_modal_peak_lr.py) · [AdamW evidence](PROPOSAL_ADAM.md#recovered-full-run)
- **Stopping and saving** — End at the prescribed update and save `final_l3_mix.pt`. Stop on nonfinite gradients or unrecoverable faults and preserve logs, checkpoints and cost of every attempt.
- **Final evaluation and held-out plan** — The three original full arms have reloaded frozen CE, position diagnostics and all four zero-shot benchmarks. Their CE reports used batch size 1 with BF16/Flash/Liger. AdamW-4× and Muon-2× have the same artifact types at validation batch size 20. [Reproduction and held-out plan](PROPOSAL.md#final-artifacts-and-reproduction)
- **Primary code revisions** — First peak-LR plan `018ab07107a2a0a8f9534713453bc9273e41ae78` on base `f597f29ba81ef265e31cb9289bdab4e749ab5097`. [Archived reports](../evaluate/output/horizon_lr_x4_validation.json) landed in `cb4ddd13ecf18b981dd77624c44804b21b4fb3ad`. Exact training and resume revisions are missing locally.
- **Risks and decision** — Verified CE of **2.9946908336132765** for joint 4× versus **3.0081390477716923** for the control (rounded Δ **−0.013448**), both with exact logged exposure. Muon-only CE **3.0191875733435154** (rounded Δ **+0.011049**) records at least **119,603,200** replayed targets. The joint result supports reporting a preliminary matched single-seed improvement selected through screening. The AdamW mechanism, weight-decay effect and replication on the course GPU remain open.

## Training commands

Exact historical outer argv and image IDs are **Missing locally**. Run the preflight on the same prepared bytes and use this current Modal reproduction of the recorded configurations. The Muon ablation used the same configuration for its restart with `--resume latest`. The old input checkpoint SHA256 is **Missing locally**.

```bash
modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --run-name horizon_lr_control --lr 6e-4 --muon-lr 8e-4
modal run --detach modal_run.py --action train --gpu H100 --run-name horizon_lr_x4 --lr 2.4e-3 --muon-lr 3.2e-3
modal run --detach modal_run.py --action train --gpu H100 --run-name horizon_lr_muon_x4 --lr 6e-4 --muon-lr 3.2e-3
```

The planned short screen can use the current Modal `--horizon-lr-pilot` preparation and training flags. Run all four on the same device class and exact same prepared corpus.

```bash
modal run modal_run.py --action prepare --horizon-lr-pilot
modal run --detach modal_run.py --action train --gpu H100 --horizon-lr-pilot --run-name horizon_lr_pilot_control --lr 6e-4 --muon-lr 8e-4
modal run --detach modal_run.py --action train --gpu H100 --horizon-lr-pilot --run-name horizon_lr_pilot_x1_5 --lr 9e-4 --muon-lr 1.2e-3
modal run --detach modal_run.py --action train --gpu H100 --horizon-lr-pilot --run-name horizon_lr_pilot_x2_5 --lr 1.5e-3 --muon-lr 2e-3
modal run --detach modal_run.py --action train --gpu H100 --horizon-lr-pilot --run-name horizon_lr_pilot_x4 --lr 2.4e-3 --muon-lr 3.2e-3
```

On an allocated Linux GPU, the equivalent short schedule can be set using the local launcher.

```bash
pilot=data/horizon_lr_1500
python prepare_data.py --out-dir "$pilot" --stage1-tokens 163840000 \
  --decay-tokens 81920000 --mix-start-tokens 116981760
python train.py --data-dir "$pilot" --validate-data-only
DATA_DIR="$pilot" OUT_DIR=runs/horizon_lr_pilot_control \
  STAGE1_TOKENS=163840000 DECAY_TOKENS=81920000 MIX_START_TOKENS=116981760 \
  WARMUP_TOKENS=10000000 bash scripts/train.sh --lr 6e-4 --muon-lr 8e-4
```

The raw logs have zero pre-clip gradient norms above 1.0 among the 1,830 logged updates after step 10 in each of the 1× and joint 4× runs. The Muon-only log has zero among 1,904 observations after step 10, including replay. These are sampled diagnostics. They support stability in the observed windows.

## Experiment ledger

Exact historical launch strings and run revisions/diffs are **Missing locally**. The matching Modal manifest hashes are in the master proposal. Logs preserve the effective arguments and corpus fingerprint. [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol). Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. End-to-end throughput remains unreported. GPU-hours are derived from trainer timestamps. For the stored Horizon CE reports, evaluator batch size is 1. The underlying full log grid includes 74 scheduled/final observations per uninterrupted arm.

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

The A1 interval spans 7,121.4576923 seconds from trainer `start` through `complete`. Local checkpoint SHA256 `79aaaf4d0718242bedf0da5ae792ff3ca650e45a0afdcddacad02ef432eda73d` matches the standalone evaluation. A1's corpus fingerprint matches the Modal full-corpus manifest. A1 had a numerical CE reduction versus the archived 1× score. Connecting the 2× and 4× outcomes to an LR or weight-decay dose effect requires accounting for the 4× arm's replay and matching the standalone evaluator. [Recovery ledger](PROPOSAL.md#recovered-run-provenance) · [A1 zero-shot suite](../evaluate/output/ablation_a1_muon_2x_benchmarks.json) · [A1 position buckets](../evaluate/output/ablation_a1_muon_2x_position.json) · [AdamW-only evidence](PROPOSAL_ADAM.md#experiment-ledger)

### Interrupted segments for `horizon_lr_muon_x4`

| Start after update | Resume inherited targets | Last logged update | Logged duration (s) | Replay into next segment from logged updates |
|---:|---:|---:|---:|---:|
| 0 | 0 | 12,730 | 4664.883 | ≥ 119,603,200 |
| 12,000 | 1,966,080,000 | 18,310 | 2725.974 | None after completion |

Abrupt-stop tails, interruption cause, previous checkpoint SHA256s and total billed GPU time are **Missing locally**. A logged last update gives a lower bound. Keep interrupted rows and final trajectory rows in the raw evidence.

### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput and checkpoint SHA256 are **Not yet run** in the local record. Planned scratch runs start at zero inherited tokens and expect no restart. Frozen reference hashes follow the common protocol. Prepared manifest file hashes are pending. The linear replay instead requires the recorded 12,817-step root and its missing SHA256.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `horizon_lr_pilot_control` | Horizon / Adam pilot, peaks 0.0006 / 0.0008 | 1337 | 245,760,000 | Planned / Not yet run. Recover if run remotely or use as matched pilot control. |
| `horizon_lr_pilot_x1_5` | Joint pilot, peaks 0.0009 / 0.0012 | 1337 | 245,760,000 | Planned / Not yet run. Preserve initial plan and recover its promotion evidence if available. |
| `horizon_lr_pilot_x2_5` | Joint pilot, peaks 0.0015 / 0.0020 | 1337 | 245,760,000 | Planned / Not yet run. Preserve initial plan and recover its promotion evidence if available. |
| `horizon_lr_pilot_x4` | Joint pilot, peaks 0.0024 / 0.0032 | 1337 | 245,760,000 | Planned / Not yet run. Recover why 4× went to full budget. |
| `pilot_1500_horizon_lr_adamw_x4` | AdamW-only pilot, peaks 0.0024 / 0.0008 | 1337 | 245,760,000 | Planned / Not yet run. Advance only on stable lower CE than the pilot control. |

### Recovered factorial arm and intermediate Muon ablation

| Run | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Evidence |
|---|---:|---:|---|---|---|---:|---|
| `horizon_lr_adamw_x4` | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 2.087435955206553 | 19.29 / 430,376.84649607755 | [2.9891551434993744](../evaluate/output/horizon_lr_adamw_x4_validation.json) | One start at step 0, zero logged replay. [Config, checkpoint SHA256 and stability](PROPOSAL_ADAM.md#recovered-full-run) |
| `ablation_a1_muon_2x` | Missing | 2,999,910,400 | Missing | Missing | Missing | [3.0029511526226997](../evaluate/output/ablation_a1_muon_2x_validation.json) | Evaluator checkpoint SHA256 `79aaaf4d0718242bedf0da5ae792ff3ca650e45a0afdcddacad02ef432eda73d`. [Position buckets](../evaluate/output/ablation_a1_muon_2x_position.json) · [Four tasks](../evaluate/output/ablation_a1_muon_2x_benchmarks.json) |

The A1 design changes Muon from 0.0008 to 0.0016 and keeps AdamW at 0.0006. Its effective settings, training fingerprint, logs, revision, replay history and independently verified checkpoint hash are Missing. Both new standalone evaluator reports use batch size 20. The archived Horizon control, joint and Muon-4× evaluations use batch size 1. The archived curves support descriptive comparisons. A matched final CE difference requires a shared evaluator batch size. [A1 design](../Experiments.md)
