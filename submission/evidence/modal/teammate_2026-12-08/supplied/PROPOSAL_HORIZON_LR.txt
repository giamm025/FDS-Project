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
- **GPU allocation and cost** — One **NVIDIA H100 80GB HBM3** per arm (`1.91754` h control, `1.89717` h joint 4×, `≥ 2.05302` h Muon-only 4×, `2.08744` h AdamW-only 4×, `1.97818` h Muon 2×). Approved course allocation, GPU UUIDs, prep cost, and billed USD remain **Missing**.
- **Pilot, correctness and ablation** — [Peak LR tests](../tests/test_peak_lr.py) and [launcher tests](../tests/test_modal_peak_lr.py) passed for optimizer-group peaks, schedule, resume safety, and CLI forwarding. All four 2×2 factorial arms (`control`, `x4`, `muon_x4`, `adamw_x4`) plus the `ablation_a1_muon_2x` (`2×` Muon) intermediate ablation have now completed full 3B training and evaluation.
- **Stopping and saving** — End at `18,310` updates and save `final_l3_mix.pt`. Preserve logs, checkpoints, and costs of all interrupted segments.
- **Final evaluation and held-out plan** — The selected Horizon control now has local batch-20 frozen CE, position-bucket CE and an unlimited four-task re-evaluation from 2026-12-08. Its batch-20 CE agrees with the archived recheck. Historical `horizon_lr_x4` CE, bucket and benchmark reports were restored from Git revision `1bdebc175706dd8d6c8e3a8aade56befe256a2e3`; its checkpoint is still absent locally. See the [control recheck](PROPOSAL.md#standalone-horizon-control-recheck). Instructor-held-out scores depend on the instructor providing the split.
- **Primary code revisions** — First peak-LR plan `018ab07107a2a0a8f9534713453bc9273e41ae78`; first three eval reports `cb4ddd13ecf18b981dd77624c44804b21b4fb3ad`; `adamw_x4` eval `9b85a28d1805fb608d51cdd008945c6f9ca6d177`; `ablation_a1_muon_2x` eval `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe`. Exact training/resume checkouts and diffs are **Missing locally**.
- **Risks and decision** — Retain AdamW 4× with Muon 1× as the iso-parameter candidate. Muon 2× shows an inconclusive change. Muon 4× was worse at both AdamW peaks in the observed results. Replay in the Muon-only 4× arm limits the inference at AdamW 1×. The optimizer-group results do not directly measure the proposed weight-decay mechanism.

## Experiment ledger

### Selected control provenance — recovery on 2026-12-08

The selected control is the artifact under `miniple-storage/runs/horizon_lr_control`
in **`pierbattisti-2114213`**, per the owner's instruction. Keep the same-named
artifact in `filo-pierbatti3` separate: its training hardware, timings and costs
must not be assigned to this selected control without establishing lineage.

The recovered batch-20 frozen report records **CE 3.008138969540596**,
perplexity **20.24967956629325**, step **18,310**, and **2,999,910,400** training
tokens. Its recorded checkpoint SHA256 is
`743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1`.
The checkpoint downloaded into `runs/horizon_lr_control` was independently hashed
on 2026-12-08 and matches this SHA256. Its embedded metadata confirms seed 1337,
AdamW peak 0.0006, Muon peak 0.0008, microbatch 20, accumulation 4, context 2048,
linear cooldown, PR360 with full softmax at cooldown, and data fingerprint
`2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`.
The saved zero-based step 18,309 corresponds to 18,310 completed updates.

The new full evaluation is app `ap-ArRZPW5IgQXUFvYFykRLLz`, call
`fc-01M9B4E4NVYAH0HCEP6S69BPM8`, function `fu-PBo4Zo6GUgZPq2QvOEuRms`,
image `im-o9GhjtghXoG6xgvB40J4Gu`, container `ta-01M9B4E4WVQH6YP203S1KKEBGR`.
`read_job_records.py` reports successful execution on one H100, requested CPU 3
and memory 6,144 MiB, starting 2026-12-08 15:30:31.353177 UTC, execution
287.863645 seconds. The Dec 8 billing snapshot totals USD **0.36132815** for this
app; usage may settle later. Keep this evaluation cost separate from training.
The report has no sample limit, zero truncated requests and the full sample counts
10,042 / 1,838 / 2,376 / 1,172. Avg4 is **44.550469%**. The previously recorded
control Avg4 was **44.485%**; retain it as an earlier evaluator result rather than
interpreting the new value as a training improvement. The benchmark JSON omits
checkpoint hash and scoring batch size, so its linkage relies on the adjacent
CE/bucket reports, log and job evidence.

`read_job_records.py` identifies the **evaluation** call as
`fc-01M962F4WZE34WAWFJDQVKM3XS`, app `ap-I1ZIVNag7ch4xE3dtp8f3a`,
function `fu-qDE8KYAFVzfNO6jAfGqqsb`, image `im-o9GhjtghXoG6xgvB40J4Gu`,
container `ta-01M962F53GFZ64DVBS0DPPW44R`: one `H100!`, 3 requested CPU cores,
6,144 MiB requested RAM, successful execution **24.969732 s**, starting
**2026-12-06 16:19:55.878468 UTC**. The app's Dec 6 billing export totals
**USD 0.05561652** (GPU 0.05325898, CPU 0.00176164, memory 0.00059590).
This is app-level evaluation usage, including any failed startup resources;
app stats report one successful call, two containers and one container error.
It is neither the training cost nor a training-speed measurement. This app has
zero recorded training calls in the inspected Dec 6 window.

Raw exports, commands, stderr and the selected reports are in
[`runs/_recovery/horizon_modal/pierbattisti-2114213`](../runs/_recovery/horizon_modal/pierbattisti-2114213).
The Nov 29 billing search for `horizon_lr_x4` in `filo-pierbatti3` identifies
candidate app `ap-HFyhCbovZ6H3tjv1Fw0LdB` by the matching hourly H100 window;
both lifecycle and direct retained-info queries return `NotFoundError`.
Its training image/function IDs remain unavailable. Do not equate this billing
candidate with a verified call-to-run association.

**Recovered training evidence:** `runs/horizon_lr_control.7z` contains an identical
checkpoint, independently streamed and SHA256-checked against the selected local
checkpoint. Its accompanying `metrics.jsonl`, `train.log` and `env.txt` were
extracted into `runs/_recovery/control_archive_20261208/horizon_lr_control` and
restored into the control directory without overwriting the new evaluation.
These archive-associated logs contain 74 validations, one start, no logged resume,
and 1.9175417874 trainer hours. Their final CE agrees with the current recheck.
`env.txt` reports NVIDIA H100 80GB HBM3. This establishes that the selected weights
are identical to the archived weights; account storage location does not establish
a different training trajectory or GPU. The local checkpoint inventory counts
146,496,016 state-dict scalars, matching the model's parameter inventory.
The audit and extracted checkpoint metadata are saved under
`runs/_recovery/horizon_modal/control_audit_20261208`.

**Remaining lineage gap:** exact historical outer training command, deployed
commit/dirty patch, GPU UUID, reserved VRAM, original training call/image and
verified training billing remain open. The evaluation history supplies no commit.
The identical archive checkpoint allows use of its associated logs, but does not
recover the original deployment record. The x4 restored reports are historical
evaluation evidence, not a newly executed evaluation or a fresh checkpoint hash.

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns cover the observed trainer segments. Timing ends at completion or the last logged event of an interrupted segment. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../runs/horizon_lr_control/metrics.jsonl) · selected checkpoint, AdamW 1× / Muon 1× | [3.008138970](../runs/horizon_lr_control/validation_check.json) (20) | 20.249680 | 2,999,910,400; no logged replay | 1.91754 | 19.29 | 423,242 |
| [horizon_lr_adamw_x4](../runs/horizon_lr_adamw_x4/metrics.jsonl) · AdamW 4× / Muon 1× | [2.989155143](../runs/horizon_lr_adamw_x4/validation_check.json) (20) | 19.868889 | 2,999,910,400 | 2.08744 | 19.29 | 430,377 |
| [horizon_lr_x4](../runs/horizon_lr_x4/metrics.jsonl) · AdamW 4× / Muon 4× | [2.994690834](../runs/horizon_lr_x4/validation_check.json) (1) | 19.979182 | 2,999,910,400 | 1.89717 | 19.29 | 429,349 |
| [horizon_lr_muon_x4](../runs/horizon_lr_muon_x4/metrics.jsonl) · AdamW 1× / Muon 4× | [3.019187573](../runs/horizon_lr_muon_x4/validation_check.json) (1) | 20.474651 | ≥3,119,513,600 | ≥2.05302 | 19.29 | 423,612 |
| [ablation_a1_muon_2x](../runs/ablation_a1_muon_2x/metrics.jsonl) · AdamW 1× / Muon 2× | [3.002951153](../runs/ablation_a1_muon_2x/validation_check.json) (20) | 20.144900 | 2,999,910,400 | 1.97818 | 19.29 | 434,768 |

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
| [horizon_lr_control](../runs/horizon_lr_control/position_bucket_ce.json) | 3.219460 | 3.016520 | 2.979329 | 2.967619 | 2.977950 |
| [horizon_lr_adamw_x4](../runs/horizon_lr_adamw_x4/position_bucket_ce.json) | 3.198796 | 2.988334 | 2.961018 | 2.951019 | 2.959206 |
| [horizon_lr_x4](../runs/horizon_lr_x4/position_bucket_ce.json) | 3.197484 | 2.997804 | 2.963327 | 2.958896 | 2.965720 |
| [horizon_lr_muon_x4](../runs/horizon_lr_muon_x4/position_bucket_ce.json) | 3.236671 | 3.023814 | 2.986105 | 2.980202 | 2.988119 |
| [ablation_a1_muon_2x](../runs/ablation_a1_muon_2x/position_bucket_ce.json) | 3.211988 | 3.014657 | 2.970487 | 2.963998 | 2.973089 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [horizon_lr_control](../runs/horizon_lr_control/evaluation.json) · 2026-12-08 | 29.675 / 33.091 | 64.200 / 63.003 | 54.545 / 48.022 | 23.123 / 26.365 | 44.550 |
| [horizon_lr_adamw_x4](../runs/horizon_lr_adamw_x4/evaluation.json) | 30.104 / 33.380 | 64.037 / 62.786 | 52.988 / 46.465 | 22.355 / 25.768 | 44.043 |
| [horizon_lr_x4](../runs/horizon_lr_x4/evaluation.json) | 29.884 / 33.280 | 64.581 / 63.819 | 55.177 / 48.022 | 22.696 / 26.365 | 44.851 |
| [horizon_lr_muon_x4](../runs/horizon_lr_muon_x4/evaluation.json) | 29.536 / 33.031 | 63.439 / 62.949 | 54.040 / 47.854 | 23.805 / 26.451 | 44.240 |
| [ablation_a1_muon_2x](../runs/ablation_a1_muon_2x/evaluation.json) | 29.626 / 32.713 | 63.656 / 62.731 | 54.798 / 48.990 | 22.696 / 24.573 | 43.935 |

### Historical 1,500-step Horizon pilots

All four started from random weights with seed `1337`, shared data fingerprint `0adf6e6a0e8716fab8a53c9afb8223aaaf94a6a80803cd501e3df60b13917f1b`, and logged 245,760,000 targets each without resumes on H100 80GB HBM3. CE is from the trainer. The times span each trainer start to completion and total **1.34149 GPU-h**.

| Pilot | AdamW / Muon peak LR | Final CE | Trainer GPU-h | Peak allocated GiB |
|---|---|---:|---:|---:|
| `horizon_lr_pilot_control` | `0.0006 / 0.0008` | 3.587785393 | 0.33410 | 19.30 |
| `horizon_lr_pilot_x1_5` | `0.0009 / 0.0012` | 3.513128921 | 0.30826 | 19.29 |
| `horizon_lr_pilot_x2_5` | `0.0015 / 0.0020` | 3.464899465 | 0.34195 | 19.29 |
| `horizon_lr_pilot_x4` | `0.0024 / 0.0032` | 3.445844010 | 0.35718 | 19.29 |

The pilot rows above come from a prior audit. Their raw artifacts and the 1,500-step prepared manifest are outside the current download. Drop the deferred AdamW-only pilot. Keep the Muon-only restart in the cost and exposure ledger. Recover the old step-12,000 `latest.pt` checksum, exit reason and any unlogged tail if available. A clean repeat is conditional on claiming an exact-exposure Muon-4× effect. [Remaining evidence and decisions](../MISSING_DATA.md)

## Recovery checks on Modal

### Corpus verification on Modal — 2026-12-08

Both profiles' current `data/ultrafineweb_3b/metadata.json` files were retrieved
and are byte-identical: SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`.
Their canonical JSON fingerprint matches the two original training start records.
The recovered metadata and preparation logs identify dataset revisions, seed,
shuffle buffer, input-shard count, packing policy, source mixture and preparation
package versions. The four live training shard hashes, validation, tokenizer and
declared uint16 file sizes were independently verified on the selected account's
read-only volume against the [data hash table](PROPOSAL.md#data-provenance).
The selected control checkpoint also matches its reported SHA256 on that volume.

No dedicated filtering, document-level split, exact-duplicate or near-duplicate
audit manifest was found in the root/data/runs inventories of either account.
The packing-policy statement is not a completed leakage audit. Current hashes
cannot prove historical immutability, and metadata fingerprints do not hash the
training bytes. The original account is paused and refused a CPU audit launch;
its live full-corpus rehash was not completed through local storage reads.
Three interrupted local read attempts and the refused launch are retained in the
recovery summary; none trained a model or changed the volume.

The completed audit used one requested CPU, 256 MiB RAM, zero GPUs and zero
training-token exposures. Its worker elapsed time was 20.351369 seconds, with a
billing snapshot of **USD 0.00030471**. App `ap-wHhDQ1vHmVaZCLPvM4wWho`,
call `fc-01M9B5YSZQCKGH47FKBT65YB7K`, image `im-q7IMY5b4abGThyYiMbt805`.
The hash-worker time excludes provisioning and local recovery work; it is not a
training or end-to-end speed measurement. `read_job_records.py` captured the
audit's resource and call records. The 1,500-step pilot metadata and preparation
log were also recovered; this supplies the formerly missing pilot metadata hash.

### Original training jobs and billing — 2026-12-08

The original account's six training files (`metrics.jsonl`, `train.log`, `env.txt`
for both runs) were read from storage and SHA256-matched to the local copies.
They contain no app, function, call, container or image identifiers. Across both
profiles, lifecycle/info/layout/history/task/log queries for the two candidate
apps return `NotFoundError`; direct stats queries also fail. The legacy
`AppGetObjects` API is unimplemented. Therefore the original function ID needed
by `read_job_records.py` could not be recovered for these training jobs.

The Nov 29 resource billing export remains available:

| Run candidate by hourly window | App | App usage USD |
|---|---|---:|
| `horizon_lr_control` | `ap-f4M00ZwA07tKIRtMrO10g6` | 7.97677412 |
| `horizon_lr_x4` | `ap-HFyhCbovZ6H3tjv1Fw0LdB` | 7.87204154 |

These are measured app-level CPU/GPU/memory charges, with **unverified run
attribution**. Do not combine them with evaluation or recovery charges or claim
that they are signed-off training costs. Original training image IDs, call IDs,
deployment commit/patch and an exact call-to-run billing join remain unavailable.
The public development-set scores remain reportable with these limitations.

Raw manifests, preparation logs, original log hashes, API errors, billing exports,
CPU audit and machine-readable checks are under
[`runs/_recovery/horizon_provenance_20261208`](../runs/_recovery/horizon_provenance_20261208),
with a verified `summary.json`. Reproduce the local comparison with
`python scripts/summarize_modal_provenance.py` once those evidence files and the
prior hash inventory are present. These corpus/job records add no new training run.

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
