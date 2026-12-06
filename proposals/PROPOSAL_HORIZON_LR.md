# Track A experiment proposal — Horizon-scaled peak learning rates

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Complete 2×2 AdamW × Muon factorial + intermediate `2×` Muon LR ablation (`ablation_a1_muon_2x`).
- **Research question** — Does scaling AdamW and/or Muon peak learning rates relative to the `50B` defaults (`6e-4` / `8e-4`) improve quality at the fixed 3B horizon (`18,310` updates), and which optimizer group drives the gain?
- **Hypothesis and mechanism** — The historical 3B and 50B runs use identical group peaks (`6e-4` / `8e-4`) despite a 16.7× shorter horizon. Raising AdamW peak LR (`wd=0.0`) accelerates embedding, PLE-table, norm, and sink learning. Raising Muon peak LR (`wd=0.1`) also increases integrated weight decay (`sum(eta_t * lambda) = 1.2426` at `1×`, `2.4853` at `2×`, `4.9706` at `4×`): `1×` may under-decay initial weights (`tau=12,500` steps), whereas `4×` (`tau=3,125`) overshoots; `2×` (`1.6e-3`, `tau=6,250`) tests the intermediate horizon-scaling sweet spot. [Historical 3B](../baselines/3b/metrics.jsonl) · [Historical 50B](../baselines/50b/metrics.jsonl) · [MuonAdamW code](../muon.py) · [AdamW 4× proposal](PROPOSAL_ADAM.md)
- **Metric and falsification** — Candidate-minus-control frozen CE ≤ −0.010 nats at 2,999,910,400 targets with stable gradients supports the hypothesis. Smaller gains are inconclusive. Persistent instability or Δ ≥ +0.010 falsifies it. The threshold is practical and single-seed.
- **Control and treatment** — Five full-budget arms on Modal H100: `horizon_lr_control` (`6e-4` / `8e-4`), `horizon_lr_x4` (`2.4e-3` / `3.2e-3`), `horizon_lr_muon_x4` (`6e-4` / `3.2e-3`), `horizon_lr_adamw_x4` (`2.4e-3` / `8e-4`), and `ablation_a1_muon_2x` (`6e-4` / `1.6e-3`). Hold the dense ReLU² model (`146,496,016` params), data order and mixture, batch geometry, BF16, PR360, 250-update validation cadence, linear WSD, and optimizer coefficients fixed.
- **Parameters / expected VRAM** — **146,496,016** total, trainable, and deployed, zero auxiliary heads, **108,748,432** active-per-token scalars. Logs for the first three arms report **87,736,320** in Muon, **58,759,696** in AdamW, and **19.29 GiB** peak allocated VRAM. Measured VRAM and throughput for `horizon_lr_adamw_x4` and `ablation_a1_muon_2x` are **Missing locally** (raw Modal logs not pulled).
- **Starting lineage / data** — Random weights at planned seed `1337`, zero inherited targets at initial launch. Only `horizon_lr_muon_x4` restarted (`latest.pt` at step `12,000`, `≥ 119,603,200` replayed targets). See [data provenance](PROPOSAL.md#data-provenance) for corpus fingerprints and frozen hashes. Actual `seed`, `data_fingerprint`, `metadata.json` SHA256, and zero-replay logs for `horizon_lr_adamw_x4` and `ablation_a1_muon_2x` are **Missing locally**.
- **Budget and schedule** — 18,310 updates (`2,999,910,400` targets) for full arms. The originally planned 1,500-update short LR screens (`horizon_lr_pilot_*`) were **Deferred / Skipped** after `comparison.csv` showed `horizon_lr_muon_x4` led `horizon_lr_control` by `−0.0149` at step `1,500` (`3.6748` vs `3.6897`) yet finished `+0.01105` worse at step `18,310`.
- **GPU allocation and cost** — One H100 80GB HBM3 per arm (`1.91754` h control, `1.89717` h joint 4×, `≥ 2.05302` h Muon-only 4×). Approved course allocation, prep cost, GPU billing, and measured GPU-hours for `horizon_lr_adamw_x4` and `ablation_a1_muon_2x` are **Missing locally**.
- **Pilot, correctness and ablation** — [Peak LR tests](../tests/test_peak_lr.py) and [launcher tests](../tests/test_modal_peak_lr.py) passed for optimizer-group peaks, schedule, resume safety, and CLI forwarding. All four 2×2 factorial arms (`control`, `x4`, `muon_x4`, `adamw_x4`) plus the `ablation_a1_muon_2x` (`2×` Muon) intermediate ablation have now completed full 3B training and evaluation.
- **Stopping and saving** — End at `18,310` updates and save `final_l3_mix.pt`. Preserve logs, checkpoints, and costs of all interrupted segments.
- **Final evaluation and held-out plan** — All five full-budget checkpoints have reloaded frozen CE, position-bucket CE, and unlimited four-task zero-shot benchmarks in `evaluate/output/`. Note evaluator batch-size mismatch: the first three arms used `--batch-size 1`, whereas `horizon_lr_adamw_x4` and `ablation_a1_muon_2x` used `--batch-size 20` (control `bs=1` `3.008139048` matches its `bs=20` trainer log `3.008138970` to `< 1e-7` nats). Re-run `horizon_lr_control` at `--batch-size 20` for strict parity. Instructor-held-out evaluation is pending.
- **Primary code revisions** — First peak-LR plan `018ab07107a2a0a8f9534713453bc9273e41ae78`; first three eval reports `cb4ddd13ecf18b981dd77624c44804b21b4fb3ad`; `adamw_x4` eval `9b85a28d1805fb608d51cdd008945c6f9ca6d177`; `ablation_a1_muon_2x` eval `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe`. Exact training/resume checkouts and diffs are **Missing locally**.
- **Risks and decision** — Complete 5-arm synthesis vs `horizon_lr_control` (`3.0081390477716923`):
  1. `horizon_lr_adamw_x4` (`4×` AdamW / `1×` Muon): **2.9891551434993744** (Δ **−0.018984**) → `miglioramento · preliminary` (#1 iso-parameter `146.5M` recipe).
  2. `horizon_lr_x4` (`4×` AdamW / `4×` Muon): **2.9946908336132765** (Δ **−0.013448**) → `miglioramento · superseded by AdamW-only`.
  3. `ablation_a1_muon_2x` (`1×` AdamW / `2×` Muon): **3.0029511526226997** (Δ **−0.005188**) → `risultato inconclusivo` (small gain; avoids 4× Muon overshoot, confirming `2×` is milder than `4×` but much weaker than `4×` AdamW).
  4. `horizon_lr_muon_x4` (`1×` AdamW / `4×` Muon, with replay): **3.0191875733435154** (Δ **+0.011049**) → `peggioramento · falsified`.
  Keep `--muon-lr 8e-4` as the Muon base and `--lr 2.4e-3` as the winning AdamW peak. Raw Modal logs for `horizon_lr_adamw_x4` and `ablation_a1_muon_2x`, `bs=20` control re-eval, and RTX 3090 confirmation remain pending.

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

## Experiment ledger

Raw `runs/horizon_lr_*/` and `runs/ablation_a1_muon_2x/` directories are **Missing locally** (retained on Modal `/vol/runs/`). Fields marked for the first three arms come from the `8a079d4` audit; CE, position buckets, benchmarks, and SHA256s come directly from `../evaluate/output/*.json`.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE (eval bs) | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `horizon_lr_control` | 1× AdamW (`6e-4`) / 1× Muon (`8e-4`) | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.91754 | 19.29 / 423242.00 | [3.0081390477716923](../evaluate/output/horizon_lr_control_validation.json) (`bs=1`) | `risultato inconclusivo · control`. Re-score at `bs=20`. |
| `horizon_lr_adamw_x4` | **4× AdamW (`2.4e-3`) / 1× Muon (`8e-4`)** | Missing locally (planned 1337) | 2,999,910,400 | Missing locally (74 val steps in `comparison.csv`) | Missing locally (H100 intended) | Missing locally | [2.9891551434993744](../evaluate/output/horizon_lr_adamw_x4_validation.json) (`bs=20`) | `miglioramento · preliminary (#1 iso-param)`. Pull Modal logs/ckpt. |
| `horizon_lr_x4` | 4× AdamW (`2.4e-3`) / 4× Muon (`3.2e-3`) | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.89717 | 19.29 / 429348.84 | [2.9946908336132765](../evaluate/output/horizon_lr_x4_validation.json) (`bs=1`) | `miglioramento · superseded by AdamW-only`. |
| `ablation_a1_muon_2x` | 1× AdamW (`6e-4`) / 2× Muon (`1.6e-3`) | Missing locally (planned 1337) | 2,999,910,400 | Missing locally (eval step=18310) | Missing locally (H100 intended) | Missing locally | [3.0029511526226997](../evaluate/output/ablation_a1_muon_2x_validation.json) (`bs=20`) | `risultato inconclusivo`. Confirms `2×` Muon avoids `4×` harm; pull Modal logs. |
| `horizon_lr_muon_x4` | 1× AdamW (`6e-4`) / 4× Muon (`3.2e-3`) | 1337 | 2,999,910,400 | ≥ 3,119,513,600 | H100 80GB HBM3 / ≥ 2.05302 | 19.29 / 423611.64 | [3.0191875733435154](../evaluate/output/horizon_lr_muon_x4_validation.json) (`bs=1`) | `peggioramento · replayed ablation`. Falsified; retain replay caveat. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Position buckets & Zero-shot evidence |
|---|---|---|---|---|
| `horizon_lr_control` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1` | [Position](../evaluate/output/horizon_lr_control_position.json) · [Four tasks](../evaluate/output/horizon_lr_control_benchmarks.json) |
| `horizon_lr_adamw_x4` | Missing locally (`/vol/data/ultrafineweb_3b` planned) | Missing locally (eval `step=18310`, `2,999,910,400` tokens) | `c223849c0d1862b7b9d4e6b0ba1e15b64e1a4482c8c1ba0d9141497bed6ab793` | [Position](../evaluate/output/horizon_lr_adamw_x4_position.json) · [Four tasks](../evaluate/output/horizon_lr_adamw_x4_benchmarks.json) |
| `horizon_lr_x4` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `5e2323910cbc83694f291af96f5ab4cefe6995f0ff7d6ba7be67860167ab42e4` | [Position](../evaluate/output/horizon_lr_x4_position.json) · [Four tasks](../evaluate/output/horizon_lr_x4_benchmarks.json) |
| `ablation_a1_muon_2x` | Missing locally (`/vol/data/ultrafineweb_3b` planned) | Missing locally (eval `step=18310`, `2,999,910,400` tokens) | `79aaaf4d0718242bedf0da5ae792ff3ca650e45a0afdcddacad02ef432eda73d` | [Position](../evaluate/output/ablation_a1_muon_2x_position.json) · [Four tasks](../evaluate/output/ablation_a1_muon_2x_benchmarks.json) |
| `horizon_lr_muon_x4` | `/vol/data/ultrafineweb_3b` | Scratch then same-run `latest.pt` at 12,000 (≥ 119,603,200 replayed). Resume SHA Missing locally. | `466a99af7024cfa1e74ec83493ff7c2f4a62f656d64704f74471973bee33ed74` | [Position](../evaluate/output/horizon_lr_muon_x4_position.json) · [Four tasks](../evaluate/output/horizon_lr_muon_x4_benchmarks.json) |

### Interrupted segments for `horizon_lr_muon_x4`

| Start after update | Resume inherited targets | Last logged update | Logged duration (s) | Replay into next segment from logged updates |
|---:|---:|---:|---:|---:|
| 0 | 0 | 12,730 | 4664.883 | ≥ 119,603,200 |
| 12,000 | 1,966,080,000 | 18,310 | 2725.974 | None after completion |

### Deferred 1,500-step pilots

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `horizon_lr_pilot_control` | Horizon / Adam pilot, peaks 0.0006 / 0.0008 | 1337 | 245,760,000 | Deferred / Skipped (1,500-step LR pilots mis-rank Muon LR). |
| `horizon_lr_pilot_x1_5` | Joint pilot, peaks 0.0009 / 0.0012 | 1337 | 245,760,000 | Deferred / Skipped. |
| `horizon_lr_pilot_x2_5` | Joint pilot, peaks 0.0015 / 0.0020 | 1337 | 245,760,000 | Deferred / Skipped. |
| `horizon_lr_pilot_x4` | Joint pilot, peaks 0.0024 / 0.0032 | 1337 | 245,760,000 | Deferred / Skipped (superseded by full `horizon_lr_x4`). |
| `pilot_1500_horizon_lr_adamw_x4` | AdamW-only pilot, peaks 0.0024 / 0.0008 | 1337 | 245,760,000 | Deferred / Skipped (superseded by full `horizon_lr_adamw_x4`). |
