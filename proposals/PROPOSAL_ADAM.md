# Track A experiment proposal — AdamW-only 4× peak

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Fourth arm of the 2×2 AdamW × Muon horizon-LR factorial ablation (`horizon_lr_adamw_x4`).
- **Research question** — Does raising only the AdamW peak to `0.0024` retain (or exceed) the joint 4× recipe's gain when Muon stays at `0.0008`?
- **Hypothesis and mechanism** — Raising AdamW peak LR (`wd=0.0`) by 4× accelerates updates on `token_embedding`, `ple_embedding`, all `nn.RMSNorm` gains (including QK-norm), and `sink_logits` over the 3B horizon without increasing Muon's integrated weight decay (`sum(eta_t * lambda) = 1.2426` vs `4.9706` at 4× Muon). Comparing `horizon_lr_adamw_x4` with `horizon_lr_control`, `horizon_lr_x4`, and `horizon_lr_muon_x4` isolates the AdamW contribution from the Muon effect. [Horizon experiment](PROPOSAL_HORIZON_LR.md)
- **Metric and falsification** — Full-vocabulary next-token CE on the frozen `128 × 2,048` validation set via `scripts/evaluate_loss.py` at 2,999,910,400 training targets. A reduction ΔCE ≤ −0.010 nats versus `horizon_lr_control` (**3.0081390477716923**) supports the AdamW-only hypothesis; ΔCE > −0.010 is inconclusive and ΔCE ≥ +0.010 or persistent instability falsifies it. `horizon_lr_x4` (**2.9946908336132765**) is the joint-scaling reference.
- **Control and treatment** — `horizon_lr_control` uses AdamW `6e-4` / Muon `8e-4`. `horizon_lr_adamw_x4` raises only AdamW to `2.4e-3` (`4×`) while holding Muon (`8e-4`), model architecture (`146,496,016` params), seed (`1337`), data order, mixture, batch geometry, PR360/WSD schedule, and Modal H100 class fixed.
- **Parameters / expected VRAM** — **146,496,016** total, trainable, and deployed parameters (**87,736,320** Muon, **58,759,696** AdamW), zero auxiliary heads, **108,748,432** active-per-token scalars. Teammate recovery (`420c734`) confirmed `horizon_lr_adamw_x4` logged exact parameter counts, **19.29 GiB** peak allocated VRAM, and **430,376.85** tok/s final window (`482,285.04` at step 12,750; `432,930.70` at step 18,000). Peak reserved VRAM remains **Missing**.
- **Start / data / budget** — Random weights, seed `1337`, zero inherited weights/tokens, `18,310` updates (`2,999,910,400` exact exposures, 0 logged replays, 250-update evaluation grid). `horizon_lr_adamw_x4` used `/vol/data/ultrafineweb_3b` matching the recovered Modal manifest (`fp=2d5d8beb...`, `metadata.json` SHA256 `72b2c7cd...`), and [comparison.csv](../evaluate/output/comparison.csv) records all 74 validation points (`s250=5.060133`, `s1000=3.804426`, `s12750=3.169105`, `s18310=2.989155`).
- **GPU allocation and cost** — `horizon_lr_adamw_x4` ran on **NVIDIA H100 80GB HBM3** (`env.txt`: driver `620.70.06`, CUDA UMD `13.5`, PyTorch `2.8.0+cu128`, CUDA `12.8`, FlashAttention `2.8.3.post1`) for **7,514.7694 s** (**2.08744** logged trainer GPU-hours), matching `horizon_lr_control` (`1.91754` h). GPU UUID, approved course allocation, billed USD, and eval job costs remain **Missing**.
- **Pilot, correctness and ablation** — [Group peak and optimizer resume tests](../tests/test_peak_lr.py) and [Modal wiring tests](../tests/test_modal_peak_lr.py) passed. The 1,500-update short pilots (`horizon_lr_pilot_control`, `pilot_1500_horizon_lr_adamw_x4`) were **Deferred / Skipped**: empirical trajectory evidence in [comparison.csv](../evaluate/output/comparison.csv) showed that `horizon_lr_muon_x4` beat `horizon_lr_control` by `−0.0149` nats at step `1,500` (`3.6748` vs `3.6897`) before regressing to `+0.01105` at step `18,310` (`3.0192` vs `3.0081`), making 1,500-step pilots unreliable for ranking LR recipes.
- **Stopping and saving** — Completed at update `18,310` (`2,999,910,400` tokens) and saved `/vol/runs/horizon_lr_adamw_x4/final_l3_mix.pt`.
- **Final evaluation and held-out plan** — Standalone frozen CE (`--batch-size 20`, CUDA BF16, FlashAttention, Liger), position-bucket CE, and unlimited four-task zero-shot benchmarks (`limit=null`, `truncated_requests=0`) are archived in `evaluate/output/`. Note that `horizon_lr_adamw_x4_validation.json` used `--batch-size 20` whereas `horizon_lr_control_validation.json` used `--batch-size 1` (control `bs=1` `3.008139048` agrees with its `bs=20` trainer log `3.008138970` to `< 1e-7` nats in `comparison.csv`; re-run both at `--batch-size 20` for strict parity). Instructor-held-out test evaluation is pending.
- **Primary code revisions** — Convenience `--adamw-x4` flag added in `6b97ea6ee56c6f9d91a855c3561d87899e8e4480`; evaluation outputs and updated `comparison.csv` / `comparison.png` committed in `9b85a28d1805fb608d51cdd008945c6f9ca6d177`. Exact deployed training commit/diff and Modal image ID are **Missing locally**.
- **Risks and decision** — `horizon_lr_adamw_x4` achieved frozen CE **2.9891551434993744** (PPL **19.868889038470265**) with **zero logged replays** on H100 (`2.08744` h, `19.29 GiB`, max pre-clip grad norm after step 10 = `0.9384`, `0/1,830` > `1.0` after step 10, 0 non-finite records), **−0.018984** nats below `horizon_lr_control` (`3.0081390477716923`), **−0.005536** nats below joint `horizon_lr_x4` (`2.9946908336132765`), and **−0.030032** nats below `horizon_lr_muon_x4` (`3.0191875733435154`). In [comparison.csv](../evaluate/output/comparison.csv), it beat `horizon_lr_control` monotonically at every single one of the 74 validation points (`step 250`: `5.060133` vs `5.436888`; `step 12750`: `3.169105` vs `3.188721`; `step 18310`: `2.989155` vs `3.008139`). Zero-shot `Avg4=44.043%` (within 1–2 stderr of control `44.485%`). **Conclusion**: >100% of the joint 4× gain came from 4× AdamW while 4× Muon was net harmful at both AdamW levels. Status: `miglioramento · preliminary` (#1 iso-parameter `146.5M` recipe). Pending: `--batch-size 20` control re-eval parity and RTX 3090 disposition.

## Training commands

The commands below match [modal_run.py](../modal_run.py) at revision `6b97ea6ee56c6f9d91a855c3561d87899e8e4480` / `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe`. Exact outer launch logs for `horizon_lr_adamw_x4` are **Missing locally**.

```bash
modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --adamw-x4 --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 --adamw-x4

# Equivalent local RTX 3090 / Linux confirmation command
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
GPU_ID="${GPU_ID:?Set assigned GPU}" OUT_DIR=runs/confirm_horizon_adamw_x4 \
  bash scripts/train.sh --lr 2.4e-3 --muon-lr 8e-4 --seed 1337
```

## Experiment ledger

Raw `runs/horizon_lr_*/` directories are **Missing locally** (retained on Modal `/vol/runs/`). For `horizon_lr_control`, `horizon_lr_x4`, and `horizon_lr_muon_x4`, log-derived metrics (`GPU-hours`, `Peak GiB`, `final targets/s`, `seed=1337`, and `horizon_lr_muon_x4` replay segment) were extracted during the `8a079d4` audit; for `horizon_lr_adamw_x4`, all CE, position-bucket, benchmark, 74-step curve, and SHA256 values come from `../evaluate/output/*` (`9b85a28`), while trainer log fields await Modal retrieval.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE (eval bs) | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `horizon_lr_control` | 1× AdamW (`6e-4`) / 1× Muon (`8e-4`) | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.91754 | 19.29 / 423242.00 | [3.0081390477716923](../evaluate/output/horizon_lr_control_validation.json) (`bs=1`) | `risultato inconclusivo · control`. Re-score at `bs=20` for strict parity. |
| `horizon_lr_x4` | 4× AdamW (`2.4e-3`) / 4× Muon (`3.2e-3`) | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.89717 | 19.29 / 429348.84 | [2.9946908336132765](../evaluate/output/horizon_lr_x4_validation.json) (`bs=1`) | `miglioramento · superseded by AdamW-only`. |
| `horizon_lr_muon_x4` | 1× AdamW (`6e-4`) / 4× Muon (`3.2e-3`) | 1337 | 2,999,910,400 | ≥ 3,119,513,600 | H100 80GB HBM3 / ≥ 2.05302 | 19.29 / 423611.64 | [3.0191875733435154](../evaluate/output/horizon_lr_muon_x4_validation.json) (`bs=1`) | `peggioramento · falsified replayed ablation`. |
| `horizon_lr_adamw_x4` | **4× AdamW (`2.4e-3`) / 1× Muon (`8e-4`)** | 1337 | 2,999,910,400 | 2,999,910,400 (0 replays) | H100 80GB HBM3 / 2.08744 | 19.29 / 430376.85 | [2.9891551434993744](../evaluate/output/horizon_lr_adamw_x4_validation.json) (`bs=20`) | `miglioramento · preliminary (#1 iso-param)`. Re-score control at `bs=20`; confirm RTX 3090 disposition. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Position buckets & Zero-shot evidence |
|---|---|---|---|---|
| `horizon_lr_control` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1` | [Position](../evaluate/output/horizon_lr_control_position.json) · [Four tasks](../evaluate/output/horizon_lr_control_benchmarks.json) |
| `horizon_lr_x4` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `5e2323910cbc83694f291af96f5ab4cefe6995f0ff7d6ba7be67860167ab42e4` | [Position](../evaluate/output/horizon_lr_x4_position.json) · [Four tasks](../evaluate/output/horizon_lr_x4_benchmarks.json) |
| `horizon_lr_muon_x4` | `/vol/data/ultrafineweb_3b` | Scratch then `latest.pt` at 12,000 (≥ 119,603,200 replayed). Resume SHA Missing locally. | `466a99af7024cfa1e74ec83493ff7c2f4a62f656d64704f74471973bee33ed74` | [Position](../evaluate/output/horizon_lr_muon_x4_position.json) · [Four tasks](../evaluate/output/horizon_lr_muon_x4_benchmarks.json) |
| `horizon_lr_adamw_x4` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume (`step=0→18,310`). | `c223849c0d1862b7b9d4e6b0ba1e15b64e1a4482c8c1ba0d9141497bed6ab793` | [Position](../evaluate/output/horizon_lr_adamw_x4_position.json) · [Four tasks](../evaluate/output/horizon_lr_adamw_x4_benchmarks.json) |

### Position-bucket CE & Zero-shot summary (`horizon_lr_adamw_x4` vs `horizon_lr_control`)

- **Position buckets (`262,144` targets)**: `0–255`: **3.198796** (Δ `−0.020664`), `256–511`: **2.988334** (Δ `−0.028186`), `512–1023`: **2.961018** (Δ `−0.018311`), `1024–2047`: **2.951019** (Δ `−0.016600`), `256–2047_agg`: **2.959206** (Δ `−0.018744`).
- **Zero-shot (no limit, `truncated_requests=0`)**: HellaSwag `acc_norm=33.380% ± 0.47%` (`acc=30.104%`), PIQA `acc=64.037% ± 1.12%` (`acc_norm=62.786%`), ARC-Easy `acc=52.988% ± 1.02%` (`acc_norm=46.465%`), ARC-Challenge `acc_norm=25.768% ± 1.28%` (`acc=22.355%`), `Avg4=44.043%`.

### Deferred short pilots

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `horizon_lr_pilot_control` | Horizon / Adam pilot, peaks 0.0006 / 0.0008 | 1337 | 245,760,000 | Deferred / Skipped (`comparison.csv` proved 1,500-step pilots mis-rank LR recipes). |
| `pilot_1500_horizon_lr_adamw_x4` | AdamW-only pilot, peaks 0.0024 / 0.0008 | 1337 | 245,760,000 | Deferred / Skipped (superseded by completed full-budget `horizon_lr_adamw_x4`). |
