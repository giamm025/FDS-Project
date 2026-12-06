# Track A experiment proposal — `PLEInjection` Pre-Norm (`--ple-pre-norm`)

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Single-factor iso-parameter architectural ablation (`ablation_a4_ple_pre_norm`).
- **Research question** — Does replacing the post-projection `out_norm` in `PLEInjection` with pre-gate normalization (`x_norm`) — while keeping `out_proj` initialized at `std=0.02` — lower frozen full-vocabulary CE at exactly 2,999,910,400 next-token targets?
- **Hypothesis and mechanism** — In baseline [model.py](../model.py), `PLEInjection(x, ple)` feeds unnormalized residual activations `x` (whose RMS grows with depth from `2.45` to `31.40` in `pilot_5070ti`) into `GELU(gate(x))`, and then applies post-norm `out_norm(out_proj(gate * ple_norm(ple)))`. This creates three defects quantified in [Experiments.md](../Experiments.md): (1) at step 0, `out_norm` rescales 18 random PLE layers to unit variance, injecting `18.0` variance vs `0.256` clean `x_0` variance (`98.6%` noise); (2) large unnormalized `x` pushes `GELU(gate(x))` into piecewise-linear saturation (`RMS 9.74–54.01`); (3) post-`out_norm` cancels gate magnitude scaling and makes `ple.out_proj` scale-invariant, neutralizing Muon weight decay (`0.1`). Moving `RMSNorm(640)` before `gate(x_norm(x))` and dropping `out_norm` while preserving `std=0.02` on `out_proj` cuts step-0 PLE noise variance ~440× (`18.0 → 0.041`), keeps `gate` RMS in `O(1)`, and restores gating sparsity and Muon weight decay. *(Note: clean `x_18` stays ~92.8% aligned with `x_0` at step 0, so initial tied-head CE starts around `~12.14` vs `10.52` before decaying in ~10 warmup steps.)*
- **Metric and falsification** — Full-vocabulary next-token CE on the frozen `128 × 2,048` validation set via `scripts/evaluate_loss.py` at 2,999,910,400 training targets. Candidate-minus-control ΔCE ≤ −0.010 nats relative to `horizon_lr_control` (`3.0081390477716923`) — or a clean directional win ≤ −0.007 nats with `ple_gate_rms_by_layer` in `O(1)` (`~0.5–2.5`) and stable `ple_out_proj_rms_by_layer` — supports the hypothesis. ΔCE > −0.007 or `out_proj` norm divergence falsifies it.
- **Control and treatment** — `horizon_lr_control` uses `--no-ple-pre-norm` (post-`out_norm`). `ablation_a4_ple_pre_norm` sets `--ple-pre-norm` (`x_norm` before `gate`, no `out_norm`), holding scratch init, seed `1337`, AdamW `6e-4`, Muon `8e-4`, `n_kv_heads=2`, `d_ff=3072`, `local_window=256`, `global_rope_fraction=0.0`, `ple_static_scale=none`, PR360 before cooldown, linear WSD, BF16, and Modal H100 class fixed.
- **Parameters / expected VRAM** — **146,496,016** exact total, trainable, and deployed parameters (`Δ = 0`: `-11,520` `out_norm` weights replaced by `+11,520` `x_norm` weights across 18 layers): **87,736,320** in Muon (`wd=0.1`) and **58,759,696** in AdamW (`wd=0.0`, including `ple.x_norm.weight`). Zero auxiliary heads; **108,748,432** active-per-token scalars. Teammate recovery (`d5d5b0d`) confirmed `ablation_a4_ple_pre_norm` logged exact parameter counts, **19.30 GiB** peak allocated VRAM, **470,090.98** tok/s (step 12,810), and **418,375.08** tok/s (final window). Peak reserved VRAM and raw logs for `pilot_200_a4_ple_pre_norm` remain **Missing**.
- **Start / data / budget** — Random initialization, seed `1337`, zero inherited weights/tokens. Pilot uses `/vol/data/pilot_32m` (`32,768,000` targets = 200 updates); full run uses `/vol/data/ultrafineweb_3b` (`2,999,910,400` targets = 18,310 updates, 250-update eval grid). Teammate recovery (`d5d5b0d`) confirmed `ablation_a4_ple_pre_norm` started once at step 0 (`resume=null`), consumed **2,999,910,400** exact exposures (0 logged replays), used seed `1337`, matched `/vol/data/ultrafineweb_3b` (`fp=2d5d8beb...`, `metadata.json` SHA256 `72b2c7cd...`), and logged layer RMS at step 250 and final (with initial `--eval-at-start` disabled on the full run). Exact step-0 CE (from pilot), summarized per-layer `ple_gate_rms_by_layer` / `ple_out_proj_rms_by_layer` tables, and raw `pilot_200_a4_ple_pre_norm` logs remain **Missing**.
- **GPU allocation and cost** — `ablation_a4_ple_pre_norm` ran on **NVIDIA H100 80GB HBM3** (`env.txt`: driver `620.70.06`, CUDA UMD `13.5`, PyTorch `2.8.0+cu128`, CUDA `12.8`, FlashAttention `2.8.3.post1`) for **7,258.0951 s** (**2.01614** logged trainer GPU-hours). GPU UUID, approved course allocation, billed USD, `pilot_200_a4_ple_pre_norm` timing/environment, and eval job costs remain **Missing**.
- **Pilot, correctness and ablation** — Mandatory 200-step engineering pilot `pilot_200_a4_ple_pre_norm` completed and reached standalone frozen CE **5.217235580086708** (down from step-0 `~12.14` well below the `5.6` gate). CPU unit tests [test_ple_pre_norm.py](../tests/test_ple_pre_norm.py) cover legacy `out_norm` parity, exact `146,496,016` params (`x_norm` routed to AdamW `wd=0.0` not Muon), `>100×` step-0 variance reduction and scale-invariant `gate` RMS under `20×` input scaling, causality + non-zero step-0 gradients, eager `ple_diagnostics` preservation, `--ple-pre-norm` CLI/resume guard, and `modal_run.py` wiring. **Note**: Linux/CUDA test execution at HEAD `8d656ee` is pending verification on the Windows host.
- **Stopping and saving** — Stop at 200 updates (`pilot_200_a4_ple_pre_norm`) or 18,310 updates (`ablation_a4_ple_pre_norm`) and save `final_l3_mix.pt`. Preserve all interrupted/failed attempts and log any replay if resumed.
- **Final evaluation and held-out plan** — Standalone frozen CE (`--batch-size 20`, CUDA BF16, FlashAttention, Liger), position-bucket CE, and unlimited four-task zero-shot benchmarks (`limit=null`, `truncated_requests=0`) are archived in `evaluate/output/` for `ablation_a4_ple_pre_norm`, alongside frozen CE and position buckets for `pilot_200_a4_ple_pre_norm`. Note `horizon_lr_control` validation/position JSONs used `--batch-size 1` vs `--batch-size 20` here; re-run `horizon_lr_control` at `--batch-size 20` for strict batch-size parity. Instructor-held-out test evaluation is pending.
- **Primary code revisions** — `PLEInjection` pre-norm, `ple_diagnostics`, `tests/test_ple_pre_norm.py`, and evaluation JSONs landed in Git `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe`. Exact deployed training commit/dirty diff and Modal image ID are **Missing locally**.
- **Risks and decision** — `ablation_a4_ple_pre_norm` achieved frozen CE **2.9980889037251472** (PPL **20.047188184133244**) with **zero logged replays** on H100 (`2.01614` h, `19.30 GiB`, max grad norm after step 10 = `3.6404`, `5` logged norms > 1.0 including warmup, 0 non-finite records), **−0.010050** nats below `horizon_lr_control` (`3.0081390477716923`) at **exact zero parameter delta**, clearing the `≤ −0.010` support threshold (position gains strongest at `0–255`: −0.017711 and `256–511`: −0.021226; HellaSwag `acc_norm=33.509%`, highest across all 17 full runs, though `Avg4=43.826%` vs `44.485%` control). Status: `miglioramento · preliminary` (iso-parameter mechanism validated). Pending: extract/tabulate per-layer `ple_gate_rms_by_layer` & `ple_out_proj_rms_by_layer` from `ablation_a4_ple_pre_norm/metrics.jsonl` and recover `pilot_200_a4_ple_pre_norm` logs (including step-0 CE).

## Training and evaluation commands

Exact historic outer launch stdout/shell logs are **Missing locally**. The commands below match [modal_run.py](../modal_run.py) and [EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md](../EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md) at revision `8d656ee`:

```bash
# Modal H100 (intended/documented workflow)
modal run modal_run.py --action prepare --pilot
modal run --detach modal_run.py --action train --gpu H100 --pilot \
  --run-name pilot_200_a4_ple_pre_norm --ple-pre-norm --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 \
  --run-name pilot_200_a4_ple_pre_norm --no-run-benchmarks

modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 \
  --run-name ablation_a4_ple_pre_norm --ple-pre-norm --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 \
  --run-name ablation_a4_ple_pre_norm

# Equivalent local RTX 3090 / Linux worker invocation
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
GPU_ID="${GPU_ID:?Set assigned GPU}" OUT_DIR=runs/confirm_a4_ple_pre_norm \
  bash scripts/train.sh --ple-pre-norm --seed 1337
```

## Experiment ledger

Raw `ablation_a4_ple_pre_norm` H100 logs, exact exposure count (`0` replays), `19.30 GiB` peak, `418,375.08` final tok/s, and verified checkpoint hash were recovered on `origin/main` (`d5d5b0d`); raw `pilot_200_a4_ple_pre_norm` logs and summarized per-layer RMS tables remain **Missing**.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE (eval bs) | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `horizon_lr_control` | Baseline post-`out_norm` (`--no-ple-pre-norm`) | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.91754 | 19.29 / 423242.00 | [3.0081390477716923](../evaluate/output/horizon_lr_control_validation.json) (`bs=1`) | `risultato inconclusivo · control`. Re-score at `bs=20` for strict parity. |
| `pilot_200_a4_ple_pre_norm` | `--ple-pre-norm`, 200-step pilot (`146,496,016` params) | Missing (planned 1337) | 32,768,000 | Missing (eval step=200) | Missing | Missing | [5.217235580086708](../evaluate/output/pilot_200_a4_ple_pre_norm_validation.json) (`bs=20`) | `miglioramento · engineering pilot`. Recover `metrics.jsonl` (incl. step-0 CE & gate/out_proj RMS). |
| `ablation_a4_ple_pre_norm` | `--ple-pre-norm`, full 3B (`146,496,016` params) | 1337 | 2,999,910,400 | 2,999,910,400 (0 replays) | H100 80GB HBM3 / 2.01614 | 19.30 / 418375.08 | [2.9980889037251472](../evaluate/output/ablation_a4_ple_pre_norm_validation.json) (`bs=20`) | `miglioramento · preliminary`. Extract per-layer gate/out_proj RMS summary. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Position buckets & Zero-shot evidence |
|---|---|---|---|---|
| `horizon_lr_control` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1` | [Position](../evaluate/output/horizon_lr_control_position.json) · [Four tasks](../evaluate/output/horizon_lr_control_benchmarks.json) |
| `pilot_200_a4_ple_pre_norm` | Missing (`/vol/data/pilot_32m` planned) | Missing (eval `step=200`, `32,768,000` tokens) | `f2289b2150550c8eb74d0ad53f9bb3dc075341295f8050564e26706b8bcfd24d` | [Position](../evaluate/output/pilot_200_a4_ple_pre_norm_position.json) · Benchmarks skipped (`--no-run-benchmarks`) |
| `ablation_a4_ple_pre_norm` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume (`step=0→18,310`). | `60e00ccc0c44de0cb8778d39d8ca55631fc008dcfe3bd0b081435bbde0c78572` | [Position](../evaluate/output/ablation_a4_ple_pre_norm_position.json) · [Four tasks](../evaluate/output/ablation_a4_ple_pre_norm_benchmarks.json) |

### Position-bucket CE & Zero-shot summary (`ablation_a4_ple_pre_norm` vs `horizon_lr_control`)

- **Position buckets (`262,144` targets)**: `0–255`: **3.201749** (Δ `−0.017711`), `256–511`: **2.995294** (Δ `−0.021226`), `512–1023`: **2.969123** (Δ `−0.010206`), `1024–2047`: **2.962355** (Δ `−0.005263`), `256–2047_agg`: **2.968995** (Δ `−0.008956`).
- **Zero-shot (no limit, `truncated_requests=0`)**: HellaSwag `acc_norm=33.509% ± 0.47%` (`acc=29.835%`), PIQA `acc=63.003% ± 1.13%` (`acc_norm=63.493%`), ARC-Easy `acc=53.451% ± 1.02%` (`acc_norm=45.833%`), ARC-Challenge `acc_norm=25.341% ± 1.27%` (`acc=21.843%`), `Avg4=43.826%` (vs `44.485%` control).
