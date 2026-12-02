# MiniPLE Track A — Next Experiments: Implementation & Execution Guide

> **Repository baseline**: Commit `9b85a28` (`adam results`, 2026-12-02) · Track A (scratch pretraining from random weights, `seed=1337`, exact token budget `2,999,910,400`, comparable parameter band `131,846,415–161,145,617`).
>
> **Purpose**: Agent-ready engineering and execution specification covering (1) the newly landed `horizon_lr_adamw_x4` results and optimizer-base resolution, (2) the Phase A roster of recommended single-factor ablations (including previously proposed worth-a-shot experiments) and the excluded/settled table, (3) exact file-by-file code diffs, resume guards, and CPU unit tests for every unimplemented change, (4) strict pilot-vs-skip policy, and (5) copy-pasteable Modal H100 commands, verification gates, and provenance/ledger requirements per [`docs/PROTOCOL.md`](docs/PROTOCOL.md) and [`AGENTS.md`](AGENTS.md).

---

## 1. Current State & `horizon_lr_adamw_x4` Update

### 1.1 Verified Results of the Complete 2×2 AdamW × Muon Factorial (Modal H100, `/vol/data/ultrafineweb_3b`)

All four runs below share `seed=1337`, `step=18,310`, checkpoint budget `2,999,910,400` targets, `146,496,016` unique parameters (`Muon = 87,736,320`, `AdamW = 58,759,696`), frozen `val_l2.bin` (`cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`), and frozen `tokenizer.json` (`78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`).

| Run | AdamW `--lr` | Muon `--muon-lr` | Eval `bs` | Final Frozen CE | PPL | ΔCE vs `horizon_lr_control` | ΔCE vs `horizon_lr_x4` | `s12750` (Stage-1 End) | Cooldown Drop (`12750→18310`) | Avg4* | Checkpoint SHA256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`horizon_lr_adamw_x4`** *(NEW #1)* | **`2.4e-3` (4×)** | **`8e-4` (1×)** | `20` | **`2.989155`** | **`19.869`** | **`-0.018984`** | **`-0.005536`** | **`3.169105`** | `-0.17995` | `44.04%` | `c223849c0d18...` |
| `horizon_lr_x4` | `2.4e-3` (4×) | `3.2e-3` (4×) | `1` | `2.994691` | `19.979` | `-0.013448` | `0.000000` | `3.241292` | `-0.24660` | `44.85%` | `5e2323910cbc...` |
| `horizon_lr_control` *(matched ctrl)* | `6e-4` (1×) | `8e-4` (1×) | `1` | `3.008139` | `20.250` | `0.000000` | `+0.013448` | `3.188721` | `-0.18058` | `44.49%` | `743bb1e8f373...` |
| `horizon_lr_muon_x4`† *(falsified)* | `6e-4` (1×) | `3.2e-3` (4×) | `1` | `3.019188` | `20.475` | `+0.011049` | `+0.024497` | `3.269167` | `-0.24998` | `44.24%` | `466a99af7024...` |
| *Historical `baselines/3b` (3090 ref)* | `6e-4` (1×) | `8e-4` (1×) | `20` | *`3.008161`* | *`20.250`* | *`+0.000022`* | *`+0.013470`* | *`3.18661`* | *`-0.17845`* | *`44.64%`* | *(external ref)* |

- *\*Avg4 = unweighted mean of the 4 protocol primary zero-shot metrics (`HellaSwag acc_norm`, `PIQA acc`, `ARC-Easy acc`, `ARC-Challenge acc_norm`, full datasets, `limit=null`, `truncated_requests=0`). For `horizon_lr_adamw_x4`: HS `acc_norm = 33.38% ± 0.47%` (`acc = 30.10%`), PIQA `acc = 64.04% ± 1.12%` (`acc_norm = 62.79%`), AE `acc = 52.99% ± 1.02%` (`acc_norm = 46.46%`), AC `acc_norm = 25.77% ± 1.28%` (`acc = 22.35%`) → `Avg4 = 44.04%` (all 3B runs lie within 1–2 stderr sampling noise).*
- *†`horizon_lr_muon_x4` resumed from `latest.pt` at step `12,000` and consumed `≥ 3,119,513,600` actual token exposures (`≥ 119,603,200` replayed tokens); retain this caveat in all reports.*
- *Evaluator batch-size note: `horizon_lr_adamw_x4_validation.json` used `--batch-size 20` (the `modal_run.py:559` default), whereas the three earlier `horizon_lr_*` JSONs used `--batch-size 1`. On `horizon_lr_control`, `bs=1` eval (`3.008139048`) agrees with the trainer's `bs=20` log (`3.008138970`) to `< 1e-7` nats. Keep `--batch-size 20` on all new runs (`modal_run.py --action eval`).*

### 1.2 Exact Trajectory & Position-Bucket Evidence for `horizon_lr_adamw_x4`

- **Monotonic lead across all 74 scheduled validations (`evaluate/output/comparison.csv`)**: Unlike `horizon_lr_x4` (which lagged control by `+0.05257` at step `12,750` and only crossed between steps `17,250` and `17,500`), `horizon_lr_adamw_x4` beats `horizon_lr_control` at **every single evaluation**:
  - `step 250`: `5.060133` (`-0.376755`) · `step 1000`: `3.804426` (`-0.068016`) · `step 10000`: `3.232601` (`-0.021250`) · `step 12750`: `3.169105` (`-0.019615`) · `step 13000`: `3.137253` (`-0.021230`) · `step 18310`: **`2.989155`** (**`-0.018984`**).
- **Position-bucket CE profile (`evaluate/output/horizon_lr_adamw_x4_position.json`, `bs=20`)**:

| Bucket | `horizon_lr_adamw_x4` | Δ vs `horizon_lr_control` | Δ vs `horizon_lr_x4` | Δ vs `horizon_lr_muon_x4` |
|---|---:|---:|---:|---:|
| `0–255` (local window) | `3.198796` | `-0.020664` | `+0.001311` | `-0.037875` |
| `256–511` | `2.988334` | **`-0.028186`** | **`-0.009470`** | `-0.035480` |
| `512–1023` | `2.961018` | `-0.018311` | `-0.002309` | `-0.025087` |
| `1024–2047` | `2.951019` | `-0.016600` | `-0.007877` | `-0.029183` |
| `256–2047_agg` | `2.959206` | `-0.018744` | `-0.006514` | `-0.028912` |

### 1.3 What `horizon_lr_adamw_x4` Resolves for the Optimizer Base

1. **100%+ of `horizon_lr_x4`'s gain came from `4×` AdamW (`--lr 2.4e-3`, `wd=0.0`)**: `horizon_lr_adamw_x4` (`2.989155`, `-0.018984` vs control, `-0.019006` vs historical 3B) is now the **#1 verified 3B run**, beating both `horizon_lr_x4` (`2.994691`) and `track_a_ple_scale_d_model` (`2.995970`, which also carried `≥ 3,268,608,000` actual token exposures across resumed attempts, `≥ 268.7M` replayed per `proposals/PROPOSAL.md`).
2. **`4×` Muon (`--muon-lr 3.2e-3`) was net harmful at BOTH AdamW levels**: It hurt by `+0.011049` at `1×` AdamW and by `+0.005536` at `4×` AdamW (especially in mid/long context `256–2047_agg`: `-0.006514` gained simply by lowering Muon back from `3.2e-3` to `8e-4`).
3. **Resolved Optimizer Base**: **`--lr 2.4e-3 --muon-lr 8e-4`** (`2.989155`) is the proven optimizer base. The only remaining Muon LR hypothesis worth testing is the skipped intermediate sweet spot **`2.0×` (`--muon-lr 1.6e-3`)**, where cumulative Muon weight decay is $\sum \eta_t \lambda = 2.4853$ ($\tau = 6,250 < 12,817$ Stage-1 steps) instead of `1×`'s under-stepped `1.2426` or `4×`'s overshot `4.9706`.

### 1.4 Control Lineage Discipline (Mandatory for All Comparisons)

Identical default `relu2` scratch controls (`seed=1337`) span `0.00176` nats across hardware/corpus lineages (`track_a_control = 3.009895` with `--grad-checkpointing`, `4.49 GiB` peak, `11.80h`, GPU model missing locally; `track_a_ple_scale_none = 3.009510` on H100; `pilot_5070ti = 3.008885` on local 5070 Ti `fp=4fe74466`; `horizon_lr_control = 3.008139` on H100).
- **All new runs in this guide** run on Modal H100 against the shared prepared corpus `/vol/data/ultrafineweb_3b` (`fp=2d5d8bebb022...`) and are compared against **`horizon_lr_control` (`3.008139`)** for Phase A single-factor ablations.

---

## 2. Complete Experiment Roster

### 2.1 Active Run Queue (Phase A Single-Factor Ablations)

All runs use scratch random init, `seed=1337`, exact `2,999,910,400` targets (`18,310` updates × `163,840` tokens/update), Modal H100 (`~$7.85 / 1.9h` full 3B + eval), and frozen `128×2048` evaluation (`--batch-size 20`).

| ID | Run Name | Factor / Change | Impl. Status | Total Params (Δ vs `146.5M`) | Pilot Policy | Matched Comparator | Expected CE / ΔCE |
|---|---|---|---|---:|---|---|---|
| **A1** | `ablation_a1_muon_2x` | Intermediate Muon LR: `--lr 6e-4 --muon-lr 1.6e-3` | **ALREADY IMPLEMENTED** | `146,496,016` (`0`) | **SKIP PILOT** | `horizon_lr_control` (`3.008139`) | `2.996–3.001` (`-0.007` to `-0.012`) |
| **A2** *(opt.)* | `ablation_a2_ple_scale_ple_dim` | Intermediate PLE static scale (`α=8.0`): `--ple-static-scale ple_dim` | **ALREADY IMPLEMENTED** | `146,496,016` (`0`) | **SKIP PILOT** | `horizon_lr_control` (`3.008139`) | `2.996–3.000` (`-0.008` to `-0.012`) |
| **A3** | `ablation_a3_mha_kv8` | Full MHA (remove 4:1 GQA bottleneck): `--n-kv-heads 8` | **NEEDS IMPLEMENTATION** (~25 LoC plumbing) | **`155,343,376`** (`+8,847,360`, `+6.04%`) | **200-STEP `--pilot` ONLY** (VRAM/compile/NaN) | `horizon_lr_control` (`3.008139`) | `2.986–2.996` (`-0.012` to `-0.022`) |
| **A4** | `ablation_a4_ple_pre_norm` | `PLEInjection` Pre-Norm (`x_norm` replaces `out_norm`, keep `std=0.02`): `--ple-pre-norm` | **NEEDS IMPLEMENTATION** (~35 LoC) | `146,496,016` (`0`) | **200-STEP `--pilot` ONLY** (step-0 CE/gate RMS) | `horizon_lr_control` (`3.008139`) | `2.993–3.001` (`-0.007` to `-0.015`) |

> **Estimated H100 Budget**: `A1` + `A3` (incl. 200-step pilot) + `A4` (incl. 200-step pilot) = **`~$25.18`** (`3` full runs + `2` 200-step pilots). Adding optional standalone `A2` brings the total to **`~$33.03`**.

### 2.2 Excluded / Already Settled Experiments (DO NOT Queue)

| Experiment / Idea | Status | Measured Result / Mathematical Reason for Exclusion |
|---|---|---|
| `track_a_swiglu_d2048` (`--ffn-type swiglu --d-ff 2048`) | Executed (3B) | Regressed: `3.013540` (`+0.00365` vs `track_a_control`), worst `Avg4` (`43.54%`), ~6% slower on L4. Cutting FFN width `3072 → 2048` loses `ReLU²` sparsity capacity. |
| `--ffn-type reglu2 --d-ff 2048` | Coded, skipped | Shares SwiGLU's `-33%` FFN width penalty (`2048` vs `3072`) for the same parameter count. |
| `track_a_full_softmax` (`--sampled-softmax off`) | Executed (3B) | Regressed: `3.012207` eval / `3.012179` log (`+0.00225 / +0.00228` vs `track_a_control`). Its `-0.05036` lead at step `10,250` was a logit-calibration artifact erased by PR360 unbiasing at steps `10,437` and `12,817`. |
| `--no-full-softmax-at-decay` (`NEW_EXPERIMENTS_2` R5) | Unrun, dropped | Hardcoded ON in `scripts/train.sh:203` & `modal_run.py:371`. Theoretical ceiling capped at `≤ 0.01126` nats (`0.01354 - 0.00228`); cuts full-vocab calibration budget `18.4×` (`149.2` vs `2,746` peak-LR-equiv steps, or `77.8` under `sqrt`). |
| `horizon_lr_muon_x4` (`--lr 6e-4 --muon-lr 3.2e-3`) | Executed (3B) | Falsified: `3.019188` (`+0.011049` vs `horizon_lr_control`); and `4×` Muon also degraded `horizon_lr_x4` by `+0.005536` relative to `horizon_lr_adamw_x4`. Cumulative WD $\sum \eta\lambda = 4.97$ overshoots. |
| `cooldown_cosine` (`--decay-shape cosine`) | Executed (CD) | Regressed: `3.013065` eval / `3.013132` log (`+0.00418 / +0.00424` vs `pilot_5070ti`). LR flatlines to `4.9e-9` near step `18,300`, stalling final 560 steps. |
| Naive `adamw_x4` + `ple_static_scale="d_model"` | Forbidden | Multiplies static PLE function-space step to `25.3 × 2.4e-3 = 0.0607` (`101.2×` baseline) with `wd=0.0`, drowning `ple_context_proj` inside `ple_norm((s+c)/√2)`. Use `ple_dim` (`Δs=0.0192`) instead. |
| `--local-window 512` (coded in `29504a1`) | Coded, dropped | Doubles local attention FLOPs (~3–5% slower) to target `256–511`, which `--global-rope-fraction 0.5` already improves (`-0.01182` in `256–511`) at `0` FLOP cost. |
| Untied `lm_head` | Illegal | Adds `+20,971,520` params → `167,467,536` (`+14.32%` > `161,145,617` cap) and breaks `scripts/evaluate.py:92` + `evaluate/position_bucket_ce.py:82` (hardcoded `token_embedding.weight`). |
| Separate `ple_embedding` AdamW LR (`NEW_EXPERIMENTS_2` downgraded) | Unimplemented | Redundant standalone; subsumed by `ple_static_scale="ple_dim"` (`0` code edits) when stacking with `adamw_x4`. |
| Value Residuals (`NEW_EXPERIMENTS_2` downgraded) | Unimplemented | Lower ROI than directly restoring full MHA (`--n-kv-heads 8`). |
| Muon spectral `sqrt(r/c)` (`NEW_EXPERIMENTS_2` downgraded) | Unimplemented | Penalizes zero-init `mlp.fc2` by `4.8×` relative to Moonlight `0.2*sqrt(max(r, c))` (`muon.py:40`). |
| Cautious WD (`NEW_EXPERIMENTS_2` downgraded) | Unimplemented | Unnecessary once `--muon-lr` is kept in `8e-4–1.6e-3` instead of overshot `3.2e-3`. |
| Z-Loss (`NEW_EXPERIMENTS_2` downgraded) | Unimplemented | Logits are stable (`lse mean = 22.14, max = 37.15`, `0/1,830` grad clips in `pilot_5070ti`). |
| Intra-doc `<\|bos\|>` masking (`NEW_EXPERIMENTS_2` downgraded) | Unimplemented | Varlen sink kernel complexity + `torch.compile` graph-break risk. |
| Per-head QK-Norm `[n_heads, head_dim]` (`+9,216`/`+16,128` params) | Deferred backlog | `adamw_x4` (`2.4e-3`) already relieved QK-Norm temperature starvation. **Warning if ever revisited**: `muon.py:58-75` only excludes `nn.Embedding`, `nn.RMSNorm`, and `p.ndim < 2`; a custom 2D `[H, D]` gain would be silently routed into Muon unless explicitly excluded! |

---

## 3. Strict Pilot Policy & Common Preflight / Execution Rules

### 3.1 Pilot Policy (STRICT — Do NOT Waste GPU Budget on Misleading 1,500-Step Pilots)

1. **NEVER run `--horizon-lr-pilot` (1,500 steps) to screen optimizer LRs or high-LR combinations.** Empirical proof from `evaluate/output/comparison.csv`: at step `1,500`, falsified `horizon_lr_muon_x4` beat `horizon_lr_control` by `-0.0149` (`3.6748` vs `3.6897`), yet ended `+0.01105` WORSE at step `18,310`!
2. **SKIP ALL PILOTS** for every **ALREADY IMPLEMENTED** experiment (`A1`, `A2`).
3. **RUN A 200-STEP `--pilot` ONLY** for newly implemented architectural/shape changes (**`A3` `--n-kv-heads 8`** and **`A4` `--ple-pre-norm`**), strictly to verify `torch.compile` graph stability, peak VRAM, non-NaN gradients, and exact checkpoint reload before committing `$7.85` to a full 3B run (`~$0.69` on H100, `~10 min` incl. compile; requires `/vol/data/pilot_32m`, prepared once via CPU-only `modal run modal_run.py --action prepare --pilot`).

### 3.2 Mandatory Preflight Before Any Code Edit or GPU Launch

Run locally on CPU after any code change and before launching Modal jobs:
```bash
git rev-parse HEAD
git status --short
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
```

Verify Modal shared data exists once (CPU-only, skips preparation if `/vol/data/ultrafineweb_3b/metadata.json` is already present, always runs `--validate-data-only`):
```bash
modal run modal_run.py --action prepare
# Only needed once before A3/A4 200-step pilots:
modal run modal_run.py --action prepare --pilot
```

> **CRITICAL `modal_run.py` FOOTGUNS**:
> 1. **ALWAYS pass an explicit `--run-name <unique_name>`** on every `train` and `eval` command. If omitted, `modal_run.py:629-630` silently defaults to `track_a_partial_rope50`!
> 2. **NEVER pass `--adamw-x4` when changing `--muon-lr`**: `modal_run.py:623-624` raises `ValueError` unless `muon_lr == 8e-4`. Pass explicit `--lr 2.4e-3 --muon-lr <rate>` instead.
> 3. **Evaluation batch size & flags**: `modal_run.py --action eval` automatically runs `scripts/evaluate_loss.py --batch-size 20`, `evaluate/position_bucket_ce.py --batch-size 20`, and `scripts/evaluate.py --batch-size 8` (full 4-task suite, no `--limit`). To skip 4-task benchmarks on a 200-step pilot eval, pass `--no-run-benchmarks` with `modal run` (matching `main(run_benchmarks: bool = True)` at `modal_run.py:607`; standalone `python modal_run.py` uses `--no-benchmarks` at `modal_run.py:714`).
> 4. **If `modal_run.py` is edited**, Modal automatically uploads the updated local repo directory via `add_local_dir(".", remote_path=WORKSPACE, ignore=LOCAL_IGNORE)` when using `modal run --detach modal_run.py ...` (no `modal deploy` needed unless using `--spawn`).

---

## 4. Agent-Ready Specifications per Experiment

---

### Experiment A1 — Intermediate Muon Horizon LR (`2.0×`: `--muon-lr 1.6e-3`)

- **Implementation Status**: **`ALREADY IMPLEMENTED`** (`train.py:194-196`, `scripts/train.sh:14-15,34-46,121-131,212`, `modal_run.py:297-298,364-365,610-611,709-710`). Zero code changes required.
- **Hypothesis & Mechanism**: `1×` Muon (`8e-4`, $\sum \eta_t\lambda = 1.2426$, $\tau = 12,500$ steps) is under-stepped for 3B, while `4×` Muon (`3.2e-3`, $\sum \eta_t\lambda = 4.9706$, $\tau = 3,125$) overshot (`+0.01105`). `2.0×` (`1.6e-3`) sits at the horizon-scaling sweet spot: $\sum \eta_t\lambda = 2.4853$ ($e^{-2.485} = 0.083$, 92% init forgetting), equilibrium $\tau = 6,250 < 12,817$ Stage-1 steps, and Stage-1 rotational temperature $\sqrt{\eta\lambda}$ rises only `1.41×` (vs `2.00×` at `4×`).
- **Protocol & Resource Spec**:
  - Total / trainable / deployed params: **`146,496,016`** (`Muon = 87,736,320`, `AdamW = 58,759,696`; `Δ = 0`, inside `131,846,415–161,145,617`).
  - Token budget: `2,999,910,400` (`18,310` steps × `163,840` tok/step), `seed=1337`.
  - Estimated resources: Modal H100 `~19.3 GiB` peak VRAM, `~1.9h` + eval, **`~$7.85`**. Fits 24 GB RTX 3090 without gradient checkpointing (`~11.0h`).
- **Pilot Policy**: **SKIP PILOT** (pure LR run; zero code/VRAM risk; 1,500-step pilots mis-rank high Muon LR).
- **Exact Modal Commands**:
  ```bash
  modal run --detach modal_run.py --action train --gpu H100 \
    --run-name ablation_a1_muon_2x --lr 6e-4 --muon-lr 1.6e-3 --seed 1337
  modal run --detach modal_run.py --action eval --gpu H100 \
    --run-name ablation_a1_muon_2x
  ```
- **Verification & Decision Gate**:
  - Matched comparator: `horizon_lr_control` (`3.008139`).
  - **Support**: Final CE `≤ 2.998139` (`Δ ≤ -0.010`), or directional win `≤ 3.003` (`Δ ≤ -0.005`) with `muon_weight_rms` stabilizing `~0.08–0.09` before step `12,817` and Stage-1 gap at `s12750` `≤ +0.025`.
  - **Falsify**: Final CE `≥ 3.003` (`Δ > -0.005`) or Stage-1 gap `> +0.030` failing to recover in cooldown. If falsified, keep `--muon-lr 8e-4` as the Muon baseline.

---

### Experiment A2 *(Optional Standalone)* — Intermediate PLE Static Scale (`--ple-static-scale ple_dim`, `α = 8.0`)

- **Implementation Status**: **`ALREADY IMPLEMENTED`** (`model.py:50,124-125,421-441`, `train.py:186-191,554-559,621,631`, `scripts/train.sh:21,106-114,165-171,211`, `modal_run.py:292,363,602,639-642,703`; CPU tests in `tests/test_ple_static_scale.py`). Zero code changes required.
- **Hypothesis & Mechanism**: `ple_static_scale="d_model"` ($\alpha = \sqrt{640} \approx 25.30$) gained `-0.01354` vs `ple_scale_none` but eroded 25% of its Stage-1 lead during cooldown (`-0.01811` at `s12750` → `-0.01354` at `s18310`). Testing `ple_dim` ($\alpha = \sqrt{64} = 8.0$) completes the dose-response curve (`1.0` vs `8.0` vs `25.3`) and tests whether `8.0×` eliminates BF16 static truncation with less cooldown overfitting. *(If budget is tight, skip standalone A2.)*
- **Protocol & Resource Spec**:
  - Total params: **`146,496,016`** (`Δ = 0`), `2,999,910,400` tokens, `seed=1337`.
  - Estimated resources: Modal H100 `~19.3 GiB`, `~1.9h` + eval, **`~$7.85`**. Fits 24 GB RTX 3090 natively.
- **Pilot Policy**: **SKIP PILOT** (identical runtime/VRAM to `track_a_ple_scale_d_model`; unit tests already pass).
- **Exact Modal Commands**:
  ```bash
  modal run --detach modal_run.py --action train --gpu H100 \
    --run-name ablation_a2_ple_scale_ple_dim --ple-static-scale ple_dim --seed 1337
  modal run --detach modal_run.py --action eval --gpu H100 \
    --run-name ablation_a2_ple_scale_ple_dim
  ```
- **Verification & Decision Gate**:
  - Matched comparator: `horizon_lr_control` (`3.008139`) and `track_a_ple_scale_d_model` (`2.995970`, Δ `-0.01354` vs `ple_scale_none`).
  - **Support**: Final CE `≤ 2.998139` (`Δ ≤ -0.010`), or smaller cooldown erosion (`s12750 → s18310`) than `d_model`'s `+0.00457` erosion.
  - **Falsify**: Final CE `≥ 3.003` (`Δ > -0.005`).

---

### Experiment A3 — Full Multi-Head Attention (`--n-kv-heads 8`)

- **Implementation Status**: **`NEEDS IMPLEMENTATION`** (plumbing only, ~25 LoC + unit tests).
  - Already supported natively in:
    - `model.py:41,102-103,168,172,174-178,215-220,247-249` (`MiniPLEConfig.n_kv_heads`, `GQAAttention`).
    - `muon.py:77-85` (`qkv_proj.weight` splits into `[512, 512, 512]`, collapsing Q/K/V from 2 buckets into **1 batched `54×[512, 640]` Newton-Schulz bucket** → `7` total Muon buckets vs `8`!).
    - `inference.py:42` (`shape = (batch_size, max_seq_len, n_kv_heads, head_dim)`).
    - `scripts/evaluate_loss.py:58`, `scripts/evaluate.py:39`, `evaluate/position_bucket_ce.py:154` (all load via `MiniPLEConfig.from_checkpoint`).
- **Exact Code Changes Required**:
  1. **`train.py`**:
     - `parse_args()` (after `--local-window`, around line `167`):
       ```python
       p.add_argument(
           "--n-kv-heads",
           type=int,
           default=2,
           help="Number of KV heads for GQA/MHA (default: 2 = 4:1 GQA; 8 = full MHA)",
       )
       ```
     - `validate_resume_model_config()` (`train.py:522-560`): add optional parameter `n_kv_heads: int = 2` (default preserves all existing unit-test call sites!) and guard:
       ```python
       ckpt_n_kv_heads = getattr(cfg, "n_kv_heads", 2)
       if ckpt_n_kv_heads != n_kv_heads:
           raise ValueError(
               f"Resume n_kv_heads mismatch: checkpoint={ckpt_n_kv_heads}, current={n_kv_heads}. "
               "Keep --n-kv-heads unchanged when resuming."
           )
       ```
     - `main()` (`train.py:613-632`): pass `n_kv_heads=args.n_kv_heads` to both `validate_resume_model_config(...)` (line `613`) and `MiniPLEConfig(...)` (line `624`).
     - Startup logging (`train.py:652-655`): print `f"attention heads: n_heads={cfg.n_heads}; n_kv_heads={cfg.n_kv_heads}; head_dim={cfg.head_dim}"`.
  2. **`scripts/train.sh`**:
     - Line `21` (env defaults): add `n_kv_heads="${N_KV_HEADS:-2}"`.
     - Line `31` (`usage`): include `[--n-kv-heads N]`.
     - Lines `70–78` (arg parser): add `--n-kv-heads` and `--n-kv-heads=*` cases.
     - Lines `139–142` (validation): verify `[[ "$n_kv_heads" =~ ^[1-9][0-9]*$ ]]` (else exit 2 with `"Invalid --n-kv-heads value: ..."`).
     - Line `208` (`train.py` call): add `--n-kv-heads "$n_kv_heads"`.
  3. **`modal_run.py`**:
     - `train_on_l4(...)` (`modal_run.py:286-300`): add `n_kv_heads: int = 2`. In `cmd` (`modal_run.py:359`), add `"--n-kv-heads", str(n_kv_heads)`.
     - `main(...)` (`modal_run.py:595-616`): add `n_kv_heads: int = 2`. Validate under `action == "train"` (`modal_run.py:637-642`): `if n_kv_heads <= 0 or 8 % n_kv_heads != 0: raise ValueError(f"Invalid --n-kv-heads value: {n_kv_heads!r} (must divide n_heads=8).")`. Forward `"n_kv_heads": n_kv_heads` in `kwargs` (`modal_run.py:644-658`).
     - `__main__` parser (`modal_run.py:701`): add `parser.add_argument("--n-kv-heads", type=int, default=2)`.
  4. **`muon.py` & `model.py`**: **NO EDITS REQUIRED.**
  5. **Unit Tests — Add `tests/test_n_kv_heads.py`**:
     - `test_config_validation`: `n_kv_heads` in `{1, 2, 4, 8}` pass; `{0, -1, 3, 5, 16}` raise `ValueError`.
     - `test_exact_parameter_count_and_muon_buckets`: `MiniPLE(MiniPLEConfig(n_kv_heads=8, attn_backend="sdpa", loss_backend="chunked"))` has exact `num_parameters() == 155_343_376` (strictly inside `131_846_415..161_145_617`), Muon group = `96_583_680`, AdamW group = `58_759_696`, and `len(opt._buckets) == 7` (vs `8` at `n_kv_heads=2`).
     - `test_causality_and_gradients_mha`: tiny `n_kv_heads=n_heads=4` model preserves causal invariance (`cutoff=12`), produces finite non-zero gradients on `qkv_proj` and `sink_logits`, and passes `from_checkpoint` round-trip.
     - `test_cli_and_resume_guard`: `train.parse_args()` defaults to `n_kv_heads=2`, accepts `--n-kv-heads 8`, `validate_resume_model_config` passes on match and raises `ValueError("n_kv_heads")` on mismatch (`2` vs `8`), and legacy checkpoint dict missing `n_kv_heads` defaults to `2`.
     - `test_modal_run_and_train_sh_wiring`: mock-Modal test (following `tests/test_ple_static_scale.py:302-364`) verifying `--n-kv-heads 8` forwarding and invalid value rejection, plus POSIX `scripts/train.sh` forwarding check.
- **Protocol & Resource Spec**:
  - Total / trainable / deployed / active params: **`155,343,376`** (`+8,847,360` = `+6.04%`, `5,802,241` below the `161,145,617` cap; Muon `96,583,680`, AdamW `58,759,696`).
  - Token budget: `2,999,910,400`, `seed=1337`.
  - Estimated resources: Modal H100 `~21.1–21.4 GiB` peak allocated VRAM (`+1.6–2.1 GiB` over baseline `19.29 GiB`), `~2–4%` throughput overhead (`~1.95h` + eval, **`~$8.10`**). **24 GB RTX 3090 note**: `~21.3 GiB` allocated fits 24 GB 3090; if reserved VRAM triggers OOM on 3090, `--grad-checkpointing` reduces peak to `~5–6 GiB` (disclose if enabled).
- **Pilot Policy**: **RUN 200-STEP `--pilot` FIRST** (`~$0.69` on H100). Verify: (1) `trainable parameters: 155,343,376`, (2) `optimizer muon: 96,583,680`, (3) `torch.compile` succeeds without graph breaks, (4) peak VRAM `≤ 22.5 GiB` (and finite grad norms, 0 NaNs), (5) `evaluate_loss.py` reloads `final_l3_mix.pt`. Do NOT run a 1,500-step pilot.
- **Exact Modal Commands**:
  ```bash
  # 1. Mandatory 200-step compile/VRAM/stability pilot:
  modal run --detach modal_run.py --action train --gpu H100 --pilot \
    --run-name pilot_200_a3_mha_kv8 --n-kv-heads 8 --seed 1337
  modal run --detach modal_run.py --action eval --gpu H100 \
    --run-name pilot_200_a3_mha_kv8 --no-run-benchmarks

  # 2. Full 3B single-factor run (only after 200-step pilot passes):
  modal run --detach modal_run.py --action train --gpu H100 \
    --run-name ablation_a3_mha_kv8 --n-kv-heads 8 --seed 1337
  modal run --detach modal_run.py --action eval --gpu H100 \
    --run-name ablation_a3_mha_kv8
  ```
- **Verification & Decision Gate**:
  - Matched comparator: `horizon_lr_control` (`3.008139`).
  - **Support**: Final CE `≤ 2.998139` (`Δ ≤ -0.010`), AND position-bucket check shows clear improvement in `512–1023` and `1024–2047` (`256–2047_agg` gain `≥ 0.010` nats).
  - **Falsify**: Final CE `> 2.998139` (`Δ > -0.010`) or `512–2047` fails to improve despite `+6.04%` parameter increase. *(If an iso-parameter FFN control is ever needed for the report, `d_ff=3456` with `n_kv_heads=2` has the exact same `155,343,376` scalar count.)*

---

### Experiment A4 — `PLEInjection` Pre-Norm (`--ple-pre-norm`)

- **Implementation Status**: **`NEEDS IMPLEMENTATION`** (~35 LoC across `model.py`, `train.py`, `scripts/train.sh`, `modal_run.py`, plus unit tests).
- **Hypothesis & Mechanism**: Currently (`model.py:298-313`), `PLEInjection` feeds unnormalized `x` (which grows to `RMS 2.45 → 31.40`) into `GELU(self.gate(x))` — saturating `GELU` to `RMS 9.74–54.01` — and then applies post-norm `self.out_norm(update)`. That post-norm (a) injects `18 × 1.0 = 18.0` random PLE variance at step 0 (`98.6%` of initial `RMS(x_18) = 4.27` is noise), (b) divides out `||gate||` so tokens cannot silence PLE, and (c) makes `ple.out_proj` scale-invariant, neutralizing Muon `wd = 0.1`. Replacing `out_norm` with pre-`x_norm` on `x` (while keeping `std=0.02` on `out_proj` for single-factor isolation and non-zero step-0 PLE gradients) cuts step-0 PLE noise variance **`440×`** (`18.0 → 0.041`), keeps `GELU(gate(x_norm(x)))` in `O(1)`, restores gating sparsity, and re-activates Muon `wd=0.1` on `ple.out_proj`.
  - *Step-0 Tied-Embedding Note (verified numerically)*: Because clean residual `RMS(x_18) ≈ 0.543` stays `92.8%` aligned with `x_0 = √640 · E_tok[x_t]`, step-0 self-logit is `+11.91` (`step-0 CE ≈ 12.14` vs baseline `10.52`). This is expected for clean-residual tied LMs and decays within `~10` warmup updates; do NOT treat `step-0 CE ≈ 12.1` as a bug.
- **Exact Code Changes Required**:
  1. **`model.py`**:
     - `MiniPLEConfig` (after `ple_static_scale: str = "none"` at line `50`):
       ```python
       ple_pre_norm: bool = False
       ```
     - `MiniPLEConfig.validate()` (after line `125`):
       ```python
       if not isinstance(self.ple_pre_norm, bool):
           raise ValueError("ple_pre_norm must be a boolean")
       ```
     - `PLEInjection` (`model.py:298-313`):
       ```python
       class PLEInjection(nn.Module):
           """Gemma-4-inspired gated injection of a layer-specific token embedding."""

           def __init__(self, cfg: MiniPLEConfig):
               super().__init__()
               self.pre_norm = cfg.ple_pre_norm
               self.ple_norm = nn.RMSNorm(cfg.ple_dim, eps=cfg.rms_eps)
               self.gate = nn.Linear(cfg.d_model, cfg.ple_dim, bias=False)
               self.out_proj = nn.Linear(cfg.ple_dim, cfg.d_model, bias=False)
               if self.pre_norm:
                   self.x_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
               else:
                   self.out_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)

           def forward(self, x: torch.Tensor, ple: torch.Tensor) -> torch.Tensor:
               ple = self.ple_norm(ple)
               gate_in = self.x_norm(x) if self.pre_norm else x
               gate = F.gelu(self.gate(gate_in), approximate="tanh")
               update = self.out_proj(gate * ple)
               return update if self.pre_norm else self.out_norm(update)
       ```
     - **Backward compatibility guarantee**: When `ple_pre_norm=False` (default and legacy checkpoints missing the key via `from_checkpoint`), `PLEInjection` instantiates `self.out_norm` with identical parameter names and bit-exact math. Do NOT modify `_zero_init_residual_projections` (`model.py:395-404`): `ple.out_proj` keeps `std=0.02`.
  2. **`muon.py`**: **NO EDITS REQUIRED.** `x_norm` is `nn.RMSNorm(640)`, automatically excluded from Muon (`muon.py:58-62`) and placed in AdamW (`wd=0.0`).
  3. **`train.py`**:
     - `parse_args()` (after `--ple-static-scale`, line `191`):
       ```python
       p.add_argument(
           "--ple-pre-norm",
           action=argparse.BooleanOptionalAction,
           default=False,
           help="Normalize x before PLE gate (x_norm) and drop post-out_norm (default: False)",
       )
       ```
     - `validate_resume_model_config()` (`train.py:522-560`): add optional `ple_pre_norm: bool = False` and guard:
       ```python
       ckpt_ple_pre_norm = getattr(cfg, "ple_pre_norm", False)
       if ckpt_ple_pre_norm != ple_pre_norm:
           raise ValueError(
               f"Resume ple_pre_norm mismatch: checkpoint={ckpt_ple_pre_norm}, current={ple_pre_norm}. "
               "Keep --ple-pre-norm unchanged when resuming."
           )
       ```
     - `main()` (`train.py:613-632`): pass `ple_pre_norm=args.ple_pre_norm` to both `validate_resume_model_config(...)` and `MiniPLEConfig(...)`.
     - Startup logging (`train.py:652-655`): print `f"ple config: dim={cfg.ple_dim}; static_scale={cfg.ple_static_scale}; pre_norm={cfg.ple_pre_norm}"`.
  4. **`scripts/train.sh`**:
     - Line `21`: add `ple_pre_norm="${PLE_PRE_NORM:-0}"`.
     - Line `31`: add `[--ple-pre-norm|--no-ple-pre-norm]` to `usage`.
     - Lines `106–115`: add `--ple-pre-norm)` (`ple_pre_norm=1; shift`) and `--no-ple-pre-norm)` (`ple_pre_norm=0; shift`).
     - Lines `165–171`: validate `ple_pre_norm` is `0` or `1`.
     - Line `211`: append `$( (( ple_pre_norm )) && echo --ple-pre-norm || echo --no-ple-pre-norm )` (using an array `ple_pre_norm_args=(--no-ple-pre-norm); (( ple_pre_norm )) && ple_pre_norm_args=(--ple-pre-norm)`).
  5. **`modal_run.py`**:
     - `train_on_l4(...)` (`modal_run.py:292`): add `ple_pre_norm: bool = False`. In `cmd` (`modal_run.py:363`), add `"--ple-pre-norm" if ple_pre_norm else "--no-ple-pre-norm"`.
     - `main(...)` (`modal_run.py:602`): add `ple_pre_norm: bool = False`, forward `"ple_pre_norm": ple_pre_norm` in `kwargs` (`modal_run.py:650`).
     - `__main__` parser (`modal_run.py:703`): add `parser.add_argument("--ple-pre-norm", action="store_true")`.
  6. **Unit Tests — Add `tests/test_ple_pre_norm.py`**:
     - `test_config_and_legacy_checkpoint`: `ple_pre_norm` rejects non-bool (`1`, `"true"`), legacy `model_config` dict missing `ple_pre_norm` restores as `False` and loads baseline `state_dict(strict=True)`.
     - `test_exact_parameter_count_and_optimizer_groups`: `MiniPLE(MiniPLEConfig(ple_pre_norm=True, attn_backend="sdpa", loss_backend="chunked"))` has exact `num_parameters() == 146_496_016`, identical Muon (`87_736_320`) and AdamW (`58_759_696`) totals, and every `*.ple.x_norm.weight` is in `opt.param_groups[1]["param_names"]` (AdamW, `wd=0.0`), NOT Muon!
     - `test_init_residual_noise_and_gate_scale`: verify at init that `ple_pre_norm=True` reduces step-0 `PLEInjection` output variance by `> 100×` vs `ple_pre_norm=False` and keeps `gate` RMS `O(1)` even when `x` is scaled by `20×`!
     - `test_causality_and_nonzero_step0_gradients`: verify causal invariance (`cutoff=12`), finite non-zero step-0 gradients on `ple.x_norm`, `ple.gate`, `ple.out_proj`, `ple_embedding`, and `ple_context_proj`.
     - `test_cli_resume_guard_and_wrappers`: verify `train.py` `--ple-pre-norm` / `--no-ple-pre-norm`, `validate_resume_model_config` mismatch error, `modal_run.py` mock wiring, and POSIX `scripts/train.sh` forwarding.
- **Protocol & Resource Spec**:
  - Total params: **`146,496,016`** (`Δ = 0`: `-11,520` `out_norm` + `+11,520` `x_norm`), `2,999,910,400` tokens, `seed=1337`.
  - Estimated resources: Modal H100 `~19.3 GiB` VRAM, `0%` speed overhead, `~1.9h` + eval, **`~$7.85`**. Fits 24 GB RTX 3090 natively.
- **Pilot Policy**: **RUN 200-STEP `--pilot` FIRST** (`~$0.69` on H100). Verify: (1) step-0 CE `~12.1` drops rapidly in warmup (`< 5.6` by step 200), (2) grad norms stay finite with 0 NaNs / no persistent clipping, (3) `evaluate_loss.py` reloads checkpoint cleanly. Do NOT run a 1,500-step pilot.
- **Exact Modal Commands**:
  ```bash
  # 1. Mandatory 200-step stability/compile pilot:
  modal run --detach modal_run.py --action train --gpu H100 --pilot \
    --run-name pilot_200_a4_ple_pre_norm --ple-pre-norm --seed 1337
  modal run --detach modal_run.py --action eval --gpu H100 \
    --run-name pilot_200_a4_ple_pre_norm --no-run-benchmarks

  # 2. Full 3B single-factor run (only after 200-step pilot passes):
  modal run --detach modal_run.py --action train --gpu H100 \
    --run-name ablation_a4_ple_pre_norm --ple-pre-norm --seed 1337
  modal run --detach modal_run.py --action eval --gpu H100 \
    --run-name ablation_a4_ple_pre_norm
  ```
- **Verification & Decision Gate**:
  - Matched comparator: `horizon_lr_control` (`3.008139`).
  - **Support**: Final CE `≤ 2.998139` (`Δ ≤ -0.010`), or clean directional win `≤ 3.001` (`Δ ≤ -0.007`) with stable `ple.out_proj` norms and `gate` RMS in `O(1)` (`~0.5–2.5`).
  - **Falsify**: Final CE `> 3.001` (`Δ > -0.007`) or `ple.out_proj` norm divergence/instability.

---

## 5. Post-Run Artifact Retrieval, Verification & Ledger Protocol

After **every** completed Modal run (`train` + `eval`), execute this exact checklist per [`docs/PROTOCOL.md`](docs/PROTOCOL.md) and [`AGENTS.md`](AGENTS.md):

1. **Pull artifacts from Modal Volume**:
   ```bash
   modal volume get miniple-storage runs/<RUN_NAME>/metrics.jsonl ./runs/<RUN_NAME>/
   modal volume get miniple-storage runs/<RUN_NAME>/env.txt ./runs/<RUN_NAME>/
   modal volume get miniple-storage runs/<RUN_NAME>/validation_check.json ./evaluate/output/<RUN_NAME>_validation.json
   modal volume get miniple-storage runs/<RUN_NAME>/position_bucket_ce.json ./evaluate/output/<RUN_NAME>_position.json
   modal volume get miniple-storage runs/<RUN_NAME>/evaluation.json ./evaluate/output/<RUN_NAME>_benchmarks.json
   ```
2. **Verify protocol integrity on every retrieved JSON**:
   - `step == 18310` and `training_tokens == 2999910400` (and confirm `0` duplicate/replayed steps in `metrics.jsonl`; if any interruption/resume occurred, compute exact actual exposures and disclose separately).
   - `full_vocabulary == true`, `sequences == 128`, `sequence_length == 2048`, `validation_tokens == 262144`, `batch_size == 20`.
   - `validation_sha256 == "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8"` and `tokenizer_sha256 == "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"`.
   - `benchmarks.json`: `zero_shot == true`, `limit == null`, `truncated_requests == 0`, exact dataset revisions preserved.
   - Record both raw (`acc`) and normalized (`acc_norm`) benchmark metrics under their true names; never swap them.
3. **Update experiment ledger & provenance (`templates/PROPOSAL.md`, `templates/REPORT.md`, `templates/result.json`)**:
   - Log: exact outer CLI command, `git rev-parse HEAD` + `git diff` hash, `seed`, `data_fingerprint` (`2d5d8beb...`), total/trainable/deployed/active parameter counts, Muon/AdamW group counts, `checkpoint_sha256`, GPU model/UUID/driver (`env.txt`), peak allocated VRAM, steady-state throughput, billed/logged GPU-hours (including pilots, retries, and eval), frozen CE, ΔCE vs matched comparator, position-bucket deltas, 4-task benchmark scores, and explicit promote/falsify decision.
   - Preserve ALL negative results, failed pilots, and interrupted segments without editing or deleting logs.
4. **Final submission note**: Public `val_l2.bin` (`128×2048`) is a development set used for screening; label all claims as single-seed public-development results unless multi-seed replications (`1338`, `1339`) and an instructor-held-out test evaluation are run within authorized compute allocation.
