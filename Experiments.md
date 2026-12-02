# MiniPLE Track A — Technical Guide to Planned Experiments

> **Repository baseline**: Commit `9b85a28` (`adam results`, 2026-12-02) · Track A (scratch pretraining from random weights, `seed=1337`, exact token budget `2,999,910,400`, legal comparable parameter band `131,846,415–161,145,617`).
>
> **Companion engineering spec**: [`EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md`](EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md) (exact code diffs, unit tests, and Modal commands). This guide explains **what** the baseline code does, **why** each planned single-factor ablation (`A1`–`A4`) should improve validation cross-entropy (CE), and **why** rejected ideas are excluded.

---

## 1. Technical Primer: The 146.5M MiniPLE Baseline & What Completed 3B Runs Proved

### 1.1 Baseline Architecture and Exact Parameter Split (`146,496,016` Parameters)

MiniPLE ([`model.py`](model.py)) is an 18-layer causal decoder-only Transformer with tied input/output token embeddings (`vocab_size = 32,768`, `max_seq_len = 2,048`, `d_model = 640`, `d_ff = 3,072`, `n_heads = 8`, `n_kv_heads = 2`, `head_dim = 64`, `ple_dim = 64`). Every residual block executes three additive sublayers in order ([`model.py:335-338`](model.py)):

$$x \leftarrow x + \text{Attn}(x), \qquad x \leftarrow x + \text{MLP}(x), \qquad x \leftarrow x + \text{PLEInjection}(x, \text{ple}_\ell)$$

- **FFN (`ReLU2MLP`, [`model.py:263-273`](model.py))**: Pre-RMSNorm (`640`), up-projection `fc1: [640 -> 3072]`, squared ReLU activation $\max(0, h)^2$, and zero-initialized down-projection `fc2: [3072 -> 640]`.
- **Hybrid Local/Global Attention (`GQAAttention`, [`model.py:163-260`](model.py))**:
  - **Layer pattern**: `GGLLLGLLLGLLLGLLLG` — 6 **global** layers (1-indexed layers `1, 2, 6, 10, 14, 18`) attending over the full `2,048`-token causal context with **NoPE** (0 rotated dimensions), and 12 **local** layers restricted to a `256`-token causal sliding window with full 64-dim **RoPE** (`rope_base = 10,000`).
  - **4:1 Grouped-Query Attention (GQA)**: 8 query heads (`q_width = 8 × 64 = 512`) share 2 key/value heads (`kv_width = 2 × 64 = 128`, repeat factor `4`). `qkv_proj` has shape `[768, 640]` (`512 + 128 + 128`), and `out_proj` has shape `[640, 512]` (zero-initialized).
  - **QK-Norm and Attention Sinks**: `q_norm` and `k_norm` are `nn.RMSNorm(64)` applied per head (sharing one `[64]` gain vector across all heads in a layer). Every query head also has one learned scalar `sink_logits` (`18 × 8 = 144` total) appended to the attention softmax denominator with a zero value vector, allowing a head to assign probability mass to a null output.
- **Per-Layer Embeddings (PLE, [`model.py:298-313, 421-453`](model.py))**:
  - Before block 0, the model computes `token_emb = token_embedding(input_ids)` (`[B, T, 640]`) and initializes the residual stream as $x_0 = \sqrt{640} \cdot \text{token\_emb}$.
  - `_build_ple` creates a `[B, T, 18, 64]` tensor by combining two token-level projections:
    1. **Static table**: `static = alpha * ple_embedding(input_ids)` (`32,768 × 1,152 = 37,748,736` parameters; baseline `alpha = 1.0`).
    2. **Shared projection (`contextual`)**: `ple_context_proj(ple_context_norm(token_emb))` (`640 × 1,152 = 737,280` parameters). Note that despite its variable name, `contextual` is computed from the uncontextualized `token_emb` before block 0; it is a rank-640 shared linear projection across all vocabulary rows, not a function of earlier positions $x_{<t}$.
    3. **Combination**: $\text{ple} = (\text{static} + \text{contextual}) / \sqrt{2}$, then split across the 18 layers.
  - Inside each block, `PLEInjection(x, ple)` normalizes `ple` with `ple_norm = nn.RMSNorm(64)`, computes `gate = GELU_tanh(gate(x))` (`gate: [640 -> 64]`), multiplies `gate * ple`, projects with `out_proj: [64 -> 640]` (normal init `std = 0.02`), and applies post-norm `out_norm = nn.RMSNorm(640)` before adding to `x`.

- **Optimizer Split (`MuonAdamW`, [`muon.py:58-118`](muon.py))**:
  Every parameter is assigned to exactly one of two groups:

| Optimizer Group | Exact Parameters | Share | Modules Included | Peak LR | Weight Decay | Update Mechanics |
|---|---:|---:|---|---:|---:|---|
| **Muon** | `87,736,320` | `59.89%` | All 2D `nn.Linear` hidden matrices (`qkv_proj`, `out_proj`, `fc1`, `fc2`, `ple_context_proj`, `ple.gate`, `ple.out_proj`) | `8e-4` | `0.1` | Nesterov momentum (`β=0.95`), 5-step quintic Newton-Schulz orthogonalization (`U_t`), Moonlight scale `s = 0.2 * sqrt(max(m, n))` |
| **Auxiliary AdamW** | `58,759,696` | `40.11%` | `token_embedding` (`20,971,520`), `ple_embedding` (`37,748,736`), all `nn.RMSNorm` gains (`39,296`), `sink_logits` (`144`) | `6e-4` | `0.0` | Standard fused AdamW (`β1=0.9, β2=0.95, ε=1e-8`) |

For every Muon matrix $W \in \mathbb{R}^{m \times n}$, the step is ([`muon.py:37-43`](muon.py)):

$$W_{t+1} = (1 - \eta_t \lambda)\,W_t - \eta_t s\,U_t, \qquad s = 0.2\sqrt{\max(m, n)}, \qquad \text{RMS}(s U_t) \approx 0.1786$$

Because `qkv_proj.weight` (`[768, 640]`) is split along rows into `[512, 128, 128]` before orthogonalization, Muon batches all hidden matrices by shape into **8 buckets**: `18×[512,640]`, `36×[128,640]`, `18×[640,512]`, `18×[3072,640]`, `18×[640,3072]`, `1×[1152,640]`, `18×[64,640]`, and `18×[640,64]`.

### 1.2 Training Schedule, PR360 Sampled Softmax, and Frozen Evaluation Protocol

- **Batch and token budget**: `micro_batch = 20`, `grad_accum = 4`, `seq_len = 2,048` → `163,840` predicted tokens per optimizer step. Total budget is exactly `18,310` updates = `2,999,910,400` tokens.
- **WSD (Warmup–Stable–Decay) schedule ([`train.py:307-336`](train.py))**:
  - **Warmup**: `62` updates (`0–61`, `10,158,080` tokens), linear increase `0 → peak_lr`.
  - **Stable Stage 1**: `12,755` updates (`62–12,816`, ending at `2,099,937,280` tokens; data switches from pure L2 to 75/12.5/12.5 L2/QA/style at step `9,155`), constant `peak_lr`.
  - **Linear Cooldown Stage 2**: `5,493` updates (`12,817–18,309`, `899,973,120` tokens, 50/25/25 mixture), decaying linearly from `peak_lr` to `0.0`.
  - Total peak-LR-equivalent step integral: $31.5 + 12{,}755 + 0.5 \times 5{,}493 = 15{,}533.0$ steps.
- **PR360 Sampled Softmax ([`sampled_softmax.py`](sampled_softmax.py))**: During Stage 1 only, the training cross-entropy normalizer sums over a shared microbatch candidate subset of size $P$ (all targets in the microbatch plus deterministic stride-`20,011` negatives) instead of all `32,768` tokens: `P = 10,240` for updates `1–10,437`, `P = 14,336` for updates `10,438–12,817`, and exact full-vocabulary `32,768` softmax during cooldown (`12,818–18,310`).
- **Frozen validation protocol**: Every validation checkpoint evaluates exact full-vocabulary next-token CE on the immutable `128 × 2,048 = 262,144` targets in `baselines/validation/val_l2.bin`. The historical RTX 3090 reference score is **`3.008161`** (`PPL = 20.250`). Zero-shot benchmarks evaluate all `15,428` examples across HellaSwag (`acc_norm`), PIQA (`acc`), ARC-Easy (`acc`), and ARC-Challenge (`acc_norm`) with no truncation.

### 1.3 What the Completed 3B Runs Proved (Including `horizon_lr_adamw_x4`)

Across completed runs, identical default `relu2` scratch controls (`seed=1337`) span **`0.00176` nats** across hardware and prepared-corpus lineages (`horizon_lr_control = 3.008139` on Modal H100, `pilot_5070ti = 3.008891` log / `3.008885` eval on local 5070 Ti, `track_a_ple_scale_none = 3.009510` on Modal H100 `/vol/runs/`, `track_a_control = 3.009895` log / `3.009955` eval with `--grad-checkpointing`, `4.49 GiB` peak, `67.4k tok/s`, `11.80h`, GPU model unrecorded locally). Every ΔCE below is measured strictly against its **matched control**.

#### Complete 2×2 AdamW × Muon Factorial (Modal H100, `/vol/data/ultrafineweb_3b`)

| Run | AdamW `--lr` | Muon `--muon-lr` | Final Frozen CE | PPL | ΔCE vs `horizon_lr_control` | `s12750` (Stage-1 End) | Cooldown Drop (`12750→18310`) | Avg4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`horizon_lr_adamw_x4`** *(NEW #1)* | **`2.4e-3` (4×)** | **`8e-4` (1×)** | **`2.989155`** | **`19.869`** | **`-0.018984`** | **`3.169105`** | `-0.17995` | `44.04%` |
| `horizon_lr_x4` | `2.4e-3` (4×) | `3.2e-3` (4×) | `2.994691` | `19.979` | `-0.013448` | `3.241292` | `-0.24660` | `44.85%` |
| `horizon_lr_control` *(matched ctrl)* | `6e-4` (1×) | `8e-4` (1×) | `3.008139` | `20.250` | `0.000000` | `3.188721` | `-0.18058` | `44.49%` |
| `horizon_lr_muon_x4`† *(falsified)* | `6e-4` (1×) | `3.2e-3` (4×) | `3.019188` | `20.475` | `+0.011049` | `3.269167` | `-0.24998` | `44.24%` |

*†`horizon_lr_muon_x4` resumed from `latest.pt` at step `12,000` (`≥ 119.6M` replayed token exposures). All four 3B Avg4 scores (`44.04%–44.85%`) lie within 1–2 standard errors of each other (`horizon_lr_adamw_x4`: HS `acc_norm 33.38%`, PIQA `acc 64.04%`, AE `acc 52.99%`, AC `acc_norm 25.77%`).*

**What the 2×2 factorial proved**:
1. **More than 100% of `horizon_lr_x4`'s gain came from 4× AdamW (`2.4e-3`, `wd=0.0`)**: `horizon_lr_adamw_x4` reached **`2.989155`** (`-0.018984` vs `horizon_lr_control`, `-0.019006` vs historical `baselines/3b`, `-0.030032` vs `horizon_lr_muon_x4`), beating `horizon_lr_x4` by **`-0.005536` nats** and beating `horizon_lr_control` at **every single one of the 74 validation steps (`250..18,310`)**: `5.0601` (`-0.3768`) at step 250, `3.8044` (`-0.0680`) at step 1,000, `3.2326` (`-0.0213`) at step 10,000, `3.1691` (`-0.0196`) at step 12,750, and `2.9892` (`-0.0190`) at step 18,310. Its position-bucket gains vs `horizon_lr_control` are `-0.02066` (`0–255`), **`-0.02819`** (`256–511`), `-0.01831` (`512–1023`), and `-0.01660` (`1024–2047`; `-0.01874` across `256–2047_agg`).
2. **4× Muon (`3.2e-3`, `wd=0.1`) was net harmful at both AdamW levels**: Raising Muon LR from `8e-4` to `3.2e-3` degraded final CE by **`+0.011049`** at 1× AdamW and by **`+0.005536`** at 4× AdamW (specifically hurting `256–2047` aggregate CE by `+0.006514` and `256–511` by `+0.009470`).
3. **Proven AdamW baseline**: `--lr 2.4e-3 --muon-lr 8e-4` (`2.989155`) is the strongest single-factor optimizer result so far.

#### Summary of All Other Completed 3B Runs

| Run | Factor Tested | Matched Control | Final Frozen CE | ΔCE vs Matched Control | Empirical Takeaway |
|---|---|---|---:|---:|---|
| `track_a_ple_scale_d_model`‡ | `--ple-static-scale d_model` (`α=√640≈25.30`) | `track_a_ple_scale_none` (`3.009510`) | `2.995970` | **`-0.013540`** | Eliminated BF16 static-PLE truncation; peaked at `256–511` (`-0.02091`), but lost `25%` of its Stage-1 lead (`-0.01811 → -0.01354`) in cooldown. |
| `track_a_partial_rope50` | `--global-rope-fraction 0.5` (`32/64` rotary dims on global layers) | `track_a_control` (`3.009895`) / `ple_scale_none` (`3.009510`) | `3.002614` | **`-0.007281`** / `-0.006897` | Zero extra params/FLOPs; largest gain at `256–511` (`-0.01182`) right past the 256-token local window. |
| `cooldown_sqrt` *(CD-only)* | `--decay-shape sqrt` on `5,493` cooldown steps | `pilot_5070ti` (`3.008885` eval / `3.008891` log) | `3.007676` eval / `3.007701` log | **`-0.001209`** / `-0.001190` | Small positive refinement at 30% of full-run cost (`~$2.65` on H100). |
| `track_a_full_softmax` | `--sampled-softmax off` | `track_a_control` (`3.009955` eval / `3.009895` log) | `3.012207` eval / `3.012179` log | `+0.002252` / `+0.002284` | Falsified: its `-0.05036` Stage-1 lead at step `10,250` was a logit-calibration bias eliminated when control switched to `P=14,336` (step `10,437`) and full softmax (step `12,817`). |
| `track_a_swiglu_d2048` | `--ffn-type swiglu --d-ff 2048` | `track_a_control` (`3.009955` eval / `3.009895` log) | `3.013540` | `+0.003586` / `+0.003646` | Falsified: cutting `d_ff` from `3072` to `2048` (`-33%`) lost `ReLU²` capacity and ran ~6% slower. |
| `cooldown_cosine` *(CD-only)* | `--decay-shape cosine` on `5,493` cooldown steps | `pilot_5070ti` (`3.008885` eval / `3.008891` log) | `3.013065` eval / `3.013132` log | `+0.004181` / `+0.004240` | Falsified: LR decayed to `4.9e-9` by step `18,300`, stalling the final `560` updates. |

*‡`track_a_ple_scale_d_model` had logged replayed tokens (`≥ 3,268,608,000` actual token exposures; `≥ 268.7M` replayed tokens per `proposals/PROPOSAL.md:105`); retain this caveat whenever citing its `2.995970` score.*

---

## 2. Planned Experiments: Complete 1-for-1 Technical Breakdown

### 2.1 Master Roster & Strict Pilot Policy

All planned runs use scratch random weights, `seed=1337`, exact `2,999,910,400` tokens on Modal H100 (`/vol/data/ultrafineweb_3b`, `~$7.85 / 1.9h` per full 3B run + eval), and frozen `128×2048` evaluation (`--batch-size 20`).

| ID | Run Name | Factor / Change | Impl. Status | Total Params (Δ vs `146.5M`) | Pilot Policy | Matched Comparator | Expected CE / ΔCE |
|---|---|---|---|---:|---|---|---|
| **A1** | `ablation_a1_muon_2x` | `--lr 6e-4 --muon-lr 1.6e-3` | **ALREADY IMPLEMENTED** | `146,496,016` (`0`) | **SKIP PILOT** | `horizon_lr_control` (`3.008139`) | `2.996–3.001` (`-0.007` to `-0.012`) |
| **A2** *(opt.)* | `ablation_a2_ple_scale_ple_dim` | `--ple-static-scale ple_dim` (`α=8.0`) | **ALREADY IMPLEMENTED** | `146,496,016` (`0`) | **SKIP PILOT** | `horizon_lr_control` (`3.008139`) | `2.996–3.000` (`-0.008` to `-0.012`) |
| **A3** | `ablation_a3_mha_kv8` | `--n-kv-heads 8` (full MHA) | **NEEDS IMPLEMENTATION** (~25 LoC) | **`155,343,376`** (`+6.04%`) | **200-STEP `--pilot` ONLY** | `horizon_lr_control` (`3.008139`) | `2.986–2.996` (`-0.012` to `-0.022`) |
| **A4** | `ablation_a4_ple_pre_norm` | `--ple-pre-norm` (`x_norm`, no `out_norm`) | **NEEDS IMPLEMENTATION** (~35 LoC) | `146,496,016` (`0`) | **200-STEP `--pilot` ONLY** | `horizon_lr_control` (`3.008139`) | `2.993–3.001` (`-0.007` to `-0.015`) |

**Why 1,500-step LR pilots are forbidden and only 200-step engineering pilots are allowed**:
In [`evaluate/output/comparison.csv`](evaluate/output/comparison.csv), at step `1,500`, the falsified run `horizon_lr_muon_x4` beat `horizon_lr_control` by **`-0.0149` nats** (`3.6748` vs `3.6897`), yet finished **`+0.01105` nats worse** at step `18,310` (`3.0192` vs `3.0081`). Short pilots therefore cannot rank learning rates or schedule changes. We **skip pilots** for already-implemented flags (`A1`, `A2`) and run a **200-step `--pilot` (`~$0.69`, `~10 min` including compile) ONLY for newly implemented structural changes (`A3`, `A4`)** to verify parameter counts, `torch.compile` graph stability, peak VRAM, finite gradients, and checkpoint reload before committing `$7.85–$8.10`.

---

### Phase A — Single-Factor Ablations (Comparator: `horizon_lr_control = 3.008139`)

#### Experiment A1 — Intermediate Muon Horizon LR (`2.0×`: `--lr 6e-4 --muon-lr 1.6e-3`)

1. **What the baseline code currently does**:
   In [`muon.py:37-43`](muon.py) and [`train.py:194-196`](train.py), Muon updates all `87,736,320` hidden linear parameters with peak LR $\eta_{\text{muon}} = 8 \times 10^{-4}$ and decoupled weight decay $\lambda = 0.1$:
   $$W_{t+1} = (1 - \eta_t \lambda) W_t - \eta_t s U_t, \qquad \sum_{t=0}^{18309} \eta_t \lambda = 15{,}533 \times 8\text{e-}4 \times 0.1 = 1.2426$$
   The exponential weight-decay timescale during Stage 1 is $\tau = 1 / (\eta_{\text{muon}} \lambda) = 12,500$ steps, and initial weights retain $e^{-1.2426} = 28.9\%$ of their starting magnitude across the entire 3B run.
2. **Why that behavior is suboptimal**:
   Under stationary momentum updates ($\beta = 0.95$), steady-state weight RMS scales as $\|W^*\|_{\text{rms}} \propto \sqrt{\eta_{\text{muon}} / \lambda}\,u$, while the relative per-step update magnitude scales as $\|\Delta W_t\|_F / \|W^*\|_F \propto \sqrt{\eta_{\text{muon}} \lambda}$.
   - At `1×` (`8e-4`, baseline), `baselines/3b` reaches `muon_weight_rms = 0.05859` at step `12,817`, still below the `50B` equilibrium `0.06434`, because $\tau = 12,500$ nearly equals the entire `12,817`-step Stage 1.
   - At `4×` (`3.2e-3`, `horizon_lr_muon_x4`), $\sum \eta_t \lambda = 4.9706$ ($\tau = 3,125$ steps, half-life `2,166` steps = `355M` tokens) and $\sqrt{\eta_{\text{muon}} \lambda}$ doubles (`2.00×`), causing a `+0.08045` nat lag at step `12,750` (`3.2692` vs `3.1887`) that the `5,493`-step cooldown (`-0.2500` vs `-0.1806`) cannot erase (`+0.01105` net loss).
   - Horizon power-law scaling $(50\text{B} / 3\text{B})^{0.25..0.30} \approx 2.0\times\text{–}2.3\times$ places the 3B Muon optimum around `1.6e-3` (`2.0×`), which was skipped in the `{1×, 4×}` grid. At `1.6e-3`, $\sum \eta_t \lambda = 2.4853$ ($e^{-2.4853} = 8.3\%$ init retention), $\tau = 6,250$ steps (less than half of Stage 1's `12,817` steps), and $\sqrt{\eta_{\text{muon}} \lambda}$ rises by only `1.41×` instead of `2.00×`.
3. **Exact change made & implementation status**:
   Pass `--lr 6e-4 --muon-lr 1.6e-3` (`146,496,016` params, `Δ = 0`). **ALREADY IMPLEMENTED** (`train.py:194-196`, `scripts/train.sh`, `modal_run.py`). Zero code edits.
4. **Pilot policy**:
   **SKIP PILOT.** Pure LR scalar change; identical VRAM (`~19.3 GiB`) and runtime (`~1.9h`), and 1,500-step pilots mis-rank high Muon LRs.
5. **Expected outcome & falsification criterion**:
   - **Expected**: Final frozen CE `2.996–3.001` (`-0.007` to `-0.012` nats vs `horizon_lr_control = 3.008139`), with `muon_weight_rms` stabilizing around `0.08–0.09` before step `12,817` and Stage-1 gap at `s12750` `≤ +0.025` nats.
   - **Falsified if**: Final CE `≥ 3.003` (`Δ > -0.005`) or Stage-1 gap at `s12750` exceeds `+0.030` without recovering during cooldown. If falsified, retain `--muon-lr 8e-4`.

---

#### Experiment A2 *(Optional Standalone)* — Intermediate PLE Static Scale (`--ple-static-scale ple_dim`, `α = 8.0`)

1. **What the baseline code currently does**:
   In [`model.py:430-441`](model.py), `_build_ple` sums `static = ple_embedding(input_ids)` (`std = 0.02`, $\text{RMS}(s_0) = 0.020$) and `contextual = ple_context_proj(ple_context_norm(token_emb))` (input RMS `1.0`, weight `std = 0.02`, fan-in `640`, so $\text{Var}(c_0) = 640 \times 0.02^2 = 0.256$, $\text{RMS}(c_0) = 0.506$) in BF16:
   $$\text{ple} = \frac{\alpha \cdot E_{\text{ple}}[x_t] + W_{\text{ctx}}\,\text{RMSNorm}(E_{\text{tok}}[x_t])}{\sqrt{2}}, \qquad \text{baseline } \alpha = 1.0$$
2. **Why that behavior is suboptimal**:
   - **BF16 alignment loss at step 0**: Because BF16 has 7 explicit mantissa bits, for $|c_0| \in [0.5, 1.0)$ one unit in the last place is $\text{ULP} = 2^{-8} = 0.00390625$. Adding $s_0$ ($\text{RMS} = 0.020$) to $c_0$ ($\text{RMS} = 0.506$, ratio `25.3:1` $\approx 2^{4.66}$) shifts $s_0$ right by `~4.7` bits, leaving only `~2.3` explicit mantissa bits (`~5` representable steps across `±0.020`).
   - **Slow growth over 3B tokens**: Probes of `pilot_5070ti/final_l3_mix.pt` (`α = 1.0, lr = 6e-4`) measured final `RMS(static) / RMS(contextual) = 0.1067 / 0.5436 = 0.196` overall (`0.104` in layer 0 up to `0.568` in layer 17), meaning `ple_embedding` (`37.75M` params) stayed ~80% suppressed through step `18,310`.
   - **Why test `α = 8.0` (`ple_dim`) vs already-validated `α = 25.30` (`d_model`)**: `track_a_ple_scale_d_model` gained `-0.01811` by step `12,750` but lost `25%` of that lead in cooldown (`-0.01354` final) as undecayed `ple_embedding` (`wd = 0.0`) outgrew Muon-decayed `ple_context_proj` (`wd = 0.1`). Setting $\alpha = \sqrt{64} = 8.0$ raises $\text{RMS}(s_0)$ to `0.160` (reducing BF16 right-shift to `~1.66` bits, preserving `~5.3` explicit mantissa bits / `~41` ULP steps) while multiplying the function-space step by `8.0×` (`0.0048`) instead of `25.3×` (`0.0152`).
3. **Exact change made & implementation status**:
   Pass `--ple-static-scale ple_dim` (`146,496,016` params, `Δ = 0`). **ALREADY IMPLEMENTED** (`model.py:50,421-441`, `train.py`, `scripts/train.sh`, `modal_run.py`, unit tests in `tests/test_ple_static_scale.py`). Zero code edits.
4. **Pilot policy**:
   **SKIP PILOT.** Identical tensor shapes, VRAM (`~19.3 GiB`), and throughput to `track_a_ple_scale_d_model`; CPU unit tests already pass. *(Optional standalone run: `ple_static_scale="d_model"` is already validated at `1×` AdamW (`-0.01354`), so A2 is only needed if testing the `α = 8.0` dose-response point at `1×` AdamW.)*
5. **Expected outcome & falsification criterion**:
   - **Expected**: Final frozen CE `2.996–3.000` (`-0.008` to `-0.012` nats vs `horizon_lr_control = 3.008139`), with smaller cooldown lead loss (`s12750 → s18310`) than `d_model`'s `+0.00457` nat loss.
   - **Falsified if**: Final CE `≥ 3.003` (`Δ > -0.005`).

---

#### Experiment A3 — Full Multi-Head Attention (`--n-kv-heads 8`)

1. **What the baseline code currently does**:
   In [`model.py:40-42, 168-178`](model.py), every attention layer uses 4:1 GQA: `n_heads = 8` (`q_width = 512`), `n_kv_heads = 2` (`kv_width = 128`), `head_dim = 64`. Each key/value head is shared across 4 query heads (`kv_repeat = 4`). Across all 18 layers, attention linear projections (`qkv_proj: [768, 640]` and `out_proj: [640, 512]`) total only `14,745,600` parameters (`10.07%` of the model).
2. **Why that behavior is suboptimal**:
   - **Rank and subspace compression in K/V**: `kv_width = 128` is `0.20 × d_model`. At every position $t$, all 8 attention heads must read from just two 64-dim key vectors and two 64-dim value vectors. On the 6 global layers attending over `2,048` tokens, 4 distinct query heads are forced to query the exact same 64-dim key space and aggregate the exact same 64-dim value space.
   - **Under-allocated attention capacity**: Unlike inference-bound serving models where KV-cache size dominates, 3B pretraining on an 80 GB H100 (or 24 GB 3090) has sufficient VRAM for `n_kv_heads = 8`. Adding 6 KV heads per layer expands `qkv_proj` from `[768, 640]` (`491,520` params) to `[1536, 640]` (`983,040` params), adding `18 × 491,520 = +8,847,360` parameters (`+6.04%`, bringing total parameters to `155,343,376`, which is `5,802,241` below the `161,145,617` Track A `+10%` upper bound).
   - **Muon batching bonus**: In [`muon.py:77-85, 111-118`](muon.py), `qkv_proj` splits into `[512, 512, 512]` instead of `[512, 128, 128]`. Q, K, and V slices now share identical shape `[512, 640]`, merging two Muon buckets (`18×[512,640]` + `36×[128,640]`) into one batched `54×[512,640]` Newton-Schulz call (**7 total Muon buckets instead of 8**).
3. **Exact change made & implementation status**:
   - **NEEDS IMPLEMENTATION (~25 LoC plumbing + unit tests)**: `model.py`, `muon.py`, `inference.py`, and all evaluation scripts already support arbitrary `n_kv_heads` dividing `n_heads = 8`. Plumbing is required only to expose `--n-kv-heads` (default `2`) in `train.py` (CLI arg, `validate_resume_model_config` guard, `MiniPLEConfig` constructor, startup log), `scripts/train.sh`, and `modal_run.py`, plus `tests/test_n_kv_heads.py` (exact `155,343,376` params, `96,583,680` Muon / `58,759,696` AdamW, `7` Muon buckets, causal invariance, resume guard, wrapper wiring).
   - **Parameters**: `155,343,376` (`+8,847,360`, `+6.04%`); Muon `96,583,680`, AdamW `58,759,696` (unchanged because `q_norm`/`k_norm` are `nn.RMSNorm(64)`).
   - **Memory and throughput**: Estimated `~21.1–21.4 GiB` peak allocated VRAM (`+1.6–2.1 GiB` over baseline `19.29 GiB`), `~2–4%` throughput overhead (`~1.95h`, `~$8.10` on H100).
4. **Pilot policy**:
   **RUN 200-STEP `--pilot` FIRST (`~$0.69` on H100).** Required because `qkv_proj` and FlashAttention K/V tensor shapes change from `[B, T, 2, 64]` to `[B, T, 8, 64]`. The 200-step pilot verifies: `155,343,376` trainable params, `96,583,680` Muon params, `torch.compile` completion without graph breaks, peak VRAM `≤ 22.5 GiB`, zero NaNs, and clean `evaluate_loss.py` checkpoint reload.
5. **Expected outcome & falsification criterion**:
   - **Expected**: Final frozen CE `2.986–2.996` (`-0.012` to `-0.022` nats vs `horizon_lr_control = 3.008139`), with the largest reductions in mid- and long-context buckets (`512–1023`, `1024–2047`, `256–2047_agg ≥ 0.010` nat improvement).
   - **Falsified if**: Final CE `> 2.998139` (`Δ > -0.010`) or `512–2047` buckets fail to improve despite the `+6.04%` parameter addition. *(For an iso-parameter check if needed later, `d_ff = 3,456` with `n_kv_heads = 2` has the exact same `155,343,376` parameter count.)*

---

#### Experiment A4 — `PLEInjection` Pre-Norm (`--ple-pre-norm`)

1. **What the baseline code currently does**:
   In [`model.py:298-313`](model.py), `PLEInjection` runs:
   ```python
   ple = self.ple_norm(ple)                              # RMSNorm(64)
   gate = F.gelu(self.gate(x), approximate="tanh")       # unnormalized x -> [64]
   update = self.out_proj(gate * ple)                    # [64 -> 640], init std=0.02
   return self.out_norm(update)                          # post-RMSNorm(640)
   ```
2. **Why that behavior is suboptimal (three quantified defects)**:
   - **Defect 1 — Step-0 residual variance dominated by PLE noise (`98.6%`)**: At initialization, `attn.out_proj` and `mlp.fc2` are zero-initialized, so `x_0 = sqrt(640) * token_emb` has variance $640 \times 0.02^2 = 0.256$ ($\text{RMS}(x_0) = 0.506$). However, `self.out_norm(update)` rescales each layer's random `PLEInjection` output to unit variance (`RMS = 1.0`). Across 18 layers, adding 18 independent unit-variance noise vectors injects $18 \times 1.0 = 18.0$ variance into the residual stream, producing `RMS(x_18) = 4.268` (`18.0 / 18.256 = 98.6%` random PLE noise).
   - **Defect 2 — `GELU` input saturation during training**: Because `self.gate(x)` receives **unnormalized** residual activations $x_\ell$, which grow across depth from `RMS = 2.45` to `31.40` (measured on `pilot_5070ti/final_l3_mix.pt`), `RMS(GELU(gate(x)))` reaches **`9.74` to `54.01`**, pushing inputs far outside GELU's smooth transition region `[-2, +2]` into saturated piecewise-linear behavior.
   - **Defect 3 — Post-norm cancels gate magnitude and Muon weight decay**: Because `out_norm(update)` divides `update` by its RMS, scaling `gate` down across channels cannot scale a layer's PLE output toward zero (measured layer-17 `ple` output RMS stays `1.39`), and scaling `out_proj.weight` by any constant $c > 0$ produces the exact same output, making Muon's `weight_decay = 0.1` ineffective on `ple.out_proj`.
3. **Exact change made & implementation status**:
   - **NEEDS IMPLEMENTATION (~35 LoC + unit tests)**: Behind `MiniPLEConfig.ple_pre_norm: bool = False` and CLI `--ple-pre-norm` (with resume guard in `train.py` and forwarding in `scripts/train.sh` and `modal_run.py`), replace post-`self.out_norm` with pre-`self.x_norm = nn.RMSNorm(640)` on `x`:
     ```python
     ple = self.ple_norm(ple)
     gate = F.gelu(self.gate(self.x_norm(x)), approximate="tanh")
     return self.out_proj(gate * ple)
     ```
   - **Keep `std = 0.02` on `ple.out_proj`** (do NOT zero-initialize it): With `x_norm(x)` at unit RMS, `gate(x_norm(x))` has `std = sqrt(640) * 0.02 = 0.506`, `RMS(GELU) ≈ 0.298`, and `out_proj` (`[640, 64]`, `std = 0.02`) outputs per-layer `RMS = 0.02 * sqrt(64) * 0.298 = 0.0477` (`Var = 0.00228`). Across 18 layers, total step-0 PLE noise variance drops **`440×`** (`18.0 → 0.041`), leaving `86.2%` clean `x_0` variance (`RMS(x_18) ≈ 0.545`) while preserving non-zero step-0 gradients on `ple.x_norm`, `ple.gate`, `ple.out_proj`, `ple_embedding`, and `ple_context_proj`.
   - **Parameters & optimizer groups**: Exact `Δ = 0` (`-11,520` `out_norm` + `+11,520` `x_norm` → `146,496,016` total; `x_norm` is `nn.RMSNorm`, automatically routed to AdamW `wd = 0.0` by `muon.py:58-62`). Zero VRAM or throughput overhead.
   - **Expected step-0 CE behavior (not a bug)**: Because `x_18` stays `92.8%` aligned with `x_0 = sqrt(640) * E_tok[x_t]` and the output head is tied to `E_tok`, `final_norm(x_18) @ E_tok.T` assigns a self-logit of `+11.91` to repeating `x_t`, making step-0 CE `~12.14` (vs baseline `10.52`). This decays within `~10` warmup steps.
4. **Pilot policy**:
   **RUN 200-STEP `--pilot` FIRST (`~$0.69` on H100).** Required because the residual forward graph and initialization scale change. Verifies: step-0 CE `~12.1` drops below `5.6` by step 200, finite gradient norms with zero NaNs or persistent clipping, and clean `evaluate_loss.py` reload.
5. **Expected outcome & falsification criterion**:
   - **Expected**: Final frozen CE `2.993–3.001` (`-0.007` to `-0.015` nats vs `horizon_lr_control = 3.008139`), `gate` RMS staying in `O(1)` (`~0.5–2.5`), and stable `ple.out_proj` weight norms.
   - **Falsified if**: Final CE `> 3.001` (`Δ > -0.007`) or `ple.out_proj` norms diverge.

---

## 3. Excluded and Deferred Experiments (Empirical & Mathematical Reasons)

The following ideas are **not** queued in Phase A, matching Section 2.2 of [`EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md`](EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md):

| Experiment / Proposal | Status | Measured Result or Quantitative Reason for Exclusion |
|---|---|---|
| `track_a_swiglu_d2048` (`--ffn-type swiglu --d-ff 2048`) | Executed (3B) | Regressed to `3.013540` (`+0.00365` log / `+0.00359` eval vs `track_a_control`), worst `Avg4` (`43.54%`), ~6% slower on L4. Cutting FFN width `3072 → 2048` (`-33%`) reduced `ReLU²` sparsity capacity. |
| `--ffn-type reglu2 --d-ff 2048` | Coded, skipped | Suffers the identical `-33%` FFN width reduction (`2048` vs `3072`) required to stay iso-parameter with 3 FFN matrices. |
| `track_a_full_softmax` (`--sampled-softmax off`) | Executed (3B) | Regressed to `3.012207` eval / `3.012179` log (`+0.00225 / +0.00228` vs `track_a_control`). Its `-0.05036` Stage-1 lead at step `10,250` was a logit-calibration bias of `P=10,240` erased when control switched to `P=14,336` (step `10,437`) and full `32,768` (step `12,817`). |
| `--no-full-softmax-at-decay` (`NEW_EXPERIMENTS_2` R5) | Dropped | Hardcoded ON in `scripts/train.sh:203` and `modal_run.py:371`. Switching to full softmax at step `12,817` gave control an immediate `-0.02941` nat unbiasing drop (`12,750 → 13,000`). Delaying full softmax to `93%` (step `17,029`, where linear LR is `0.233 × peak`) cuts cumulative full-vocab calibration budget **`18.4×`** (`149.2` vs `2,746` peak-LR-equiv steps, or `77.8` under `sqrt`), while its theoretical upper bound is `≤ 0.01126` nats (`0.01354 - 0.00228`). |
| `horizon_lr_muon_x4` (`--lr 6e-4 --muon-lr 3.2e-3`) | Executed (3B) | Falsified: `3.019188` (`+0.011049` vs `horizon_lr_control`), and `4×` Muon also degraded `horizon_lr_x4` by `+0.005536` vs `horizon_lr_adamw_x4`. Cumulative WD $\sum \eta_t\lambda = 4.9706$ overshot. |
| `cooldown_cosine` (`--decay-shape cosine`) | Executed (CD) | Falsified: `3.013065` eval / `3.013132` log (`+0.00418 / +0.00424` vs `pilot_5070ti`). LR decayed to `4.9e-9` at step `18,300`, stalling the final `560` updates (`-0.00222` drop vs linear's `-0.01024`). |
| Naive `adamw_x4` + `--ple-static-scale d_model` | Forbidden | Pushes static PLE function-space step to `25.30 × 2.4e-3 = 0.0607` (`101.2×` baseline) with `wd = 0.0`, causing `ple_norm((s+c)/sqrt(2))` to suppress `ple_context_proj`. Use `--ple-static-scale ple_dim` (`α = 8.0`, `Δs = 0.0192`) if ever pairing with `4×` AdamW. |
| `--local-window 512` (coded in `29504a1`) | Dropped | Doubles local attention FLOPs (`~3–5%` slower) to cover positions `256–511`, which `--global-rope-fraction 0.5` already improves by `-0.01182` nats at `0` FLOP cost. |
| Untied `lm_head` | Illegal | Adds `32,768 × 640 = +20,971,520` params → `167,467,536` (`+14.32%`, exceeding the `161,145,617` Track A cap) and breaks `scripts/evaluate.py:92` and `evaluate/position_bucket_ce.py:82`, which read `token_embedding.weight` directly. |
| Separate `ple_embedding` AdamW LR | Unimplemented | Subsumed by `--ple-static-scale ple_dim` (`0` code edits). |
| Value Residuals | Unimplemented | Lower expected return than directly eliminating 4:1 GQA compression with `--n-kv-heads 8`. |
| Muon spectral `sqrt(r/c)` scaling | Unimplemented | Shrinks the update scale on zero-initialized `mlp.fc2` (`[640, 3072]`) by `4.8×` relative to Moonlight `0.2 * sqrt(max(r, c))` (`muon.py:40`). |
| Cautious Weight Decay | Unimplemented | Unnecessary once `--muon-lr` is kept in `8e-4–1.6e-3` ($\sum \eta\lambda \le 2.49$) instead of `3.2e-3` ($\sum \eta\lambda = 4.97$). |
| Z-Loss | Unimplemented | Logits are already well-bounded (`pilot_5070ti` step `18,310`: `lse mean = 22.14, max = 37.15`, `0 / 1,830` gradient clips). |
| Intra-document `<\|bos\|>` masking | Unimplemented | Requires variable-length attention-sink kernels and introduces `torch.compile` graph-break risk. |
| Per-head QK-Norm (`[n_heads, head_dim]`, `+9,216` / `+16,128` params) | Deferred backlog | Unit-gain `RMSNorm(64)` caps exact-match logit at $8 \times 8 / \sqrt{64} = 8.0$ (below $\ln Z_{\text{bg}} \approx 8.12$ at $T=2048$), so global layers grew `q_norm`/`k_norm` to `1.64–1.83`. `adamw_x4` (`2.4e-3`) already accelerated this gain growth `4×`. **Implementation warning if revisited**: `muon.py:58-75` excludes only `nn.Embedding`, `nn.RMSNorm`, and `p.ndim < 2`; a custom 2D `[n_heads, head_dim]` gain parameter would be silently routed into Muon (`wd=0.1`) unless explicitly excluded. |
