# Track A — Fix 640:1 Variance Imbalance & BF16 Truncation in `_build_ple`

- **Team / authors:** Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213), Francesco Giammaria (2108040)
- **Primary track:** A (Lower full-vocabulary validation CE at equal tokens, 0-parameter delta)
- **One-sentence research question:** Does scaling the static PLE lookup `ple_embedding` by $\sqrt{d_{\text{model}}} = \sqrt{640} \approx 25.3$ in `_build_ple` eliminate the 640:1 variance imbalance and BF16 truncation against the contextual PLE branch, lowering frozen full-vocabulary next-token validation CE at `2,999,910,400` training tokens with zero parameter, VRAM, or throughput overhead?

## Hypothesis and mechanism

In `MiniPLEModel._build_ple` (`model.py`), per-layer embeddings are formed as the sum of a static token lookup and a contextual projection:
- **Static branch:** `ple_embedding` (`32,768 × 18 × 64 = 37,748,736` parameters, **25.8%** of the `146,496,016`-parameter model) is initialized with `std = 0.02` ($\text{Var} = 4 \times 10^{-4}$) and added unscaled in BF16.
- **Contextual branch:** `contextual = ple_context_proj(ple_context_norm(token_emb))`, where `ple_context_norm` normalizes `token_emb` to unit RMS and `ple_context_proj` (`Linear(640, 18 × 64, bias=False)`) is initialized with `std = 0.02`. Consequently, at initialization `contextual` has $\text{std} = 0.02 \times \sqrt{640} \approx 0.506$ ($\text{Var} = 0.256$).

This creates a **640:1 variance imbalance** (**25.3:1 amplitude ratio**) between the two branches at initialization:
1. **BF16 precision loss (~5 bits truncated):** Adding a `std = 0.02` static vector to a `std = 0.506` contextual vector in BF16 (7-bit mantissa) shifts the static component down by $\log_2(\sqrt{640}) \approx 4.66$ bits, truncating ~5 bits of precision on every forward pass and suppressing fine-grained static token distinctions.
2. **25.3× slower relative AdamW updates:** Unlike `token_embedding` (which is scaled by $\sqrt{d_{\text{model}}}$ in `forward`), `ple_embedding` receives no forward scale factor. Because `ple_embedding` and `ple_context_proj` are both trained with AdamW at the same peak LR (`6e-4`), the unscaled static branch's effective relative contribution to `ple` moves ~25.3× more slowly per step unless weights grow by ~25×.

**Treatment (`--ple-static-scale d_model`, primary candidate):** Multiply the FP32 `ple_embedding` lookup by $\sqrt{d_{\text{model}}} = \sqrt{640} \approx 25.298$ *before* casting to `token_emb.dtype` (BF16), matching the $\sqrt{d_{\text{model}}}$ scaling already applied to `token_embedding` and restoring $\text{Var}(\text{static}) / \text{Var}(\text{contextual}) \approx 1.0$ at initialization.

**Optional ablation (`--ple-static-scale ple_dim`):** Multiply by $\sqrt{\text{ple\_dim}} = \sqrt{64} = 8.0$ (giving an intermediate variance ratio `ple_dim / d_model = 0.1`) to test whether full variance matching (`d_model`) outperforms partial scaling (`ple_dim`).

## Implementation contract

- `MiniPLEConfig.ple_static_scale: str = "none"` in `model.py` with `choices = ("none", "d_model", "ple_dim")`, validated in `MiniPLEConfig.validate()`, and backward-compatible in `MiniPLEConfig.from_checkpoint()` (missing key defaults to `"none"`).
- `train.py` and `scripts/train.sh` expose `--ple-static-scale <none|d_model|ple_dim>` (default `"none"`, env override `PLE_STATIC_SCALE`) and enforce resume compatibility in `train.py` (matching missing legacy keys to `"none"`).
- When `ple_static_scale == "none"`, `_build_ple` preserves bit-exact baseline behavior.

## Primary test, controls, and falsification criteria

- **Primary metric:** Frozen full-vocabulary next-token CE (in nats) on the first `128 × 2048 = 262,144` targets of `baselines/validation/val_l2.bin`, scored with `scripts/evaluate_loss.py --batch-size 20`.
- **Target & comparison:** Compare $\Delta = \text{CE}(\text{d\_model}) - \text{CE}(\text{matched control})$ at exactly `2,999,910,400` tokens (`18,310` updates) on the same reconstructed `data/ultrafineweb_3b` corpus. The historical 3B reference `3.0081611946225166` is reported for context only.
- **Falsification criteria:**
  - $\Delta \le -0.010$ nats with stable gradients (and improved `RMS(static)/RMS(contextual)` balance without excessive train–val overfitting): hypothesis supported.
  - $-0.010 < \Delta < +0.010$ nats: inconclusive / within single-seed noise band.
  - $\Delta \ge +0.010$ nats, persistent gradient spikes, or a widened train–val gap from over-parameterized static memorization that hurts validation CE: hypothesis falsified.
- **Mechanism diagnostics:**
  1. `RMS(static) / RMS(contextual)` in `_build_ple` at initialization (expected `~0.0395` for `"none"`, `~1.0` for `"d_model"`, `~0.316` for `"ple_dim"`) and on trained checkpoints.
  2. Train–val CE gap (`train_loss` vs frozen `val_loss`) across training to verify whether higher static capacity/effective LR induces memorization or generalizes cleanly.
- **Local checkpoint availability check (read-only):** `baselines/3b/final_l3_mix.pt` is not present locally (only `baselines/3b/` logs, metadata, and plots are checked in), whereas local student checkpoints exist in `runs/` (including `runs/pilot_5070ti/final_l3_mix.pt`, `runs/cooldown_cosine/final_l3_mix.pt`, `runs/cooldown_sqrt/final_l3_mix.pt`, and `runs/track_a_swiglu_d2048/final_l3_mix.pt`). Therefore, the zero-cost `RMS(static)/RMS(contextual)` diagnostic on the official 3B reference awaits downloading `baselines/3b/final_l3_mix.pt` (`scripts/download_checkpoints.py --checkpoint 3b`), or can be measured locally on `runs/pilot_5070ti/final_l3_mix.pt` without GPU training.
- **Controls held fixed:** Random initialization (`seed=1337`), `146,496,016` total/trainable/active parameters (**0-parameter delta**), zero extra VRAM or throughput cost, batch geometry (`20 × 4 × 2048`), data order, `pr360` + `--full-softmax-at-decay`, `lr=6e-4`, `muon_lr=8e-4`, `wd=0.1`, linear cooldown, and frozen `128 × 2048` validation grid every `250` updates.

## Experiment ledger

All Experiment 2 runs are planned (zero training tokens and zero GPU-hours consumed). Base revision: `b91efce5c10ee4cc61797ab78c853934f743faf0` plus the Experiment 2 `ple_static_scale` changes.

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| pilot-control | `--ple-static-scale none` (1,500-step pilot) | 1337 | 245,760,000 | — | Planned | Establish matched pilot CE & `RMS(static)/RMS(contextual)` |
| pilot-d_model | `--ple-static-scale d_model` ($\sqrt{640}$, 1,500-step pilot) | 1337 | 245,760,000 | — | Planned | Promote to full 3B if stable and beats `pilot-control` |
| pilot-ple_dim | `--ple-static-scale ple_dim` ($\sqrt{64}$, optional 1,500-step ablation) | 1337 | 245,760,000 | — | Planned | Compare partial vs full variance matching |
| full-control | `--ple-static-scale none` (3B control) | 1337 | 2,999,910,400 | — | Planned | Establish matched full-budget CE on same corpus |
| full-d_model | `--ple-static-scale d_model` ($\sqrt{640}$, primary 3B candidate) | 1337 | 2,999,910,400 | — | Planned | Test `-0.010`-nat criterion vs `full-control` |

## CPU checks, bounded 1,500-step pilot, and exact commands

Run CPU verification before allocating GPU time:

```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
```

Because `train.py` validates `mix_start_tokens` against the prepared `metadata.json`, prepare a dedicated pilot directory (`data/ple_static_scale_1500`) and reuse its exact bytes across all 1,500-step pilot arms (`1,000` Stage-1 updates + `500` cooldown updates = `245,760,000` tokens):

```bash
pilot=data/ple_static_scale_1500
python prepare_data.py --out-dir "$pilot" --stage1-tokens 163840000 \
  --decay-tokens 81920000 --mix-start-tokens 116981760
python train.py --data-dir "$pilot" --validate-data-only

run_pilot() {
  GPU_ID="${GPU_ID:-0}" DATA_DIR="$pilot" OUT_DIR="runs/ple_static_pilot_$1" \
    STAGE1_TOKENS=163840000 DECAY_TOKENS=81920000 MIX_START_TOKENS=116981760 \
    WARMUP_TOKENS=10000000 bash scripts/train.sh --ple-static-scale "$1"
}
run_pilot none
run_pilot d_model
# Optional ablation:
run_pilot ple_dim
```

Compare frozen validation CE at steps `1,000`, `1,250`, and `1,500`, along with `grad_norm` stability and train–val CE gap in `metrics.jsonl`. Promote `d_model` to the full `2,999,910,400`-token run on the shared `data/ultrafineweb_3b` corpus only if it is stable and improves over `pilot-control`:

```bash
GPU_ID=0 OUT_DIR=runs/ple_static_control bash scripts/train.sh --ple-static-scale none
GPU_ID=0 OUT_DIR=runs/ple_static_d_model bash scripts/train.sh --ple-static-scale d_model
# Equivalent direct train.py invocation (e.g., for custom launchers):
# python train.py --data-dir data/ultrafineweb_3b --out-dir runs/ple_static_d_model \
#   --ple-static-scale d_model --full-softmax-at-decay --seed 1337
```

Evaluate full-budget checkpoints on the frozen protocol (`scripts/evaluate_loss.py --batch-size 20`) and the four-task suite (`scripts/evaluate.py --batch-size 8`), and record final results in `templates/result.json` and `templates/REPORT.md`.
