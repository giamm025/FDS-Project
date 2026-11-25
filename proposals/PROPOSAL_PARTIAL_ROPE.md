# Experiment proposal — Experiment 2: Partial RoPE on Global Layers (50% Rotated, 50% NoPE)

- **Team / authors:** Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213), Francesco Giammaria (2108040)
- **Primary track:** A (Lower full-vocabulary validation CE at equal tokens)

- **One-sentence research question:** Does rotating 50% of each attention head's dimensions (`rotary_dim = 32 / 64`) on MiniPLE's 6 global layers (`G`) — while keeping the other 50% unrotated (NoPE) and all 12 local layers (`L`) at full 64-dim RoPE — lower frozen full-vocabulary next-token validation CE (especially at long-range positions `256–2047`) at 2,999,910,400 training tokens?

- **Hypothesis and mechanism:**
  - **Control (`global_rope_fraction = 0.0`, baseline `global_nope = True`):** Hybrid layout `GGLLLGLLLGLLLGLLLG`. The 12 local layers (`L`, window `256`) apply full 64-dim RoPE (`rope_base = 10,000.0`). The 6 global layers (`G`, layers 1, 2, 6, 10, 14, 18; full 2,048 context) use pure NoPE (`self.rope = None`), so long-range attention across distances `256..2047` has no explicit relative-distance encoding.
  - **Treatment (`global_rope_fraction = 0.5`, Partial RoPE):** Keep the 12 local layers completely unchanged (full 64-dim RoPE, `local_window = 256`). On the 6 global layers, apply interleaved RoPE to the first `32` dimensions of `Q` and `K` (`16` rotary pairs, `rope_base = 10,000.0`) and leave the remaining `32` dimensions unrotated (NoPE).
  - **Mechanism:** Prior RoPE analyses (e.g., Barbero et al., 2024; GPT-NeoX / GLM partial rotary designs) show attention heads use some subspace dimensions for relative positional/structural tracking and others for position-free semantic content retrieval. Partial RoPE (50%) explicitly separates those two roles on global layers, giving long-range attention direct relative-distance awareness across `256..2047` without sacrificing pure content-matching capacity.
  - **Optional ablation (`global_rope_fraction = 1.0`, if GPU budget permits):** Full global RoPE (`64 / 64` dims rotated) to compare `0.0` (NoPE) vs. `0.5` (Partial RoPE) vs. `1.0` (Full RoPE).

- **Primary metric and exact success criterion:**
  - Primary metric: frozen full-vocabulary next-token CE (in nats) on the first `128 × 2048 = 262,144` targets of `baselines/validation/val_l2.bin`, scored with `scripts/evaluate_loss.py`.
  - Mandatory mechanism diagnostic: per-position validation CE buckets **`0–255`**, **`256–511`**, **`512–1023`**, **`1024–2047`** (and aggregate `256–2047`) via `evaluate/position_bucket_ce.py`. A genuine long-range benefit from global Partial RoPE should show up predominantly in the `256–2047` buckets.
  - Comparison: $\Delta = \text{CE}(\text{Partial RoPE 0.5}) - \text{CE}(\text{matched NoPE control})$ on the exact same reconstructed `data/ultrafineweb_3b` corpus. Historical 3B reference `3.0081611946225166` is reported for context only.
  - Decision rule:
    - $\Delta \le -0.01$ nats (with consistent gain in `256–2047` position buckets): hypothesis supported.
    - $-0.01 < \Delta < +0.01$ nats: inconclusive / within single-seed noise band.
    - $\Delta \ge +0.01$ nats (or no improvement in `256–2047` buckets): hypothesis falsified.

- **Control and treatment (what changes, what is held fixed):**
  - **Held fixed:** reconstructed `data/ultrafineweb_3b` corpus, frozen tokenizer (`78025606...`) and validation stream (`cd9b0e5c...`), seed (`1337`), token budget (`2,999,910,400`), batch geometry (`micro_batch=20`, `grad_accum=4`, `seq_len=2048`, `163,840` tokens/update), WSD linear cooldown schedule, sampled softmax (`pr360` + `--full-softmax-at-decay`), FFN (`relu2`, `d_ff=3072`), local attention (`local_window=256`, full 64-dim RoPE), learned sinks, PLE (`ple_dim=64`), optimizer (`MuonAdamW`, `lr=6e-4`, `muon_lr=8e-4`, `wd=0.1`, `momentum=0.95`, `ns_steps=5`).
  - **Changed (single factor):** `--global-rope-fraction 0.5` vs control `--global-rope-fraction 0.0`.

- **Parameters (total / trainable / active / auxiliary; expected peak VRAM):**
  - **Total / Trainable / Deployed / Active-per-token:** `146,496,016` / `146,496,016` / `146,496,016` / `146,496,016` (**0-parameter delta** vs baseline; well inside the ±10% band `131,846,415–161,145,617`).
  - **Parameter-free buffers:** 6 global layers each add non-persistent FP32 `cos` and `sin` buffers of shape `(2048, 16)` (`6 × 2 × 2048 × 16 × 4 bytes ≈ 1.5 MiB` total — negligible).
  - **Expected peak VRAM & throughput:** virtually identical to baseline control (tiny elementwise rotary op on half of `Q`/`K` on 6 of 18 layers).

- **Starting seed or checkpoint SHA256 and inherited training budget:**
  - Starts from **random initialization** with `--seed 1337` (inherited training budget: `0` tokens).
  - Cannot be validly resumed from a `global_nope=True` Stage-1 checkpoint (guarded by `validate_resume_model_config` in `train.py`).

- **Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:**
  - Reconstructed locally (or on Modal persistent volume `/vol/data/ultrafineweb_3b`) via `prepare_data.py` with `datasets==5.0.1` (same frozen corpus as the matched NoPE control).
  - Frozen `baselines/validation/tokenizer.json` (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`) and `baselines/validation/val_l2.bin` (SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`).
  - Document-disjoint `format_version=2` packing; 0 planned repeats; unchanged 75/12.5/12.5 stable mix (from update 9,155) and 50/25/25 cooldown mix (from update 12,817).

- **Training token budget, evaluation grid, learning-rate schedule:**
  - Exact budget: `2,999,910,400` predicted tokens (`18,310` updates × `163,840` tokens/update): Stage 1 = `12,817` updates (`2,099,937,280` tokens), Cooldown = `5,493` updates (`899,973,120` tokens).
  - Evaluation grid: every `250` updates (`40,960,000` tokens) plus final update `18,310`.
  - LR schedule: linear warmup (`10,000,000` tokens / `62` steps) → stable peak (`lr=6e-4`, `muon_lr=8e-4`) → linear decay to `0` (`--decay-shape linear`).

- **GPU model/allocation, estimated per-run and total GPU-hours:**
  - Modal cloud single GPU: **1× NVIDIA L4 (24 GB VRAM) + 4 physical CPU cores** (`~$1.12/h`; CPU-only data prep `~$0.32/h`), disclosing L4 hardware honestly per `docs/PROTOCOL.md` (no RTX 3090 wall-time claims).

- **Pilot, correctness check, and ablation:**
  - **Pre-run CPU checks (no GPU):**
    1. `python3 scripts/check_starter.py`
    2. `python3 scripts/verify_artifacts.py --checkpoints none`
    3. `python -m unittest discover -s tests -v` (includes `tests/test_partial_rope.py`: exact `146,496,016` param count, first 32 dims rotated / last 32 dims unchanged on global layers, causality, `_decoder` vs `forward_cached` numerical agreement, finite gradients & accumulation equivalence, checkpoint round-trip & legacy compatibility, 2-step resume equivalence, resume mismatch guards, `scripts/train.sh` forwarding, and `evaluate/position_bucket_ce.py` bucket-to-overall consistency).
  - **Bounded GPU pilot:** 200-step pilot (`--pilot` in `modal_run.py`) verifying `torch.compile`, peak VRAM, `tok/s`, and zero NaNs before launching the full 3B run.
  - **Optional ablation (if budget permits):** `--global-rope-fraction 1.0` (Full Global RoPE) vs `0.5` (Partial RoPE) vs `0.0` (NoPE control).

- **Stopping conditions and target-checkpoint saving:**
  - Train to exact update `18,310` (`2,999,910,400` tokens), saving `final_l3_mix.pt` (plus `latest.pt` every `1,000` updates, `mix_start.pt`, and `stage1_end.pt`). If a Modal invocation approaches the 24h limit, resume cleanly with `--resume latest` and disclose the restart and any replayed steps honestly.

- **Exact launch & evaluation commands (Modal L4 + 4 CPU cores):**
  ```bash
  # 1. Bounded pilot (CPU prep + 200-step L4 pilot)
  modal run --detach modal_run.py --action prepare --pilot
  modal run --detach modal_run.py --action train \
    --run-name pilot_partial_rope50 --global-rope-fraction 0.5 --pilot

  # 2. Full 3B corpus prep on CPU-only (skip if /vol/data/ultrafineweb_3b already exists)
  modal run --detach modal_run.py --action prepare

  # 3. Experiment 2: Partial RoPE 50% on Global Layers (full 3B scratch run, seed 1337)
  modal run --detach modal_run.py --action train \
    --run-name track_a_partial_rope50 --global-rope-fraction 0.5 --seed 1337
  # (If resuming after 24h timeout: append --resume latest)

  # 4. Official evaluation on L4 (frozen CE + per-position CE buckets + 4-task benchmarks)
  modal run --detach modal_run.py --action eval --run-name track_a_partial_rope50

  # 5. Download run artifacts and run local analysis/plots
  modal volume get miniple-storage runs/track_a_partial_rope50 ./runs/
  python loss_plots.py runs/track_a_partial_rope50
  python evaluate/confronta_partial_rope.py \
    --control <control_run_name> --runs <control_run_name> track_a_partial_rope50
  ```

- **Primary references and code revisions:**
  - Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding* (arXiv:2104.09864).
  - Black et al. (2022), *GPT-NeoX-20B* (partial rotary embeddings).
  - Barbero et al. (2024), *Round and Round We Go! What Makes Rotary Positional Encodings Useful?* (arXiv:2410.06205).
  - Kazemnejad et al. (2023), *The Impact of Positional Encoding on Length Generalization in Transformers* (NoPE, arXiv:2305.19466).
  - Base repository: `spindro/miniple-challenge` v1.0.2 (record exact commit hash and `git diff` patch before launch).

- **Known risks or uncertainties:**
  - Single seed (`1337`) yields a preliminary observation unless budget allows additional seeds (`1338`, `1339`).
  - Public `128 × 2048` validation set is a development measurement; label claims accordingly until instructor held-out evaluation is available.
  - Because `local_window = 256` already handles short-range relative positions with full RoPE, gains may be modest overall and concentrated in `256–2047` buckets.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control (`global_rope_fraction=0.0`) | Matched scratch NoPE baseline on same corpus | 1337 | 2,999,910,400 | TBD | Pending / reuse matched control | Reference CE & bucket baseline |
| candidate (`global_rope_fraction=0.5`) | Exp 2: Global Partial RoPE (32/64 dims) | 1337 | 2,999,910,400 | TBD | Setup & CPU tests complete; pending Modal L4 run | Apply ±0.01 nat rule + bucket check |
| ablation (`global_rope_fraction=1.0`) | Optional: Full Global RoPE (64/64 dims) | 1337 | 2,999,910,400 | TBD | Optional (if budget permits) | Compare 0.0 vs 0.5 vs 1.0 |
