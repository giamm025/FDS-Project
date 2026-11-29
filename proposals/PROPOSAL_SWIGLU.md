# Experiment proposal — Experiment 1: Iso-Parameter SwiGLU FFN

- **Team / authors:** Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213), Francesco Giammaria (2108040)
- **Primary track:** A (Lower full-vocabulary validation CE at equal tokens)

- **One-sentence research question:** Does replacing MiniPLE's un-gated `ReLU²` MLP (`d_ff = 3072`) with an iso-parameter gated `SwiGLU` FFN (`d_ff = 2048`, 0-parameter delta) lower frozen full-vocabulary next-token validation CE after 2,999,910,400 training tokens?

- **Hypothesis and mechanism:**
  - **Control (`relu2`, `d_ff = 3072`):** Each of the 18 blocks uses `ReLU2MLP` with two bias-free linear layers (`fc1: 640 → 3072`, `fc2: 3072 → 640`) and `F.relu(h).square()`. Total FFN linear weights across 18 layers: $18 \times 2 \times 640 \times 3072 = 70{,}778{,}880$ (plus $18 \times 640 = 11{,}520$ `RMSNorm` weights = $70{,}790{,}400$).
  - **Treatment (`swiglu`, `d_ff = 2048`):** Replace `ReLU2MLP` with `SwiGLUMLP` using three bias-free linear layers (`w_gate: 640 → 2048`, `w_up: 640 → 2048`, `w_down: 2048 → 640`) and multiplicative gating $\text{SwiGLU}(x) = (\text{SiLU}(W_{\text{gate}}\hat{x}) \odot W_{\text{up}}\hat{x}) W_{\text{down}}$, zero-initializing `w_down.weight` to match `fc2.weight`. Total FFN linear weights: $18 \times 3 \times 640 \times 2048 = 70{,}778{,}880$ (plus $11{,}520$ `RMSNorm` weights = $70{,}790{,}400$).
  - **Mechanism:** Smooth multiplicative gating (`SiLU` gate modulating a linear projection) can express input-dependent feature routing more efficiently per parameter than un-gated `ReLU²`. Conversely, `ReLU²` has strong activation sparsity and a 50% wider intermediate width (`3072` vs `2048`), and `MuonAdamW` orthogonalizes three `[2048, 640]`/`[640, 2048]` matrices instead of two `[3072, 640]`/`[640, 3072]` matrices — making this a genuine scientific test.
  - **Optional mechanism ablation (`reglu2`, `d_ff = 2048`, if GPU budget permits):** $\text{ReGLU}^2(x) = (\text{ReLU}(W_{\text{gate}}\hat{x})^2 \odot W_{\text{up}}\hat{x}) W_{\text{down}}$ to separate *multiplicative gating* from *SiLU vs. ReLU²*.

- **Primary metric and exact success criterion:**
  - Primary metric: frozen full-vocabulary next-token CE (in nats) on the first `128 × 2048 = 262,144` targets of `baselines/validation/val_l2.bin`, scored with `scripts/evaluate_loss.py`.
  - Comparison: $\Delta = \text{CE}(\text{SwiGLU}) - \text{CE}(\text{matched ReLU}^2\text{ control})$ on the exact same reconstructed `data/ultrafineweb_3b` corpus. Historical 3B reference `3.0081611946225166` is reported for context only (different historical training slices).
  - Decision rule (consistent with our Track A protocol):
    - $\Delta \le -0.01$ nats: hypothesis supported (SwiGLU improves equal-token quality).
    - $-0.01 < \Delta < +0.01$ nats: inconclusive / within single-seed noise band.
    - $\Delta \ge +0.01$ nats: hypothesis falsified (SwiGLU performs worse than `ReLU²` at iso-parameters).

- **Control and treatment (what changes, what is held fixed):**
  - **Held fixed:** reconstructed `data/ultrafineweb_3b` corpus, frozen tokenizer (`78025606...`) and validation stream (`cd9b0e5c...`), seed (`1337`), token budget (`2,999,910,400`), batch geometry (`micro_batch=20`, `grad_accum=4`, `seq_len=2048`, `163,840` tokens/update), WSD linear cooldown schedule, sampled softmax (`pr360` + `--full-softmax-at-decay`), attention layout (`GGLLLGLLLGLLLGLLLG`, `local_window=256`, global NoPE, learned sinks), PLE (`ple_dim=64`), optimizer (`MuonAdamW`, `lr=6e-4`, `muon_lr=8e-4`, `wd=0.1`, `momentum=0.95`, `ns_steps=5`).
  - **Changed (single factor):** `--ffn-type swiglu --d-ff 2048` vs control `--ffn-type relu2 --d-ff 3072`.

- **Parameters (total / trainable / active / auxiliary; expected peak VRAM):**
  - **Total / Trainable / Deployed / Active-per-token:** `146,496,016` / `146,496,016` / `146,496,016` / `146,496,016` (**0-parameter delta** vs baseline; well inside the ±10% band `131,846,415–161,145,617`).
  - **Auxiliary / extra parameters:** `0`.
  - **Optimizer parameter split:** identical to baseline (`Muon` hidden 2D matrices = exact same count; `AdamW` embeddings/norms/sinks = exact same count).
  - **FFN matmul FLOPs/token:** identical ($3 \times 640 \times 2048 = 2 \times 640 \times 3072 = 3{,}932{,}160$ MACs per layer per token); small extra elementwise cost for `SiLU` + multiply.
  - **Expected peak VRAM:** comparable to baseline control (slightly lower peak intermediate activation width `2048` vs `3072`, with one extra saved tensor `w_gate(h)` / `w_up(h)` per block before gating; measure and report actual `peak X.XX GiB` from `train.log`).

- **Starting seed or checkpoint SHA256 and inherited training budget:**
  - Starts from **random initialization** with `--seed 1337` (inherited training budget: `0` tokens).
  - Cannot be resumed from a `relu2` Stage-1 checkpoint (guarded by `validate_resume_model_config` in `train.py`).

- **Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:**
  - Reconstructed locally via `prepare_data.py` into `data/ultrafineweb_3b` (same frozen corpus as the matched `relu2` control).
  - Frozen `baselines/validation/tokenizer.json` (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`) and `baselines/validation/val_l2.bin` (SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`).
  - Document-disjoint `format_version=2` packing; 0 planned repeats; unchanged 75/12.5/12.5 stable mix (from update 9,155) and 50/25/25 cooldown mix (from update 12,817).

- **Training token budget, evaluation grid, learning-rate schedule:**
  - Exact budget: `2,999,910,400` predicted tokens (`18,310` updates × `163,840` tokens/update): Stage 1 = `12,817` updates (`2,099,937,280` tokens), Cooldown = `5,493` updates (`899,973,120` tokens).
  - Evaluation grid: every `250` updates (`40,960,000` tokens) plus final update `18,310`.
  - LR schedule: linear warmup (`10,000,000` tokens / `62` steps) → stable peak (`lr=6e-4`, `muon_lr=8e-4`) → linear decay to `0` (`--decay-shape linear`).

- **GPU model/allocation, estimated per-run and total GPU-hours:**
  - Single GPU run (on allocated RTX 3090 24 GB or local single GPU — record exact GPU UUID/model, driver, PyTorch/CUDA/FlashAttention/Liger versions, and peak VRAM in final report).
  - Estimated ~11–13 GPU-hours per full 3B scratch run (depending on hardware and whether `--grad-checkpointing` is needed on 16 GB VRAM).

- **Pilot, correctness check, and ablation:**
  - **Pre-run CPU checks (no GPU):**
    1. `python3 scripts/check_starter.py`
    2. `python3 scripts/verify_artifacts.py --checkpoints none`
    3. `python -m unittest discover -s tests -v` (includes `tests/test_swiglu.py`: exact `146,496,016` param count, zero-init residual output, `SwiGLU`/`ReGLU²` formula check, causality, gradient flow & accumulation equivalence, `MuonAdamW` group assignment parity, legacy checkpoint compatibility, 2-step resume equivalence, and resume mismatch guards).
  - **Bounded GPU pilot (recommended before committing full 3B run):** short 100–250 step check on target GPU verifying compilation (`torch.compile`), zero NaNs, peak VRAM, and tokens/sec vs matched `relu2` control.
  - **Ablation (optional if budget permits):** `--ffn-type reglu2 --d-ff 2048` isolates gating from activation choice (`ReLU²` vs `SiLU`).

- **Stopping conditions and target-checkpoint saving:**
  - Train to exact update `18,310` (`2,999,910,400` tokens), saving `final_l3_mix.pt` (plus periodic `latest.pt` every `1,000` updates, `mix_start.pt`, and `stage1_end.pt`). Stop immediately on non-finite loss/gradients or OOM and record failed pilots honestly in the ledger.

- **Final evaluation / untouched test plan:**
  - Exact frozen CE check: `python scripts/evaluate_loss.py --checkpoint runs/track_a_swiglu_d2048/final_l3_mix.pt --batch-size 20 --out benchmark/output/track_a_swiglu_d2048_validation_check.json`
  - Full 4-task zero-shot benchmarks (no `--limit`): `python scripts/evaluate.py --checkpoint runs/track_a_swiglu_d2048/final_l3_mix.pt --data-dir baselines/validation --batch-size 8 --out benchmark/output/track_a_swiglu_d2048_evaluation.json`
  - Curve, log-integrity, VRAM/throughput, and Δ-CE analysis: `python evaluate/confronta_swiglu.py --control runs/<control_dir> --runs runs/<control_dir> runs/track_a_swiglu_d2048` and `python loss_plots.py runs/track_a_swiglu_d2048`.

- **Exact launch commands (for the GPU machine):**
  ```bash
  # 1. Verify prepared data on CPU before GPU launch
  python train.py --data-dir data/ultrafineweb_3b --validate-data-only

  # 2. Matched control (if not already run on the same reconstructed data/ultrafineweb_3b)
  GPU_ID=0 OUT_DIR=runs/track_a_control_relu2 bash scripts/train.sh --ffn-type relu2 --d-ff 3072

  # 3. Experiment 1: Iso-Parameter SwiGLU FFN (d_ff=2048)
  GPU_ID=0 OUT_DIR=runs/track_a_swiglu_d2048 bash scripts/train.sh --ffn-type swiglu --d-ff 2048

  # 4. Optional mechanism ablation: Iso-Parameter ReGLU^2 FFN (d_ff=2048)
  GPU_ID=0 OUT_DIR=runs/track_a_reglu2_d2048 bash scripts/train.sh --ffn-type reglu2 --d-ff 2048
  ```

- **Primary references and code revisions:**
  - Shazeer (2020), *GLU Variants Improve Transformer* (arXiv:2002.05202).
  - So et al. (2021), *Primer: Searching for Efficient Transformers for Language Modeling* (arXiv:2109.08668 — `ReLU²`).
  - Jordan et al. (2024) / Liu et al. (2025, Moonlight, arXiv:2502.16982) for `MuonAdamW`.
  - Base repository: `spindro/miniple-challenge` v1.0.2 (record exact commit hash and `git diff` patch before launch).

- **Known risks or uncertainties:**
  - Single seed (`1337`) yields a preliminary observation unless budget allows additional seeds (`1338`, `1339`).
  - Public `128 × 2048` validation set is a development set; label claims accordingly until instructor held-out evaluation is available.
  - Extra elementwise ops (`SiLU` + multiply) and an extra linear launch per layer may slightly reduce `tokens/s` vs `ReLU2MLP`; report wall time alongside quality.
  - If running on a 16 GB GPU (e.g., RTX 5070 Ti instead of 24 GB RTX 3090), verify VRAM in a short pilot first and match `--grad-checkpointing` / `--ce-chunk-size` identically between control and candidate if needed.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| `pilot_5070ti` (`relu2`, `d_ff=3072`, reference) | Reconstructed-corpus scratch baseline (RTX 5070 Ti; pending matched L4 control) | 1337 | 2,999,910,400 | — | Frozen CE `3.008891` (reconstructed-corpus reference; historical 3B ref `3.008161`) | Reference CE for Δ (run matched L4 control if needed) |
| `pilot_swiglu` (`swiglu`, `d_ff=2048`) | Bounded 200-step pilot (Modal L4) | 1337 | 32,768,000 | — | Completed cleanly: peak VRAM `19.26 GiB`, final val CE `5.7157` (ppl `303.60`), ~41.5k tok/s sampled / ~37.1k tok/s full softmax | Proceeded to full 3B run |
| `track_a_swiglu_d2048` (`swiglu`, `d_ff=2048`) | Exp 1: Iso-parameter SwiGLU FFN (0 param delta, Modal L4; ckpt SHA256 `a3ec2ac89bae6d7964766c8312923e6d8100d44b9de2a80c808028d4cd9dffe9`) | 1337 | 2,999,910,400 | 21.66 | Peak VRAM `19.26 GiB`; verified frozen CE `3.013540` (ppl `20.36`, Colab L4 `evaluate_loss.py --batch-size 20`); 4-task zero-shot (Colab L4, `limit=null`): HellaSwag `acc_norm` `32.51% ± 0.47%` (`acc` `29.66%`), PIQA `acc` `63.22% ± 1.13%` (`acc_norm` `62.35%`), ARC-Easy `acc` `53.16% ± 1.02%` (`acc_norm` `47.22%`), ARC-Challenge `acc_norm` `25.26% ± 1.27%` (`acc` `22.87%`) | Negative/inconclusive vs `pilot_5070ti` (`3.008891`, Δ `+0.00465`, within ±0.01) and historical 3B ref (`3.008161`, Δ `+0.00538`); do not adopt SwiGLU |
| `reglu2` ablation (`reglu2`, `d_ff=2048`) | Optional: Gating vs SiLU ablation | 1337 | 2,999,910,400 | — | Skipped / optional | Not run given negative/inconclusive SwiGLU result |
