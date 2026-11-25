# Experiment proposal

- Team / authors: Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213 ), Francesco Giammaria (2108040)
- Primary track: A

- One-sentence research question: Does changing only the final learning-rate decay, in the cooldown phase, lower the validation loss (CE)?

- Hypothesis and mechanism: In the baseline, the learning rate starts decreasing linearly only in the last 5,493 updates (the cooldown phase, the last 30% of the training). Our idea is to modify the learning rate in this final phase to lower the validation cross entropy. Let `frac = (step − 12.817) / (5.493 − 1)`:
  - control: `1 − frac`
  - H1 - Cosine: `0.5 · (1 + cos(π · frac))` lowers the CE
  - H2 - Sqrt: `1 − √frac` lowers the CE

- Primary metric and exact success criterion: We measure final cross-entropy loss (in nats). The possible cases are:
  - CE(candidate) - CE(control) ≤ −0.01: hypothesis supported
  - −0.01 < CE(candidate) - CE(control) < +0.01: not distinguishable from noise
  - CE(candidate) - CE(control) ≥ +0.01: hypothesis NOT supported. our candidate is worse than the original baseline (control)

- Control and treatment (what changes, what is held fixed):
    - Control Model: is the unchanged baseline trained using `scripts/train.sh`
    - Treatments: we only changed the learning-rate decay curve during cooldown via `--decay-shape cosine` and `--decay-shape sqrt`.

- Parameters: total / trainable / active / auxiliary; expected peak VRAM = 146,496,016 / 146,496,016 / unchanged vs control / none; 

- Starting seed or checkpoint SHA256 and inherited training budget: Starts from random initialization with seed 1337.  Both treatments start from the control's `stage1_end.pt` checkpoint and train only the remaining 5,493 updates (30% of the total run). The first 70% is therefore shared with the control and is not retrained. Inherited budget: 2,099,937,280 tokens (same as control)

- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure: Dataset built with the course's `prepare_data.py`. Uses the `baselines/validation/tokenizer.json` and a fixed validation set of 5,000,001 tokens

- Training token budget, evaluation grid, learning-rate schedule: Total budget is 2,999,910,400 predicted tokens. Mixture schedule unchanged from the baseline

- GPU model/allocation, estimated per-run and total GPU-hours: NVIDIA RTX 5070 Ti, 16 GB VRAM, Windows with WSL2

- Pilot, correctness check, and ablation:
    - Pilot: a replica of the control cooldown checks that resuming reproduces the control curve and estimates run-to-run noise.
    - Correctness Check: `tests/test_decay_shape.py` shows that the `linear` option is bit-identical to the original `wsd_lr` for all 18,310 updates, that all shapes equal 1.0 at update 12,817, reach 0 at the last update, and decrease monotonically. We also compare the LR recorded in `metrics.jsonl` at 25/50/75% of the cooldown with the formula and check that each branch log records its `decay_shape` and resume checkpoint.
    - Ablation: the main modification is the cosine cooldown (H1); the 1−√ cooldown (H2) varies the shape profile while keeping the same endpoints.

- Stopping conditions and target-checkpoint saving: Every run trains to exactly update 18,310; there is no target-based early stopping in Track A.

- Final evaluation / untouched test plan: At each final checkpoint we run `scripts/evaluate_loss.py` and the full four-task `scripts/evaluate.py` (no `--limit`). Benchmark differences are reported with their standard errors (about 1 point), so they will rarely discriminate between runs.

- Primary references and code revisions: 
- Known risks or uncertainties:

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control | | | | | | |
| candidate | | | | | | |
| ablation | | | | | | |
