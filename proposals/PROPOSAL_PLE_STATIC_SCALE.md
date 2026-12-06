# Track A experiment proposal — Scale MiniPLE's static PLE branch

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Complete 3-point PLE static-scale dose-response (`none`, `ple_dim`, `d_model`).
- **Research question** — Can scaling the FP32 static PLE lookup by √`d_model` (`α=√640≈25.30`) or √`ple_dim` (`α=√64=8.0`) before casting reduce final frozen CE relative to the unscaled PLE model (`none`, `α=1.0`)?
- **Hypothesis and mechanism** — At initialization, the static lookup (`std=0.02`, `RMS=0.020`) and `contextual` projection (`RMS=0.506`) differ by `25.3:1` (~4.7 bits), causing BF16 right-shift truncation when added in `_build_ple`. `d_model` (`α=√640`) eliminates step-0 amplitude mismatch, while `ple_dim` (`α=√64=8.0`, `RMS(s_0)=0.160`) tests an intermediate scaling dose designed to fix BF16 truncation while reducing cooldown overfitting between undecayed `ple_embedding` (`wd=0.0`) and Muon-decayed `ple_context_proj` (`wd=0.1`). Effective AdamW step ratios and trained branch RMS on final checkpoints remain unmeasured.
- **Metric and falsification** — Compare `d_model` and `ple_dim` versus `none` (`track_a_ple_scale_none`: `3.009510323405266`) and `horizon_lr_control` (`3.0081390477716923`) at 2,999,910,400 actual exposures with the same frozen evaluator. Δ ≤ −0.010 nats with stable gradients and improved static/context RMS balance supports the hypothesis. Δ ≥ +0.010 or persistent instability counts against it.
- **Control and treatment** — `track_a_ple_scale_none` (`ple_scale_none`) is the family control (`α=1.0`). `ablation_a2_ple_scale_ple_dim` tests `--ple-static-scale ple_dim` (`α=8.0`). `track_a_ple_scale_d_model` (`ple_scale_d_model`) tests `--ple-static-scale d_model` (`α=√640`). At full budget all arms share the H100 class, planned seed `1337`, `/vol/data/ultrafineweb_3b`, mixture, FFN, optimizer, and linear WSD. `track_a_ple_scale_d_model` replayed training after three interruptions.
- **Parameters / expected VRAM** — **146,496,016** total, trainable, and deployed (**87,736,320** Muon, **58,759,696** AdamW), zero auxiliary heads, **108,748,432** active-per-token scalars. All three full runs (`none`, `ple_dim`, `d_model`) logged **19.29 GiB** peak allocated VRAM (`ablation_a2_ple_scale_ple_dim` final throughput **425,758.73** tok/s, **474,288.56** tok/s at step 12,810). Peak reserved VRAM remains **Missing**.
- **Starts and data** — Seed `1337` from random weights in all five recorded runs (`0` logged replays in `pilot_ple_scale_none`, `pilot_ple_scale_d_model`, `track_a_ple_scale_none`, and `ablation_a2_ple_scale_ple_dim`); `track_a_ple_scale_d_model` resumed `latest.pt` three times (steps `9,000`, `10,000`, `10,000`, ≥ `268,697,600` replayed). All three full runs match `/vol/data/ultrafineweb_3b` (`fp=2d5d8beb...`, `metadata.json` SHA256 `72b2c7cd...`).
- **Budget and schedule** — Full arms use the common 18,310-update plan (`2,999,910,400` targets). Recorded 200-update pilots (`pilot_ple_scale_none`, `pilot_ple_scale_d_model`) completed `32,768,000` targets. The older 1,500-update pilot plans remain **Deferred / Superseded**.
- **GPU allocation and cost** — **NVIDIA H100 80GB HBM3** (`2.41558` h control, `2.18410` h `ple_dim`, `≥ 2.27124` h `d_model`). Approved course allocation, GPU UUIDs, and billed USD remain **Missing**.
- **Pilot, correctness and ablation** — The 200-update candidate's trainer CE was `5.5953168869018555` vs `5.652327239513397` for control. [PLE tests](../tests/test_ple_static_scale.py) passed for legacy parity, parameter count, initialization variance balance, BF16 sensitivity, checkpoint guards, and launcher wiring. Full `ablation_a2_ple_scale_ple_dim` (`α=8.0`) completed the 3-point scaling dose ablation without running a separate pilot.
- **Stopping and saving** — Save exact-budget final `final_l3_mix.pt` at update 18,310. Preserve interrupted segments and count replay.
- **Final evaluation and held-out plan** — `track_a_ple_scale_none`, `ablation_a2_ple_scale_ple_dim`, and `track_a_ple_scale_d_model` all have reloaded frozen CE (`--batch-size 20`), position-bucket CE, and unlimited zero-shot four-task suites in `evaluate/output/`. Instructor-held-out evaluation and trained static/context RMS inspection on the `.pt` checkpoints remain pending.
- **Primary code revisions** — Implementation `39c762ec14ddf901676d3d6f595de5e396eea41d` on base `b91efce5c10ee4cc61797ab78c853934f743faf0`; earlier evals `26c66952bf37dcd1df038e6ed1a22574419df606`; `ablation_a2_ple_scale_ple_dim` evals landed in `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe`. Exact run/resume commits are **Missing locally**.
- **Risks and decision** — Complete 3-point dose-response (`--batch-size 20` frozen CE):
  - `none` (`α=1.0`, `track_a_ple_scale_none`): **3.009510323405266**
  - `ple_dim` (`α=8.0`, `ablation_a2_ple_scale_ple_dim`, `0` logged replays, `2.18410` h, `s12750=3.180801`): **2.9993264749646187** (Δ **−0.010184** vs `ple_scale_none`; Δ **−0.008813** vs `horizon_lr_control`, `Avg4=44.229%`, cooldown drop `−0.181475` vs `d_model`'s smaller retention) → `risultato inconclusivo` vs `horizon_lr_control` (clears `≤ −0.010` vs `ple_scale_none` with exact exposure).
  - `d_model` (`α=25.30`, `track_a_ple_scale_d_model`): **2.9959704875946045** (Δ **−0.013540** vs `ple_scale_none`, with ≥ `268,697,600` replayed targets → `≥ 3,268,608,000` exposures, `Avg4=44.226%`) → `risultato inconclusivo · replayed candidate`.
  A clean zero-replay repeat of `d_model` would be needed if pursuing `α=25.30` for causal claims.

## Training commands

Exact historic argv and per-attempt patches are **Missing locally**. The Modal commands below match [modal_run.py](../modal_run.py) at HEAD `8d656ee`:

```bash
modal run modal_run.py --action prepare --pilot
modal run --detach modal_run.py --action train --pilot --gpu H100 --run-name pilot_ple_scale_none --ple-static-scale none
modal run --detach modal_run.py --action train --pilot --gpu H100 --run-name pilot_ple_scale_d_model --ple-static-scale d_model

modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --run-name track_a_ple_scale_none --ple-static-scale none --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name ablation_a2_ple_scale_ple_dim --ple-static-scale ple_dim --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name track_a_ple_scale_d_model --ple-static-scale d_model --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 --run-name ablation_a2_ple_scale_ple_dim
```

## Experiment ledger

Raw `runs/pilot_ple_scale_*/`, `runs/track_a_ple_scale_*/`, and `runs/ablation_a2_ple_scale_ple_dim/` directories are **Missing locally** (retained on Modal `/vol/runs/`). Fields for the first four runs come from the `8a079d4` audit; CE, position buckets, benchmarks, and SHA256s come directly from `../evaluate/output/*.json`.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `pilot_ple_scale_none` | No PLE scale (`α=1.0`), 200-update control | 1337 | 32,768,000 | 32,768,000 | H100 80GB HBM3 / 0.46723 | 19.29 / 424844.46 | 5.652327239513397 (trainer only) | `risultato inconclusivo · control`. |
| `pilot_ple_scale_d_model` | √640 PLE scale, 200-update pilot | 1337 | 32,768,000 | 32,768,000 | H100 80GB HBM3 / 0.18057 | 19.30 / 424330.35 | 5.5953168869018555 (trainer only) | `miglioramento · exploratory pilot`. |
| `track_a_ple_scale_none` | No PLE scale (`α=1.0`), full 3B control | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 2.41558 | 19.29 / 418650.60 | [3.009510323405266](../evaluate/output/track_a_ple_scale_none_validation_check.json) (`bs=20`) | `risultato inconclusivo · control`. |
| `ablation_a2_ple_scale_ple_dim` | √64 PLE scale (`α=8.0`), full 3B ablation | 1337 | 2,999,910,400 | 2,999,910,400 (0 replays) | H100 80GB HBM3 / 2.18410 | 19.29 / 425758.73 | [2.9993264749646187](../evaluate/output/ablation_a2_ple_scale_ple_dim_validation.json) (`bs=20`) | `risultato inconclusivo` vs `horizon_lr_control` (−0.010184 vs `ple_scale_none`, exact exposure). |
| `track_a_ple_scale_d_model` | √640 PLE scale (`α=25.30`), full 3B | 1337 | 2,999,910,400 | ≥ 3,268,608,000 | H100 80GB HBM3 / ≥ 2.27124 | 19.29 / 429858.86 | [2.9959704875946045](../evaluate/output/track_a_ple_scale_d_model_validation_check.json) (`bs=20`) | `risultato inconclusivo · replayed candidate`. Repeat without replay if pursuing. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Position buckets & Zero-shot evidence |
|---|---|---|---|---|
| `pilot_ple_scale_none` | `/vol/data/pilot_32m` | Scratch, zero inherited, no logged resume. | `8c66d8e995c41e05133a5c6f1b11cd7b19e23bac4d7e71c8e07e659810c5b817` | Missing locally |
| `pilot_ple_scale_d_model` | `/vol/data/pilot_32m` | Scratch, zero inherited, no logged resume. | `da4c84be458908666b9a3c2f9610c7cd55467a617fb43cffdeeedc0e25bc7f75` | Missing locally |
| `track_a_ple_scale_none` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `f5c36abad36cb0d80077621b4fa1f757c19b524b2ed8833aafcdbffb07ed18e2` | [Position](../evaluate/output/track_a_ple_scale_none_position_bucket_ce.json) · [Four tasks](../evaluate/output/track_a_ple_scale_none_evaluation.json) |
| `ablation_a2_ple_scale_ple_dim` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume (`step=0→18,310`). | `cd78cd950536356e6bd4b0a770f175416d4b7be9fca7a36ea968ea0db8200db9` | [Position](../evaluate/output/ablation_a2_ple_scale_ple_dim_position.json) · [Four tasks](../evaluate/output/ablation_a2_ple_scale_ple_dim_benchmarks.json) |
| `track_a_ple_scale_d_model` | `/vol/data/ultrafineweb_3b` | Scratch then `latest.pt` at 9,000, 10,000, 10,000 (≥ 268,697,600 replayed). Resume SHAs Missing locally. | `e35290cb00ab0bc3bf92813091ebd143d74a0f7ad424a880777c92c82c9369a5` | [Position](../evaluate/output/track_a_ple_scale_d_model_position_bucket_ce.json) · [Four tasks](../evaluate/output/track_a_ple_scale_d_model_evaluation.json) |

### Interrupted segments for `track_a_ple_scale_d_model`

| Start after update | Resume inherited targets | Last logged update | Logged duration (s) | Replay into next segment from logged updates |
|---:|---:|---:|---:|---:|
| 0 | 0 | 9,780 | 3558.220 | ≥ 127,795,200 |
| 9,000 | 1,474,560,000 | 10,430 | 764.123 | ≥ 70,451,200 |
| 10,000 | 1,638,400,000 | 10,430 | 397.754 | ≥ 70,451,200 |
| 10,000 | 1,638,400,000 | 18,310 | 3456.369 | None after completion |

### Planned or deferred runs

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `pilot_ple_scale_ple_dim` | Partial √64 PLE dose (200-step pilot) | 1337 | 32,768,000 | Skipped (went directly to full 3B `ablation_a2_ple_scale_ple_dim`). |
| `ple_static_pilot_none` | Earlier 1,500-step PLE control | 1337 | 245,760,000 | Superseded by 200-step pilot & full runs. |
| `ple_static_pilot_d_model` | Earlier 1,500-step full-scale PLE pilot | 1337 | 245,760,000 | Superseded by 200-step pilot & full runs. |
| `ple_static_pilot_ple_dim` | Earlier 1,500-step partial-scale PLE pilot | 1337 | 245,760,000 | Deferred / Superseded by full `ablation_a2_ple_scale_ple_dim`. |
