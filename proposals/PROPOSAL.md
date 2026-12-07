# MiniPLE Track A master proposal and experiment index

**Provisional leading candidates for main modification (`modifica principale`)** — Two new Modal H100 runs have surpassed the previous provisional pick (`horizon_lr_x4`, CE `2.9946908336132765`):

1. **`ablation_a3_mha_kv8`** (**#1 overall frozen CE**, Full MHA `--n-kv-heads 8`, `155,343,376` params = `+6.04%`, strictly inside the `131,846,415–161,145,617` ±10% band): frozen CE **2.9841707572340965** (PPL `19.770101223678694`) vs `horizon_lr_control` [3.008138969540596](../evaluate/recheck/horizon_lr_control_bs20_validation.json), a **−0.023968**-nat improvement (`Avg4 = 44.687%` vs `44.485%` control). [MHA proposal](PROPOSAL_MHA_KV8.md)
2. **`horizon_lr_adamw_x4`** (**#1 exact iso-parameter CE**, 4× AdamW peak `2.4e-3` / 1× Muon `8e-4`, `146,496,016` params): frozen CE **2.9891551434993744** (PPL `19.868889038470265`) vs `horizon_lr_control` [3.008138969540596](../evaluate/recheck/horizon_lr_control_bs20_validation.json), a **−0.018984**-nat improvement (`Avg4 = 44.043%`), backed by the complete 5-arm LR factorial/ablation (`control`, `adamw_x4`, `x4`, `muon_x4`, `a1_muon_2x`). [AdamW proposal](PROPOSAL_ADAM.md) · [Horizon LR proposal](PROPOSAL_HORIZON_LR.md)

Both candidates record `step=18,310`, `training_tokens=2,999,910,400`, `seed=1337`, and `0` logged replays on `NVIDIA H100 80GB HBM3` (verified from teammates' Modal run logs recovered into `origin/main` commits `d5d5b0d` and `420c734`). The local workspace now contains the A1–A4 runs and the trainer logs for the two 200-step pilots and the seven Horizon control, joint LR, Muon and pilot runs. AdamW-only raw artifacts, team lock-in of one main modification, and the course RTX 3090 decision remain pending. The control and both candidates now have standalone evaluation at batch 20.

Final CE across tried candidates served as **exploratory screening (`screening esplorativo`)**. Choosing a winner solely by ranking those scores is exploratory, especially across different corpora, evaluator batch sizes, parameter counts, and training hardware. A strong conclusion requires comparing the winner with a matched control on the same corpus bytes and order, seed, and protocol. The public development set was used for screening; reserve the instructor-held-out split for confirmation if supplied.

## Team and common protocol

- **Team / authors** — Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213), Francesco Giammaria (2108040).
- **Primary track** — A, equal-token quality from random initialization. The historical 3B result **3.0081611946225166** used different training slices and serves as reference context.
- **Research question** — Does a single architecture, optimizer, loss, or schedule change improve MiniPLE's frozen next-token CE at the exact 3B token budget (`2,999,910,400` targets)?
- **Hypothesis and mechanism** — Each candidate family isolates one single-factor hypothesis: (a) `ablation_a3_mha_kv8` removes the 4:1 GQA `kv_width=128` bottleneck across all 18 layers (`n_kv_heads: 2 → 8`); (b) `horizon_lr_adamw_x4` accelerates undecayed AdamW embedding/PLE/norm/sink learning (`6e-4 → 2.4e-3`) while avoiding 4× Muon weight-decay overshoot; (c) `ablation_a4_ple_pre_norm` fixes `PLEInjection` step-0 noise, GELU saturation, and scale-invariant `out_proj` decay; (d) `ple_static_scale` addresses BF16 static-PLE truncation; and (e) `partial_rope50`, `full_softmax`, `swiglu_d2048`, and `cooldown_*` probe attention, loss, FFN, and decay shapes.
- **Primary metric and success criterion** — Full-vocabulary ordinary next-token CE over the first `128 × 2,048` frozen targets (`262,144`) using `scripts/evaluate_loss.py` with matched settings. Require the exact `2,999,910,400` exposures, a matched control, stable gradients, and candidate-minus-control ΔCE ≤ −0.010 nats for a practical improvement. Seed variability remains unmeasured (single seed `1337`).
- **Controls** — Preserve reconstructed training bytes/order, vocabulary `32,768`, context `2,048`, causal targets, optimizer coefficients, mixture, validation and benchmark examples, and seed. Within each family change the stated factor only, with family-specific hardware/parameter caveats noted below. Scratch starts have no inherited weights or tokens; cooldown branches reuse a scratch stem (`12,817` updates).
- **Parameters and expected memory** — All `146,496,016`-parameter variants store and deploy `146,496,016` unique parameters (`87,736,320` Muon / `58,759,696` AdamW, tied embedding/head counted once, entire PLE lookup included, `0` auxiliary heads, `108,748,432` active-per-token scalars under dense + 1 static PLE row). `ablation_a3_mha_kv8` (`--n-kv-heads 8`) uses **155,343,376** unique total/trainable/deployed parameters (`+8,847,360` = `+6.04%`, strictly inside the `131,846,415–161,145,617` ±10% band; **96,583,680** Muon in 7 buckets / **58,759,696** AdamW; `0` auxiliary heads; `117,595,792` active-per-token scalars). Logged memory peaks measure allocated GiB; peak reserved VRAM values are **Missing locally**. [Model](../model.py) · [Parameter band and accounting](../docs/PROTOCOL.md)
- **Full token budget, schedule and stopping** — `20` sequences × `4` microbatches × `2,048` targets = `163,840`/update. Stop at `18,310` completed updates (`2,999,910,400` targets), save `final_l3_mix.pt`, and keep all segment logs. Baseline warmup is `62` updates (`10M` requested tokens), stable LR until update `12,817`, then `5,493` decay updates. Default AdamW/Muon peaks are `0.0006`/`0.0008`; default objective uses PR360 before cooldown and full softmax during cooldown. Evaluate every `250` updates (`40,960,000` targets) and at final.
- **Hardware, cost and allocation** — Course protocol specifies one allocated RTX 3090. Measured local/Modal evidence includes H100, L4, an RTX 5070 Ti setup, and 5 GPU cost-benchmark pilots in [gpu_bench_cost_summary.json](../runs/gpu_bench_cost_summary.json). Approved course budget and RTX 3090 hardware waivers/confirmations are **Missing locally**. Logged GPU-hours use one GPU times trainer `start`-to-`complete` seconds divided by `3,600`; setup before `start`, billing, offline prep, eval jobs, and missing attempt tails require separate accounting.
- **Pilot, correctness and ablation** — At audit checkout `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe`, `scripts/verify_artifacts.py --checkpoints none` PASSED (`baselines/validation/manifest.json`, 3 files). At earlier checkout `6b97ea6`, CPU preflight passed `check_starter.py` and all 69 unit tests. New unit tests [test_n_kv_heads.py](../tests/test_n_kv_heads.py) and [test_ple_pre_norm.py](../tests/test_ple_pre_norm.py) landed in `8d656ee`; full Linux/CUDA execution of `check_starter.py` and `unittest` at `8d656ee` is pending on this Windows host (system Python lacks `torch`/`huggingface_hub`, WSL `.venv-wsl` lacks `numpy`/`torch` and `debug.sh` check failed on WSL path/shell).
- **Final evaluation** — Use matched CUDA BF16, FlashAttention, and Liger with the same `--batch-size 20`. Report final CE, full loss curves, position-bucket CE, and unlimited zero-shot HellaSwag, PIQA, ARC-Easy, and ARC-Challenge, retaining both raw and normalized metrics. Use the instructor-held-out split if supplied. Remaining evidence gaps are tracked in [TODO_REPORT.md](../TODO_REPORT.md).
- **Primary references and risks** — [Track A brief](../docs/TRACKS.md#a-lower-loss-at-the-same-token-budget) · [Protocol](../docs/PROTOCOL.md) · [Deliverables](../docs/DELIVERABLES.md) · [Course handout](../assignment/project_assigment.pdf) · [Technical guide](../Experiments.md) · [Execution guide](../EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md). Screening on the public split, a single seed, the A3 pilot's unlogged first-attempt tail, replay in `d_model`/`muon_x4`, and RTX 3090 vs H100/L4/5070 Ti hardware differences limit causal claims.

## Data provenance

The supplied preparation defaults pin English Ultra-FineWeb L2 to `openbmb/Ultra-FineWeb@02c85641e3d19a854be2e09139c25adaa9518063` (split `en`) and English Ultra-FineWeb-L3 QA and Multi-Style Synthetic to `openbmb/Ultra-FineWeb-L3@bc3b1ba986fcaef6871b9790a413b16267c2de0f` (split `train`). Cross-source and benchmark exact/near-duplicate leakage checks are **Missing locally**. The intended full curriculum begins with L2 only, switches at `1,499,955,200` targets to `75/12.5/12.5%` L2/QA/style, then at `2,099,937,280` targets to `50/25/25%`. [Preparation source](../prepare_data.py)

| Corpus and use | Recorded `data_fingerprint` | Prepared `metadata.json` file SHA256 |
|---|---|---|
| `data/ultrafineweb_3b`, local prepared copy | `4fe744660bcb81e8f1f73cfd9bb08df1dd7bcd91b21e72e599bd6847177ffc30` | `d7b59a11f3b6755bdf9fb6cd882a4614de0060583c35f30ee5528c7959a68107` (local copy) |
| `/vol/data/ultrafineweb_3b`, Modal full runs | `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3` | `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a` (recovered from Modal `miniple-storage`) |
| `/vol/data/pilot_32m`, observed 200-step pilots | `ab06ee4589f5f8bd15f5ecf83150a901eb2e764cce49d22c48c90927321ff8a` | `c8f581d997e837f51cfe88c8f1efb79cdd8c0e630d7614b68669652b1f9cd197` (recovered from Modal `miniple-storage`) |
| `/vol/data/horizon_lr_1500`, four measured Horizon pilots | `0adf6e6a0e8716fab8a53c9afb8223aaaf94a6a80803cd501e3df60b13917f1b` (logged) | Pending |

The [frozen reference](../baselines/validation/manifest.json) was verified directly (`PASS` via `scripts/verify_artifacts.py --checkpoints none`):

| Bundled asset | SHA256 |
|---|---|
| `baselines/validation/metadata.json` | `5d1f25d2b20cf5a19b46e688ab3bee26ada94eefbba0dd62b30aa330a7c41aae` |
| `baselines/validation/tokenizer.json` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| `baselines/validation/val_l2.bin` | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |

## Families, controls and decisions

| Family | Control | Candidate and ablation | Decision |
|---|---|---|---|
| [Full MHA (`n_kv_heads=8`)](PROPOSAL_MHA_KV8.md) | `horizon_lr_control` (`n_kv_heads=2`, `146.5M`), H100 | `pilot_200_a3_mha_kv8` & `ablation_a3_mha_kv8` (`155.3M`, `+6.04%`, `2.07546` h, `0` replays); optional iso-param `d_ff=3456` / `kv=4` | **#1 overall CE (`2.984171`, Δ `−0.023968`, `Avg4=44.687%`)**. Candidate for `modifica principale` pending team choice between parameter-increase vs iso-param (`adamw_x4`). |
| [AdamW 4× peak](PROPOSAL_ADAM.md) | `horizon_lr_control` (`1×` / `1×`), H100 | `horizon_lr_adamw_x4` (`4×` AdamW / `1×` Muon, `146.5M`, `2.08744` h, `0` replays) | **#1 iso-parameter CE (`2.989155`, Δ `−0.018984`)**; beats control at all 74 points. Candidate for `modifica principale`. |
| [Horizon LR & Muon ablation](PROPOSAL_HORIZON_LR.md) | `horizon_lr_control`, H100, exact exposure | `horizon_lr_x4`, `horizon_lr_muon_x4` (replayed), `ablation_a1_muon_2x` (`2×` Muon, `1.97818` h, `0` replays) | `2×` Muon (`3.002951`, Δ `−0.005188`) inconclusive; `4×` Muon (`3.019188`) falsified. Keep `muon_lr=8e-4`. |
| [PLE Pre-Norm](PROPOSAL_PLE_PRE_NORM.md) | `horizon_lr_control` (post-`out_norm`), H100 | `pilot_200_a4_ple_pre_norm` & `ablation_a4_ple_pre_norm` (`--ple-pre-norm`, `146.5M`, `2.01614` h, `0` replays) | **Clears `≤ −0.010` (`2.998089`, Δ `−0.010050`)** at exact `Δ=0` params. Pilot CE at step 0 and per-layer RMS for both runs are recorded in the family proposal. |
| [PLE static scale](PROPOSAL_PLE_STATIC_SCALE.md) | `track_a_ple_scale_none` (`α=1.0`), H100 | `ablation_a2_ple_scale_ple_dim` (`α=8.0`, `2.18410` h, `0` replays), `track_a_ple_scale_d_model` (`α=25.3`, replayed), 200-step pilots | Complete 3-point dose-response: `ple_dim` `2.999326` (Δ `−0.010184` vs `ple_scale_none` / `−0.008813` vs `horizon_lr_control`); `d_model` `2.995970` with replay caveat. |
| [Partial global RoPE](PROPOSAL_PARTIAL_ROPE.md) | Planned `track_a_control_l4` (NoPE). H100 NoPE exploratory | `pilot_partial_rope50`, `track_a_partial_rope50`, planned `track_a_rope100` | Small numerical gain (`3.002614`, Δ `−0.006897` vs H100 NoPE) with unmatched L4/H100 control. |
| [Cooldown shape](PROPOSAL-cosine-sqrt.md) | Planned same-root linear replay; `pilot_5070ti` exploratory | `cooldown_cosine` and `cooldown_sqrt` | `cooldown_sqrt` (`3.007676`, `−0.001209`) & `cooldown_cosine` (`3.013065`, `+0.004181`) exploratory; root SHA & linear replay missing. |
| [Full softmax](PROPOSAL_FULL_SOFTMAX.md) | `track_a_control`, PR360 before cooldown | `track_a_full_softmax` | Falsified/inconclusive (`3.012207` vs `3.009955`, Δ `+0.002252`). Retain `pr360`. |
| [Iso-parameter FFN](PROPOSAL_SWIGLU.md) | Planned `track_a_control_l4`. H100/RTX exploratory | `track_a_swiglu_d2048` (`3.013540`), deferred `track_a_reglu2_d2048` | Falsified/inconclusive (`+0.003586` vs `track_a_control`, `Avg4=43.537%`). Defer ReGLU². |
| Local attention window | Window `256` | Window `512` coded in `29504a1` | Dropped (doubles local attention FLOPs; no run artifacts found). |

## Final artifacts and reproduction

| Mandatory item | `ablation_a3_mha_kv8` (#1 overall) | `horizon_lr_adamw_x4` (#1 iso-parameter) |
|---|---|---|
| Exact-budget `2,999,910,400` checkpoint + SHA256 | `step=18310`, `fba59f92b2b7253afd2bcf75457b4c601aba77eef56b52713e62800279fc7563` (matches local checkpoint) | `step=18310`, `c223849c0d1862b7b9d4e6b0ba1e15b64e1a4482c8c1ba0d9141497bed6ab793` (archived evaluator hash; checkpoint pending locally) |
| Load and frozen evaluation (`bs=20`, BF16/Flash/Liger) | [Validation JSON](../evaluate/output/ablation_a3_mha_kv8_validation.json) (**2.9841707572340965**) | [Validation JSON](../evaluate/output/horizon_lr_adamw_x4_validation.json) (**2.9891551434993744**) |
| Unlimited zero-shot suite (`limit=null`, `trunc=0`) | [Benchmarks JSON](../evaluate/output/ablation_a3_mha_kv8_benchmarks.json) (`Avg4 = 44.687%`) | [Benchmarks JSON](../evaluate/output/horizon_lr_adamw_x4_benchmarks.json) (`Avg4 = 44.043%`) |
| Position-bucket diagnostic | [Position JSON](../evaluate/output/ablation_a3_mha_kv8_position.json) (`256-2047_agg = 2.955625`) | [Position JSON](../evaluate/output/horizon_lr_adamw_x4_position.json) (`256-2047_agg = 2.959206`) |
| Curves (`metrics.jsonl` & plots) | All 74 validation points in [comparison.csv](../evaluate/output/comparison.csv) & [comparison.png](../evaluate/output/comparison.png); raw `metrics.jsonl` summarized by teammate (not committed) | All 74 validation points in [comparison.csv](../evaluate/output/comparison.csv) & [comparison.png](../evaluate/output/comparison.png); raw `metrics.jsonl` summarized by teammate (not committed) |
| Parameter, cost & correctness | `155,343,376` params verified by [test_n_kv_heads.py](../tests/test_n_kv_heads.py); H100 `2.07546` GPU-h, `21.00 GiB`, `389,704.99` final / `442,907.95` S1 tok/s, `0` replays | `146,496,016` params verified by [test_peak_lr.py](../tests/test_peak_lr.py); H100 `2.08744` GPU-h, `19.29 GiB`, `430,376.85` final tok/s, `0` replays |
| Matched control & ablation | [Horizon control at batch 20](../evaluate/recheck/horizon_lr_control_bs20_validation.json); iso-param `d_ff=3456` / `kv=4` optional | [Horizon control at batch 20](../evaluate/recheck/horizon_lr_control_bs20_validation.json); complete 2×2+A1 LR factorial (`control`, `adamw_x4`, `x4`, `muon_x4`, `a1_muon_2x`) |
| Held-out / course RTX 3090 | Held-out split & RTX 3090 disposition **Missing locally** | Held-out split & RTX 3090 disposition **Missing locally** |

Once the selected checkpoint(s) are pulled from Modal (`modal volume get miniple-storage runs/<RUN>/final_l3_mix.pt runs/<RUN>/`), reproduce frozen evaluation (`--batch-size 20`), benchmarks, and fixed-prompt generation with:

```bash
mkdir -p evaluate/recheck
for run in horizon_lr_control horizon_lr_adamw_x4 ablation_a3_mha_kv8 ablation_a4_ple_pre_norm; do
  checkpoint="runs/$run/final_l3_mix.pt"
  sha256sum "$checkpoint"
  python scripts/evaluate_loss.py --checkpoint "$checkpoint" --data-dir baselines/validation \
    --device cuda --dtype bf16 --batch-size 20 --out "evaluate/recheck/${run}_validation.json"
  python evaluate/position_bucket_ce.py --checkpoint "$checkpoint" --data-dir baselines/validation \
    --device cuda --dtype bf16 --batch-size 20 --out "evaluate/recheck/${run}_position.json"
  python scripts/evaluate.py --checkpoint "$checkpoint" --data-dir baselines/validation \
    --batch-size 8 --out "evaluate/recheck/${run}_benchmarks.json"
done

python scripts/generate.py --checkpoint runs/<CHOSEN_MAIN_RUN>/final_l3_mix.pt \
  --data-dir baselines/validation --prompt 'The reason for the experiment was' \
  --temperature 0 --max-new-tokens 64 --seed 1337
```

## Experiment ledger

The current workspace contains A1–A4 checkpoints and logs plus the 200-step and Horizon pilots, the Horizon control, joint 4× and Muon-only raw logs. Other local recoveries are tracked by their owners in the [team TODO](../TODO_REPORT.md). The previous cost subtotal was **108.67991 GPU-h**. Add the two explicitly excluded 200-step pilots (**≥0.79439 GPU-h**) for a revised lower bound of **109.47430 GPU-h**. The four recovered 1,500-step Horizon pilots total **1.34149 GPU-h** and are itemized in the [Horizon proposal](PROPOSAL_HORIZON_LR.md#recovered-1500-step-horizon-pilots); reconcile them against the historical cost ledger before adding them to the subtotal.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU-hours from logs | Frozen CE | Status | Next decision |
|---|---|---:|---:|---|---:|---:|---|---|
| [track_a_control](../runs/track_a_control.7z) | PR360 before cooldown, full vocab during cooldown | 1337 | 2,999,910,400 | 2,999,910,400 | 11.80186 | [3.0099547803401947](../evaluate/output/track_a_control_validation_check.json) | `risultato inconclusivo · control` | Full-softmax comparator. |
| [track_a_full_softmax](../runs/track_a_full_softmax.7z) | Full vocabulary for all training updates | 1337 | 2,999,910,400 | 2,999,910,400 | 13.17781 | [3.0122066661715508](../evaluate/output/track_a_full_softmax_validation_check.json) | `risultato inconclusivo · deterioration` | Falsified; retain PR360. |
| [pilot_5070ti](../runs/pilot_5070ti/metrics.jsonl) | Local linear ReLU² reference, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | 11.03939 | [3.008884519338608](../evaluate/output/pilot_5070ti_validation_check.json) | `risultato inconclusivo · reference` | Exploratory cooldown comparator. |
| [cooldown_cosine](../runs/cooldown_cosine/metrics.jsonl) | Cosine cooldown schedule | 1337 | 2,999,910,400 | 899,973,120 new + 2,099,937,280 inh. | 3.33377 | [3.013065218925476](../evaluate/output/cooldown_cosine_validation_check.json) | `risultato inconclusivo · deterioration` | Falsified; retain linear cooldown. |
| [cooldown_sqrt](../runs/cooldown_sqrt/metrics.jsonl) | Square-root cooldown schedule | 1337 | 2,999,910,400 | ≥ 899,973,120 new + 2,099,937,280 inh. | ≥ 3.40790 | [3.0076755806803703](../evaluate/output/cooldown_sqrt_validation_check.json) | `risultato inconclusivo` | Recover root & first-attempt cost. |
| [track_a_swiglu_d2048](../runs/track_a_swiglu_d2048/metrics.jsonl) | SwiGLU FFN, width 2048 | 1337 | 2,999,910,400 | 2,999,910,400 | 21.66157 | [3.0135404616594315](../evaluate/output/track_a_swiglu_d2048_validation_check.json) | `risultato inconclusivo · deterioration` | Falsified; defer ReGLU². |
| `pilot_swiglu` | SwiGLU FFN, width 2048, 200-step pilot (L4) | 1337 | 32,768,000 | 32,768,000 | 0.44089 | 5.715727001428604 (trainer only) | `risultato inconclusivo · pilot` | Promoted to full `track_a_swiglu_d2048`. |
| `pilot_partial_rope50` | 50% global RoPE, L4 smoke pilot | 1337 | 32,768,000 | 32,768,000 | 0.44618 | 5.649263828992844 (trainer only) | `risultato inconclusivo` | Obtain L4 NoPE pilot if reopening. |
| `track_a_partial_rope50` | 50% global RoPE, full budget (L4) | 1337 | 2,999,910,400 | 2,999,910,400 | 20.42265 | [3.002613604068756](../evaluate/output/track_a_partial_rope50_validation_check.json) | `risultato inconclusivo · numerical gain` | Needs matched L4 NoPE control. |
| `pilot_ple_scale_none` | No PLE scale, 200-update control (H100) | 1337 | 32,768,000 | 32,768,000 | 0.46723 | 5.652327239513397 (trainer only) | `risultato inconclusivo · control` | Short-schedule PLE comparator. |
| `pilot_ple_scale_d_model` | √640 PLE scale, 200-update pilot (H100) | 1337 | 32,768,000 | 32,768,000 | 0.18057 | 5.5953168869018555 (trainer only) | `miglioramento · exploratory pilot` | Promoted to full `d_model`. |
| `track_a_ple_scale_none` | No PLE scale, full budget (H100) | 1337 | 2,999,910,400 | 2,999,910,400 | 2.41558 | [3.009510323405266](../evaluate/output/track_a_ple_scale_none_validation_check.json) | `risultato inconclusivo · control` | PLE family comparator. |
| `track_a_ple_scale_d_model` | √640 PLE scale, full budget (H100) | 1337 | 2,999,910,400 | ≥ 3,268,608,000 | ≥ 2.27124 | [2.9959704875946045](../evaluate/output/track_a_ple_scale_d_model_validation_check.json) | `risultato inconclusivo · replayed candidate` | Repeat without replay if pursuing. |
| `ablation_a2_ple_scale_ple_dim` | √64 PLE scale (`ple_dim`), full budget | 1337 | 2,999,910,400 (0 replays) | 2.18410 | 19.29 GiB / 425,758.73 final (474,288.56 S1) tok/s | [2.9993264749646187](../evaluate/output/ablation_a2_ple_scale_ple_dim_validation.json) | `risultato inconclusivo` (−0.010184 vs `ple_none`) | Completes PLE dose-response. |
| `horizon_lr_control` | 1× AdamW (`6e-4`) / 1× Muon (`8e-4`) (H100) | 1337 | 2,999,910,400 | 2,999,910,400 | 1.91754 | [3.008138969540596](../evaluate/recheck/horizon_lr_control_bs20_validation.json) | `risultato inconclusivo · control` | Matched comparator at batch 20. |
| `horizon_lr_x4` | 4× AdamW (`2.4e-3`) / 4× Muon (`3.2e-3`) (H100) | 1337 | 2,999,910,400 | 2,999,910,400 | 1.89717 | [2.9946908336132765](../evaluate/output/horizon_lr_x4_validation.json) | `miglioramento · superseded` | Superseded by `horizon_lr_adamw_x4`. |
| `horizon_lr_muon_x4` | 1× AdamW (`6e-4`) / 4× Muon (`3.2e-3`) (H100) | 1337 | 2,999,910,400 | ≥ 3,119,513,600 | ≥ 2.05302 | [3.0191875733435154](../evaluate/output/horizon_lr_muon_x4_validation.json) | `peggioramento · replayed ablation` | Falsified; retain replay caveat. |
| `horizon_lr_adamw_x4` | **4× AdamW (`2.4e-3`) / 1× Muon (`8e-4`)** | 1337 | 2,999,910,400 (0 replays) | 2.08744 | 19.29 GiB / 430,376.85 final tok/s | [2.9891551434993744](../evaluate/output/horizon_lr_adamw_x4_validation.json) | `miglioramento · preliminary (#1 iso-param)` | Candidate main modification. |
| `ablation_a1_muon_2x` | 1× AdamW (`6e-4`) / 2× Muon (`1.6e-3`) | 1337 | 2,999,910,400 (0 replays) | 1.97818 | 19.29 GiB / 434,767.50 final (486,224.26 S1) tok/s | [3.0029511526226997](../evaluate/output/ablation_a1_muon_2x_validation.json) | `risultato inconclusivo` | Completes Muon LR ablation. |
| `pilot_200_a3_mha_kv8` | Full MHA (`n_kv_heads=8`), 200-step pilot | 1337 | 32,768,000 | ≥32,768,000 (no observed replay) | H100 / ≥0.33965 | [5.673532426357269](../evaluate/output/pilot_200_a3_mha_kv8_validation.json) | `risultato inconclusivo · engineering pilot` | Resumed from its step-150 checkpoint. First-attempt tail unavailable. |

### Recovered run provenance

- The original three text artifacts are present for all 13 runs in the `filo-pierbatti3` listing. The WSL checkout at `63681d4bea81bcbb29fb539229deb82b97032d8c` passed `check_starter.py`, frozen artifact verification and all 81 CPU tests. Local A1–A4 checkpoint SHA256s match their evaluator JSONs.
- The control and A3 full-run schedules both log seed `1337`, 18,310 updates and corpus fingerprint `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`. Their logged model configurations differ only in `n_kv_heads` (`2 → 8`). At microbatch 20 the logged trainer CEs are `3.008138969540596` for the control and `2.9841707572340965` for A3. The standalone control run reproduced its trainer CE exactly at batch 20. The archived batch-1 result differs by `7.82e-8` nats.

### Standalone Horizon control recheck

The [Modal evaluation](https://modal.com/apps/pierbattisti-2114213/main/ap-I1ZIVNag7ch4xE3dtp8f3a) completed on 2026-12-06 using `pierbattisti-2114213`. The control checkpoint was transferred from `filo-pierbatti3` and matched SHA256 `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1`. The job invoked `evaluate_on_l4.with_options(gpu="H100!", timeout=600, retries=0)` at checkout `63681d4` with `run_benchmarks=False` and `run_position_buckets=True`. Both reports cover 262,144 frozen targets at batch 20 with CUDA BF16 and FlashAttention. The standalone CE used Liger and the position evaluator gave overall CE `3.0081390324448876`. The job's billed cost is pending. [Standalone CE](../evaluate/recheck/horizon_lr_control_bs20_validation.json) · [Position buckets](../evaluate/recheck/horizon_lr_control_bs20_position.json)

| Full run | Standalone CE at batch 20 | ΔCE vs Horizon control |
|---|---:|---:|
| `horizon_lr_control` | 3.008138970 | — |
| `ablation_a3_mha_kv8` | 2.984170757 | −0.023968212 |
| `horizon_lr_adamw_x4` | 2.989155143 | −0.018983826 |
| `ablation_a4_ple_pre_norm` | 2.998088904 | −0.010050066 |
- The full corpus metadata SHA256 is `d7b59a11f3b6755bdf9fb6cd882a4614de0060583c35f30ee5528c7959a68107` for the local prepared copy and `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a` for the downloaded Modal copy. The prior local audit matched these packed training shard hashes across both copies. Live hashes of the mounted volume and the document-level leakage audit remain pending.

| Packed shard | SHA256 from the two local copies |
|---|---|
| `stage1_l2.bin` | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| `decay_l2.bin` | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
| `decay_l3_qa.bin` | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
| `decay_l3_style.bin` | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |

Both 200-step pilots log corpus fingerprint `ab06ee4589f5f8bd151f5ecf83150a901eb2e764cce49d22c48c90927321ff8a`. The `pilot_32m` files retrieved from the original profile passed the CPU dataset check. The SHA256s below are from those downloaded bytes.

| Pilot shard | SHA256 |
|---|---|
| `stage1_l2.bin` | `1e620136626d02d875eebcafada7ef775e703af86395cd2a539937102e25bd61` |
| `decay_l2.bin` | `e52bba4188de59dba46b01a48803a2b15a27a4dc3a75e389a83690889f18c646` |
| `decay_l3_qa.bin` | `18a7faf4afc656cc11374fa69b747136cb3846413550426699a7cc6a4e93d1d1` |
| `decay_l3_style.bin` | `c9c623d03e25810dd8026400c9321de44d27b4a81d919f644254929e2af226c4` |

The Modal billing export for `filo-pierbatti3`, from `2026-11-28` inclusive to `2026-12-06` exclusive, reports **$73.2647395** across 43 `miniple-experiments` usage entries in `main`. Allocation of that total to individual runs still requires the original app and job records.
| `ablation_a3_mha_kv8` | **Full MHA (`n_kv_heads=8`, `155.3M` params)** | 1337 | 2,999,910,400 (0 replays) | 2.07546 | 21.00 GiB / 389,704.99 final (442,907.95 S1) tok/s | [2.9841707572340965](../evaluate/output/ablation_a3_mha_kv8_validation.json) | `miglioramento · preliminary (#1 overall)` | Candidate main mod; decide params vs iso-param. |
| `pilot_200_a4_ple_pre_norm` | `PLEInjection` pre-norm, 200-step pilot | 1337 | 32,768,000 | 32,768,000 (no resumes) | H100 / 0.45474 | [5.217235580086708](../evaluate/output/pilot_200_a4_ple_pre_norm_validation.json) | `miglioramento · engineering pilot` | Step-0 CE `12.144058048725128`; layer RMS tables recovered. |
| `ablation_a4_ple_pre_norm` | **`PLEInjection` pre-norm (`146.5M` iso-param)** | 1337 | 2,999,910,400 (0 replays) | 2.01614 | 19.30 GiB / 418,375.08 final (470,090.98 S1) tok/s | [2.9980889037251472](../evaluate/output/ablation_a4_ple_pre_norm_validation.json) | `miglioramento · preliminary` | Layer RMS available in the family proposal. |

Additional historical attempts: `cooldown_sqrt` first launch failed before any logged update (`run fallita`).

### Modal GPU benchmark / cost pilots

Measured in [gpu_bench_cost_summary.json](../runs/gpu_bench_cost_summary.json) and recovered Modal `runs/gpu_bench_*/{metrics.jsonl,train.log,env.txt}` (all 5 are 200-step / `32,768,000`-token baseline pilots, `seed=1337`, `0` resumes, `data_fingerprint=ab06ee4589f5f8bd151f5ecf83150a901eb2e764cce49d22c48c90927321ff8a`; `est_3b_hours` and `est_3b_cost_usd` are projections, not measured 3B totals):

| Run name | GPU (`env.txt`) | Trainer GPU-h | Pilot wall (s) | Pilot est. cost (USD) | Peak GiB | Final tok/s | Trainer CE (step 200) | Projected 3B hours / USD | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gpu_bench_l4` | NVIDIA L4 | 0.41959 | 1628.1 | 0.400 | 19.25 | 37,922.13 | 5.653126388788223 | 20.37 h / \$18.01 | `ok` (systems pilot) |
| `gpu_bench_a10` | NVIDIA A10 | 0.28339 | 1045.9 | 0.344 | 19.25 | 58,839.97 | 5.65328922867775 | 13.11 h / \$15.52 | `ok` (systems pilot) |
| `gpu_bench_l40s` | NVIDIA L40S | 0.27114 | 1219.8 | 0.689 | 19.25 | 151,331.15 | 5.652790457010269 | 5.16 h / \$10.49 | `ok` (systems pilot) |
| `gpu_bench_a100_40gb` | NVIDIA A100-SXM4-40GB | 0.26672 | 988.5 | 0.600 | 19.25 | 188,144.55 | 5.652316227555275 | 4.17 h / \$9.10 | `ok` (systems pilot) |
| `gpu_bench_h100` | NVIDIA H100 80GB HBM3 | 0.16336 | 612.7 | 0.687 | 19.30 | 419,974.01 | 5.652482241392136 | 1.88 h / \$7.57 | `ok` (systems pilot) |

### Planned or deferred runs

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `ablation_a3_iso_dff3456` | `n_kv_heads=2, d_ff=3456` (`155,343,376` exact iso-params) | 1337 | 2,999,910,400 | Planned / Not yet run. Run if isolating K/V diversity from `+6.04%` capacity. |
| `ablation_a3_gqa_kv4` | `n_kv_heads=4` (`149,445,136` params) | 1337 | 2,999,910,400 | Planned / Not yet run. Optional intermediate KV-head ablation. |
| `cooldown_linear_replay` | Same-root linear branch | 1337 | 899,973,120 new / 2,999,910,400 cum. | Planned / Not yet run. Recover and hash `runs/cooldown_roots/stage1_end.pt` first. |
| `track_a_control_l4` | Full L4 ReLU² / NoPE control | 1337 | 2,999,910,400 | Planned / Not yet run. Needed only if reopening FFN or RoPE on L4. |
| `track_a_reglu2_d2048` | ReGLU² mechanism ablation | 1337 | 2,999,910,400 | Deferred after SwiGLU screening. |
| `pilot_rope_nope_l4` | L4 NoPE pilot | 1337 | 32,768,000 | Deferred unless reopening RoPE. |
| `track_a_rope100` | Full global RoPE fraction ablation | 1337 | 2,999,910,400 | Deferred unless reopening RoPE. |
| `pilot_ple_scale_ple_dim` | Partial √64 PLE 200-step pilot | 1337 | 32,768,000 | Skipped (superseded by full `ablation_a2_ple_scale_ple_dim`). |
| `ple_static_pilot_{none,d_model,ple_dim}` | Earlier 1,500-step PLE pilots | 1337 | 245,760,000 | Superseded / Deferred. |
| `pilot_1500_horizon_lr_adamw_x4` | 1,500-step AdamW-only pilot | 1337 | 245,760,000 | Deferred. The four measured joint LR pilots are listed in the [Horizon ledger](PROPOSAL_HORIZON_LR.md#recovered-1500-step-horizon-pilots). |
| `local window 512` | Attention window 512 config in Git `29504a1` | — | — | Dropped (doubles local attention FLOPs; no run evidence). |

## Zero-shot comparison

Scores are percentages rounded to three decimals from the linked unlimited (`zero_shot=true`, `limit=null`, `truncated_requests=0`) JSONs. Full source JSONs retain both raw (`acc`) and normalized (`acc_norm`) accuracies, sample counts, and standard errors. `Avg4` is the unweighted mean of the four protocol headline metrics.

| Run | HellaSwag `acc_norm` | PIQA `acc` | ARC-Easy `acc` | ARC-Challenge `acc_norm` | Avg4 |
|---|---:|---:|---:|---:|---:|
| [Historical 3B reference](../baselines/3b/evaluation.json) | 32.952 | 64.146 | 54.588 | 26.877 | 44.641 |
| [ablation_a3_mha_kv8](../evaluate/output/ablation_a3_mha_kv8_benchmarks.json) | 33.489 | 64.091 | 54.545 | 26.621 | **44.687** |
| [horizon_lr_adamw_x4](../evaluate/output/horizon_lr_adamw_x4_benchmarks.json) | 33.380 | 64.037 | 52.988 | 25.768 | 44.043 |
| [horizon_lr_x4](../evaluate/output/horizon_lr_x4_benchmarks.json) | 33.280 | 64.581 | 55.177 | 26.365 | 44.851 |
| [track_a_ple_scale_d_model](../evaluate/output/track_a_ple_scale_d_model_evaluation.json) | 33.469 | 63.711 | 53.872 | 25.853 | 44.226 |
| [ablation_a4_ple_pre_norm](../evaluate/output/ablation_a4_ple_pre_norm_benchmarks.json) | 33.509 | 63.003 | 53.451 | 25.341 | 43.826 |
| [ablation_a2_ple_scale_ple_dim](../evaluate/output/ablation_a2_ple_scale_ple_dim_benchmarks.json) | 33.161 | 64.581 | 53.577 | 25.597 | 44.229 |
| [track_a_partial_rope50](../evaluate/output/track_a_partial_rope50_evaluation.json) | 33.011 | 63.711 | 53.199 | 26.109 | 44.007 |
| [ablation_a1_muon_2x](../evaluate/output/ablation_a1_muon_2x_benchmarks.json) | 32.713 | 63.656 | 54.798 | 24.573 | 43.935 |
| [cooldown_sqrt](../evaluate/output/cooldown_sqrt_evaluation.json) | 32.872 | 64.690 | 52.609 | 26.024 | 44.049 |
| [horizon_lr_control](../evaluate/output/horizon_lr_control_benchmarks.json) | 33.031 | 64.255 | 54.461 | 26.195 | 44.485 |
| [pilot_5070ti](../evaluate/output/pilot_5070ti_evaluation.json) | 33.031 | 64.744 | 53.493 | 25.853 | 44.281 |
| [track_a_ple_scale_none](../evaluate/output/track_a_ple_scale_none_evaluation.json) | 33.240 | 63.928 | 54.377 | 26.109 | 44.414 |
| [track_a_control](../evaluate/output/track_a_control_evaluation.json) | 33.041 | 64.363 | 52.778 | 26.280 | 44.116 |
| [track_a_full_softmax](../evaluate/output/track_a_full_softmax_evaluation.json) | 32.842 | 64.853 | 52.988 | 26.451 | 44.283 |
| [cooldown_cosine](../evaluate/output/cooldown_cosine_evaluation.json) | 32.952 | 64.581 | 53.367 | 26.195 | 44.274 |
| [track_a_swiglu_d2048](../evaluate/output/track_a_swiglu_d2048_evaluation.json) | 32.513 | 63.221 | 53.157 | 25.256 | 43.537 |
| [horizon_lr_muon_x4](../evaluate/output/horizon_lr_muon_x4_benchmarks.json) | 33.031 | 63.439 | 54.040 | 26.451 | 44.240 |
