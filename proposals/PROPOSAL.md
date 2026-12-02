# MiniPLE Track A master proposal and experiment index

**Proposed main modification (modifica principale)** — Jointly raise the AdamW and Muon peak learning rates by 4× (`horizon_lr_x4`). Against the same-fingerprint `horizon_lr_control`, the reloaded frozen CE is **2.9946908336132765 vs 3.0081390477716923**, a **−0.013448**-nat difference (rounded). Both checkpoints record **2,999,910,400** training targets and the logs show one start per arm. This is a preliminary result from one seed on H100. Team selection, course hardware approval or confirmation on the allocated RTX 3090, and a complete provenance record are pending. [Horizon proposal and ablations](PROPOSAL_HORIZON_LR.md)

Final CE across tried candidates served as **exploratory screening (screening esplorativo)**. Choosing a winner solely by ranking those scores is exploratory, especially across different corpora, evaluator batch sizes and training hardware. A strong conclusion requires comparing the winner with a matched control on the same corpus bytes and order, seed and protocol. The joint 4× run has the best documented equal-exposure pair. Full PLE scaling also showed a numerical improvement, with logged replay taking it above the exact exposure budget. The public development set was used for screening. Reserve the instructor-held-out split for confirmation if supplied.

## Team and common protocol

- **Team / authors** — Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213), Francesco Giammaria (2108040).
- **Primary track** — A, equal-token quality from random initialization. The historical 3B result **3.0081611946225166** used different training slices and serves as reference context.
- **Research question** — Does a single architecture, optimizer, loss or schedule change improve MiniPLE's frozen next-token CE at the exact 3B token budget?
- **Hypothesis and mechanism** — For the proposed main recipe, larger joint peak updates can improve short-horizon optimization. This also raises the integrated Muon decay effect at the same decay coefficient. The group ablations probe the source of the gain. Each other family states its own mechanism below.
- **Primary metric and success criterion** — Full-vocabulary ordinary next-token CE over the first 128 × 2,048 frozen targets (262,144) using `scripts/evaluate_loss.py` with matched settings. Require the exact 2,999,910,400 exposures, a matched control, stable gradients and a candidate-minus-control CE difference ≤ −0.010 nats for the proposed main modification. The 0.010 cutoff is a practical criterion. Seed variability remains unmeasured.
- **Controls** — Preserve reconstructed training bytes/order, vocabulary 32,768, context 2,048, causal targets, optimizer coefficients, mixture, validation and benchmark examples and seed. Within each family change the stated factor only, with family-specific hardware/configuration caveats below. Initial seed 1337. Scratch starts have no inherited weights or tokens. The cooldown branches reuse a scratch stem and recorded resumes reuse earlier state from the same run.
- **Parameters and expected memory** — Full logs report 146,496,016 trainable parameters for all variants in the ledger. The model stores and deploys the same total, including tied token embedding/head storage once and the entire PLE lookup. There are zero auxiliary heads. At full-vocabulary inference the active-per-token inventory is 108,748,432 unique scalars under the convention of counting dense weights and one static PLE row (1,152 of 37,748,736 lookup scalars). Sampled training touches a variable subset of tied head rows and loads a single static PLE row per input token. The logged peaks measure allocated memory. Numeric expected and reserved VRAM values are **Missing locally**. [Model](../model.py) · [Parameter band and accounting](../docs/PROTOCOL.md)
- **Full token budget, schedule and stopping** — 20 sequences × 4 microbatches × 2,048 targets = 163,840/update. Stop at 18,310 completed updates, save `final_l3_mix.pt` and keep all segment logs. Baseline warmup is 62 updates for a requested 10M tokens, then stable LR until the 12,817-update boundary, then 5,493 decay updates. AdamW/Muon peaks are 0.0006/0.0008 unless explicitly varied. Baseline uses PR360 before cooldown and full softmax during cooldown. Evaluate every 250 updates (40,960,000 targets) and at final. Stop unstable pilots on nonfinite gradients or unrecoverable failures and retain raw logs.
- **Hardware, cost and allocation** — Course protocol specifies one allocated RTX 3090. Measured local evidence includes H100, L4 and a reported RTX 5070 Ti setup. Approved budget and deviations are **Missing locally**. GPU-hours in the ledgers use one GPU times logged seconds divided by 3,600. They span trainer `start` to `complete` including final save and intervening work. Setup before `start`, billing, offline prep, evaluation jobs and missing attempt tails require separate accounting. For incomplete segments, the last logged event supplies a lower bound. Keep resumed replay and downtime visible.
- **Pilot, correctness and ablation** — Pilot conditions and advancement rules are in the family proposals. CPU preflight at audit checkout `6b97ea6ee56c6f9d91a855c3561d87899e8e4480` passed `check_starter.py`, all 69 unit tests and `verify_artifacts.py --checkpoints none`. The main recipe's small tests verify optimizer peaks and schedule and guard against resuming under different group peaks. Muon-only was measured with replay. AdamW-only is planned.
- **Final evaluation** — Use matched CUDA BF16, FlashAttention and Liger with the same batch size. Report final CE, full loss curves and unlimited zero-shot HellaSwag, PIQA, ARC-Easy and ARC-Challenge, retaining both raw and normalized results. Use the instructor-held-out split if supplied. Code revision, manifests, checkpoint hashes and evidence gaps are in the ledger and [TODO report](../TODO_REPORT.md).
- **Primary references and risks** — [Track A brief](../docs/TRACKS.md#a-lower-loss-at-the-same-token-budget) · [Protocol](../docs/PROTOCOL.md) · [Deliverables](../docs/DELIVERABLES.md) · [Course handout](../assignment/project_assigment.pdf). Screening on the public split, a single seed, replay, incomplete launch provenance and hardware departures limit selection and interpretation.

## Data provenance

The supplied preparation defaults pin English Ultra-FineWeb L2 to `openbmb/Ultra-FineWeb@02c85641e3d19a854be2e09139c25adaa9518063` (split `en`) and English Ultra-FineWeb-L3 QA and Multi-Style Synthetic to `openbmb/Ultra-FineWeb-L3@bc3b1ba986fcaef6871b9790a413b16267c2de0f` (split `train`). Record the actual prepared metadata and packed bytes before claiming a verified match. The supplied format v2 packer keeps source document boundaries across output files. Cross-source and benchmark exact/near-duplicate leakage checks are **Missing locally**. The intended full curriculum begins with L2 only, switches at 1,499,955,200 targets to 75/12.5/12.5% L2/QA/style, then at 2,099,937,280 targets to 50/25/25%. The budget includes zero planned repeats. The ledger counts actual replay. [Preparation source](../prepare_data.py)

| Corpus and use | Recorded `data_fingerprint` | Prepared `metadata.json` file SHA256 |
|---|---|---|
| `data/ultrafineweb_3b`, local runs and cooldown | `4fe744660bcb81e8f1f73cfd9bb08df1dd7bcd91b21e72e599bd6847177ffc30` | Missing locally |
| `/vol/data/ultrafineweb_3b`, Modal full runs | `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3` | Missing locally |
| `/vol/data/pilot_32m`, observed 200-step pilots | `ab06ee4589f5f8bd151f5ecf83150a901eb2e764cce49d22c48c90927321ff8a` | Missing locally |
| `/vol/data/horizon_lr_1500` or separate local pilot corpus | Not yet run in the available evidence | Missing locally |

The trainer hashes a canonical JSON serialization, so its fingerprint and the SHA256 of the file bytes are distinct. Matching fingerprints support a corpus match. Independently verifying equal packed bytes and preparation revisions requires the original manifests. The [frozen reference](../baselines/validation/manifest.json) was hashed directly during the audit.

| Bundled asset | SHA256 |
|---|---|
| `baselines/validation/metadata.json` | `5d1f25d2b20cf5a19b46e688ab3bee26ada94eefbba0dd62b30aa330a7c41aae` |
| `baselines/validation/tokenizer.json` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| `baselines/validation/val_l2.bin` | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |

## Families, controls and decisions

| Family | Control | Candidate and ablation | Decision |
|---|---|---|---|
| [Horizon LR](PROPOSAL_HORIZON_LR.md) | `horizon_lr_control`, H100, exact exposure | `horizon_lr_x4` and `horizon_lr_muon_x4` | Provisional main modification. Joint peaks beat matched 1×. Muon-only replay limits the group ablation. |
| [AdamW follow-up](PROPOSAL_ADAM.md) | Horizon 1× arms | AdamW-only 4× short and full | Planned fourth factorial arm. |
| [PLE scaling](PROPOSAL_PLE_STATIC_SCALE.md) | `track_a_ple_scale_none` / `ple_scale_none` | `track_a_ple_scale_d_model` / `ple_scale_d_model`, shorter matched pilots and planned `ple_dim` | Promising exploratory full score with excess actual exposures. |
| [Iso-parameter FFN](PROPOSAL_SWIGLU.md) | Planned `track_a_control_l4`. Available H100 ReLU² and local RTX reference are exploratory. | `track_a_swiglu_d2048` / `swiglu_d2048`. ReGLU² deferred. | Numerically worse and inconclusive. |
| [Full softmax](PROPOSAL_FULL_SOFTMAX.md) | `track_a_control`, PR360 before cooldown | `track_a_full_softmax` / `full_softmax` | Small final deterioration, inconclusive. Same recorded corpus/configuration with hardware provenance pending. |
| [Cooldown shape](PROPOSAL-cosine-sqrt.md) | Planned same-root linear replay. `pilot_5070ti` is exploratory. | `cooldown_cosine` and `cooldown_sqrt` | Both exploratory. The original stem SHA and linear replay are missing. |
| [Partial global RoPE](PROPOSAL_PARTIAL_ROPE.md) | Planned `track_a_control_l4` (NoPE). H100 NoPE is exploratory. | `track_a_partial_rope50` and optional full global RoPE | Small numerical gain with unmatched control. |
| Local attention window | Window 256 | Window 512 configuration introduced at `29504a152a62e21f842c8b5369194765ed92309b` | Setup only in local evidence. No 512 run name/argv, metrics or artifact found. CPU causality and parameter checks passed. |

## Final artifacts and reproduction

| Mandatory item | Provisional main modification status |
|---|---|
| Exact-budget final artifact | `runs/horizon_lr_x4/final_l3_mix.pt`. CPU metadata check confirmed stored zero-based step 18,309 with 163,840 targets/update. Local SHA256 `5e2323910cbc83694f291af96f5ab4cefe6995f0ff7d6ba7be67860167ab42e4` matches the evaluator record. |
| Load and frozen evaluation | Stored [candidate](../evaluate/output/horizon_lr_x4_validation.json) and [control](../evaluate/output/horizon_lr_control_validation.json) reports have the same 128 × 2,048, BF16/Flash/Liger and batch size 1. Commands below. |
| Unlimited zero-shot benchmarks | [Candidate JSON](../evaluate/output/horizon_lr_x4_benchmarks.json) and [control JSON](../evaluate/output/horizon_lr_control_benchmarks.json) have `zero_shot=true` and `limit=null`. |
| Curves | [Validation CE CSV](../evaluate/output/comparison.csv) and [plot](../evaluate/output/comparison.png) exist. Finish matched figures for the report with phase boundaries and objective-specific training curves. |
| Parameter, cost and correctness | Parameter totals, group split, peak allocated memory, final throughput and logged GPU intervals are available. An audit of process timing, accounting across attempts and reserved memory is pending. Peak and resume CPU tests passed. |
| Matched control and meaningful ablation | The archived 1× H100 control matches the recorded settings except the peaks. Muon-only measured with replay, AdamW-only **Planned**. Confirm manifests, environment and an exact-exposure ablation for a stronger claim. |
| Held-out / course hardware | Instructor-held-out output and evidence of RTX 3090 approval or confirmation **Missing locally**. |

From the repository root in the configured evaluation environment, use the same commands and precision for both trusted checkpoints. The commands reproduce the stored Horizon CE settings. For the other full families, the archived frozen CE reports use `--batch-size 20`. Omit `--limit` for benchmarks. Use a fresh output directory so existing reports stay intact.

```bash
mkdir -p evaluate/recheck
for run in horizon_lr_control horizon_lr_x4 horizon_lr_muon_x4; do
  checkpoint="runs/$run/final_l3_mix.pt"
  sha256sum "$checkpoint"
  python scripts/evaluate_loss.py --checkpoint "$checkpoint" --data-dir baselines/validation \
    --device cuda --dtype bf16 --batch-size 1 --out "evaluate/recheck/${run}_validation.json"
  python scripts/evaluate.py --checkpoint "$checkpoint" --data-dir baselines/validation \
    --batch-size 8 --out "evaluate/recheck/${run}_benchmarks.json"
done

python scripts/generate.py --checkpoint runs/horizon_lr_x4/final_l3_mix.pt \
  --data-dir baselines/validation --prompt 'The reason for the experiment was' \
  --temperature 0 --max-new-tokens 64 --seed 1337
```

The commands above are reproducible checks. This audit reads the archived evaluator JSONs and verifies their checkpoint hashes against local files. Fresh GPU scoring and the demonstration were not run during the audit.

## Experiment ledger

Each run links to its local raw metrics. CE links to the reloaded full-vocabulary report where present. Trainer-only pilot CE is identified in the table. The checkpoint target count measures the retained trajectory. Actual exposures include logged replay, and branch rows show new and inherited targets. Lower bounds cover logged evidence. All 15 local final checkpoints were hashed and inspected on CPU. For exact configs, resume segments, SHA256s and open fields, use the family proposals above.

The recorded intervals sum to **96.49350 GPU-hours** across these runs, rounded. This is a lower bound on project compute. Actual allocation hours, unlogged attempt tails and missing run costs remain open. Training examples retain original run names to identify the configurations. Use fresh output names for reproductions and keep existing artifacts as evidence.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU-hours from logs | Frozen CE | Status | Next decision |
|---|---|---:|---:|---|---:|---:|---|---|
| [track_a_control](../runs/track_a_control/metrics.jsonl) | PR360 before cooldown, full vocabulary during cooldown | 1337 | 2,999,910,400 | 2,999,910,400 | 11.80186 | [3.0099547803401947](../evaluate/output/track_a_control_validation_check.json) | risultato inconclusivo · control | Use for full-softmax comparison. |
| [track_a_full_softmax](../runs/track_a_full_softmax/metrics.jsonl) | Full vocabulary for all training updates | 1337 | 2,999,910,400 | 2,999,910,400 | 13.17781 | [3.0122066661715508](../evaluate/output/track_a_full_softmax_validation_check.json) | risultato inconclusivo · numerical deterioration | Retain as negative exploration. |
| [pilot_5070ti](../runs/pilot_5070ti/metrics.jsonl) | Local linear ReLU² reference, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | 11.03939 | [3.008884519338608](../evaluate/output/pilot_5070ti_validation_check.json) | risultato inconclusivo · reference | Use as exploratory cooldown comparison. |
| [cooldown_cosine](../runs/cooldown_cosine/metrics.jsonl) | Cosine schedule | 1337 | 2,999,910,400 | 899,973,120 new + 2,099,937,280 inherited | 3.33377 | [3.013065218925476](../evaluate/output/cooldown_cosine_validation_check.json) | risultato inconclusivo | Recover same-root linear replay. |
| [cooldown_sqrt](../runs/cooldown_sqrt/metrics.jsonl) | Square-root schedule | 1337 | 2,999,910,400 | ≥ 899,973,120 new + 2,099,937,280 inherited | ≥ 3.40790 | [3.0076755806803703](../evaluate/output/cooldown_sqrt_validation_check.json) | risultato inconclusivo | Recover root and first-attempt cost. |
| [track_a_swiglu_d2048](../runs/track_a_swiglu_d2048/metrics.jsonl) | SwiGLU FFN, width 2048 | 1337 | 2,999,910,400 | 2,999,910,400 | 21.66157 | [3.0135404616594315](../evaluate/output/track_a_swiglu_d2048_validation_check.json) | risultato inconclusivo · numerical deterioration | Defer ReGLU² and recover pilot evidence. |
| [pilot_partial_rope50](../runs/pilot_partial_rope50/metrics.jsonl) | 50% global RoPE, L4 smoke pilot | 1337 | 32,768,000 | 32,768,000 | 0.44618 | 5.649263828992844 (trainer only) | risultato inconclusivo | Obtain same-hardware NoPE pilot if reopening. |
| [track_a_partial_rope50](../runs/track_a_partial_rope50/metrics.jsonl) | 50% global RoPE, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | 20.42265 | [3.002613604068756](../evaluate/output/track_a_partial_rope50_validation_check.json) | risultato inconclusivo · numerical gain | Evaluate against a matched L4 NoPE control. |
| [pilot_ple_scale_none](../runs/pilot_ple_scale_none/metrics.jsonl) | No PLE scale, 200-update control | 1337 | 32,768,000 | 32,768,000 | 0.46723 | 5.652327239513397 (trainer only) | risultato inconclusivo · control | Match short-schedule diagnostics. |
| [pilot_ple_scale_d_model](../runs/pilot_ple_scale_d_model/metrics.jsonl) | √640 PLE scale, 200-update pilot | 1337 | 32,768,000 | 32,768,000 | 0.18057 | 5.5953168869018555 (trainer only) | miglioramento · exploratory pilot | Use the full pair with its replay caveat. |
| [track_a_ple_scale_none](../runs/track_a_ple_scale_none/metrics.jsonl) | No PLE scale, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | 2.41558 | [3.009510323405266](../evaluate/output/track_a_ple_scale_none_validation_check.json) | risultato inconclusivo · control | Retain as PLE comparator. |
| [track_a_ple_scale_d_model](../runs/track_a_ple_scale_d_model/metrics.jsonl) | √640 PLE scale, full budget | 1337 | 2,999,910,400 | ≥ 3,268,608,000 | ≥ 2.27124 | [2.9959704875946045](../evaluate/output/track_a_ple_scale_d_model_validation_check.json) | risultato inconclusivo · replayed candidate | Repeat without replay if pursuing PLE. |
| [horizon_lr_control](../runs/horizon_lr_control/metrics.jsonl) | 1× AdamW / 1× Muon | 1337 | 2,999,910,400 | 2,999,910,400 | 1.91754 | [3.0081390477716923](../evaluate/output/horizon_lr_control_validation.json) | risultato inconclusivo · control | Use as matched full comparator. |
| [horizon_lr_x4](../runs/horizon_lr_x4/metrics.jsonl) | 4× AdamW / 4× Muon | 1337 | 2,999,910,400 | 2,999,910,400 | 1.89717 | [2.9946908336132765](../evaluate/output/horizon_lr_x4_validation.json) | miglioramento · preliminary | Confirm selection and course hardware, finish provenance. |
| [horizon_lr_muon_x4](../runs/horizon_lr_muon_x4/metrics.jsonl) | 1× AdamW / 4× Muon | 1337 | 2,999,910,400 | ≥ 3,119,513,600 | ≥ 2.05302 | [3.0191875733435154](../evaluate/output/horizon_lr_muon_x4_validation.json) | peggioramento · replayed ablation | Recover replay tails or repeat at exact exposure. |

Two additional records belong in the attempt history. The first square-root launch has no logged update and unknown duration. See the [cooldown ledger](PROPOSAL-cosine-sqrt.md#experiment-ledger). The prior proposal reports a completed SwiGLU pilot, with raw artifacts **Missing locally**. See the [FFN ledger](PROPOSAL_SWIGLU.md#experiment-ledger).

### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput and checkpoint SHA256 are **Not yet run** in the local record. Planned scratch runs start at zero inherited tokens and expect no restart. Frozen reference hashes follow the common protocol. Prepared manifest file hashes are pending. The linear replay instead requires the recorded 12,817-step root and its missing SHA256.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `cooldown_linear_replay` | Same-root linear branch | 1337 | 899,973,120 new / 2,999,910,400 cumulative | Planned / Not yet run. Recover and hash the root first. |
| `track_a_control_l4` | Full L4 ReLU² / NoPE control | 1337 | 2,999,910,400 | Planned / Not yet run. Run only if needed for FFN or RoPE confirmation. |
| `track_a_reglu2_d2048` | ReGLU² mechanism ablation | 1337 | 2,999,910,400 | Planned / Not yet run. Deferred after SwiGLU screening. |
| `pilot_rope_nope_l4` | L4 NoPE pilot | 1337 | 32,768,000 | Planned / Not yet run. Match the candidate's short hardware and corpus. |
| `track_a_rope100` | Full global RoPE fraction ablation | 1337 | 2,999,910,400 | Planned / Not yet run. Defer unless reopening the RoPE hypothesis. |
| `pilot_ple_scale_ple_dim` | Partial √64 PLE dose | 1337 | 32,768,000 | Planned / Not yet run. Run with same short corpus for a dose test if pursuing PLE. |
| `ple_static_pilot_none` | Earlier 1,500-step PLE control | 1337 | 245,760,000 | Planned / Not yet run. Superseded by recorded 200-step pilot. |
| `ple_static_pilot_d_model` | Earlier 1,500-step full-scale PLE pilot | 1337 | 245,760,000 | Planned / Not yet run. Superseded by recorded 200-step pilot. |
| `ple_static_pilot_ple_dim` | Earlier 1,500-step partial-scale PLE pilot | 1337 | 245,760,000 | Planned / Not yet run. Deferred. No 1,500-step PLE results on file. |
| `horizon_lr_pilot_control` | Horizon / Adam pilot, peaks 0.0006 / 0.0008 | 1337 | 245,760,000 | Planned / Not yet run. Recover if run remotely or use as matched pilot control. |
| `horizon_lr_pilot_x1_5` | Joint pilot, peaks 0.0009 / 0.0012 | 1337 | 245,760,000 | Planned / Not yet run. Preserve initial plan and recover its promotion evidence if available. |
| `horizon_lr_pilot_x2_5` | Joint pilot, peaks 0.0015 / 0.0020 | 1337 | 245,760,000 | Planned / Not yet run. Preserve initial plan and recover its promotion evidence if available. |
| `horizon_lr_pilot_x4` | Joint pilot, peaks 0.0024 / 0.0032 | 1337 | 245,760,000 | Planned / Not yet run. Recover why 4× went to full budget. |
| `pilot_1500_horizon_lr_adamw_x4` | AdamW-only pilot, peaks 0.0024 / 0.0008 | 1337 | 245,760,000 | Planned / Not yet run. Advance only on stable lower CE than the pilot control. |
| `horizon_lr_adamw_x4` | AdamW-only full, peaks 0.0024 / 0.0008 | 1337 | 2,999,910,400 | Planned / Not yet run. Run after the pilot gate and allocation check. |
| `local window 512 (historical run name missing)` | Attention window setup in Git | Missing locally | Planned budget missing locally | Execution evidence Missing locally. Recover a run record if one exists. |

## Zero-shot comparison

Scores are percentages rounded to three decimals. Full source JSONs retain both raw and normalized accuracy, example counts and standard errors. The required headline metric is named in each column. Each linked JSON reports the full suite without an example limit. Pilot-only records have no standalone benchmarks in the local evidence.

| Run | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm |
|---|---:|---:|---:|---:|
| [Historical 3B reference](../baselines/3b/evaluation.json) | 32.952 | 64.146 | 54.588 | 26.877 |
| [track_a_control](../evaluate/output/track_a_control_evaluation.json) | 33.041 | 64.363 | 52.778 | 26.280 |
| [track_a_full_softmax](../evaluate/output/track_a_full_softmax_evaluation.json) | 32.842 | 64.853 | 52.988 | 26.451 |
| [pilot_5070ti](../evaluate/output/pilot_5070ti_evaluation.json) | 33.031 | 64.744 | 53.493 | 25.853 |
| [cooldown_cosine](../evaluate/output/cooldown_cosine_evaluation.json) | 32.952 | 64.581 | 53.367 | 26.195 |
| [cooldown_sqrt](../evaluate/output/cooldown_sqrt_evaluation.json) | 32.872 | 64.690 | 52.609 | 26.024 |
| [track_a_swiglu_d2048](../evaluate/output/track_a_swiglu_d2048_evaluation.json) | 32.513 | 63.221 | 53.157 | 25.256 |
| [track_a_partial_rope50](../evaluate/output/track_a_partial_rope50_evaluation.json) | 33.011 | 63.711 | 53.199 | 26.109 |
| [track_a_ple_scale_none](../evaluate/output/track_a_ple_scale_none_evaluation.json) | 33.240 | 63.928 | 54.377 | 26.109 |
| [track_a_ple_scale_d_model](../evaluate/output/track_a_ple_scale_d_model_evaluation.json) | 33.469 | 63.711 | 53.872 | 25.853 |
| [horizon_lr_control](../evaluate/output/horizon_lr_control_benchmarks.json) | 33.031 | 64.255 | 54.461 | 26.195 |
| [horizon_lr_x4](../evaluate/output/horizon_lr_x4_benchmarks.json) | 33.280 | 64.581 | 55.177 | 26.365 |
| [horizon_lr_muon_x4](../evaluate/output/horizon_lr_muon_x4_benchmarks.json) | 33.031 | 63.439 | 54.040 | 26.451 |

The joint 4× arm has numerically higher scores on all four headline metrics than its archived 1× control. The differences are small relative to the reported standard errors. Keep standard errors and sample counts in the final discussion. [Historical 3B benchmarks](../baselines/3b/evaluation.json)
