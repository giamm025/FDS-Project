# Track A experiment proposal — Scale MiniPLE's static PLE branch

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Can scaling the FP32 static PLE lookup by √d_model before casting reduce final frozen CE relative to the same PLE model with scaling disabled?
- **Hypothesis and mechanism** — At initialization, the static lookup uses weight standard deviation 0.02 and the context projection sums normalized hidden features. Their expected amplitude imbalance can suppress static distinctions when adding the branches in BF16. `d_model` applies √640 before the cast. `ple_dim` applies √64 as an intermediate scaling dose. This is a hypothesis about branch balance and BF16 input sensitivity. Effective AdamW step ratios and trained branch RMS are unmeasured.
- **Metric and falsification** — Compare `d_model` versus `none` at 2,999,910,400 actual exposures with the same frozen evaluator. Δ ≤ −0.010 nats with stable gradients and an improved static/context RMS balance supports the hypothesis. Δ ≥ +0.010 or persistent instability counts against it. Smaller differences are inconclusive. Use objectives with the same softmax regime when diagnosing the train–validation gap.
- **Control and treatment** — `track_a_ple_scale_none` (`ple_scale_none`) is the family control. `track_a_ple_scale_d_model` (`ple_scale_d_model`) changes only the scaling option among the logged configuration fields. At full budget they share the H100 class, seed, data fingerprint, mixture, FFN, optimizer and linear WSD. The candidate replayed training after three interruptions.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, zero auxiliary and unchanged active parameter use. Scaling incurs an extra pre-cast multiply. No measured memory prediction is available. Both full logs show 19.29 GiB peak allocated.
- **Starts and data** — Seed 1337 from random weights in all four recorded runs. The full candidate subsequently resumes its own checkpoints. See its ledger for inherited positions and replay. [Data provenance](PROPOSAL.md#data-provenance) gives the full and 200-update corpus fingerprints, hashes and source pins. No planned repeated exposure.
- **Budget and schedule** — Full arms use the common 18,310-update plan. Recorded pilots completed 200 updates, 32,768,000 targets, with a 150/50 stable/cooldown split, mix beginning at 100 completed updates, 20 warmup updates and eval every 50. The older 1,500-update pilot plan remains unexecuted locally.
- **GPU allocation and cost** — Both pilot and full pairs report H100 80GB HBM3. Course hardware authorization and all-attempt allocation hours are missing locally. For the candidate, the measured segment interval is a lower bound. Report restarts and replay separately.
- **Pilot, correctness and ablation** — The 200-update candidate's trainer CE is 5.5953168869018555 versus 5.652327239513397 for its control. The full A2 `ple_dim` dose completed with exact logged exposure. Static/context RMS measurements remain **Missing** for this comparison. The PLE tests passed for legacy parity, parameter count, initialization variance balance, BF16 sensitivity, checkpoint guards and launcher wiring. [PLE tests](../tests/test_ple_static_scale.py)
- **Stopping and saving** — Save the exact-budget final at update 18,310 for a clean run. Preserve interrupted segments and count replay in any Track A attempt. Avoid resuming across different scale settings.
- **Final evaluation and held-out plan** — Full control and candidate have reloaded frozen CE, zero-shot and [control](../evaluate/output/track_a_ple_scale_none_position_bucket_ce.json) / [candidate](../evaluate/output/track_a_ple_scale_d_model_position_bucket_ce.json) position diagnostics. A clean equal-exposure run and instructor-held-out evaluation remain pending for a causal claim.
- **Primary code revisions** — Implementation `39c762ec14ddf901676d3d6f595de5e396eea41d` on base `b91efce5c10ee4cc61797ab78c853934f743faf0`, retained evidence `26c66952bf37dcd1df038e6ed1a22574419df606`. See `_build_ple` in [model.py](../model.py). Exact run and resume revisions are missing locally.
- **Risks and decision** — Final CE improved from **3.009510323405266** to **2.9959704875946045** (Δ **−0.013540**, rounded). At least **268,697,600** targets were replayed. The candidate processed at least **3,268,608,000** targets across attempts, so the full result is promising but inconclusive under strict equal exposure.

## Training commands

The literal historic argv and per-attempt patches are **Missing locally**. These reproduce the recorded configurations via the current launcher. Retain the report for the matching short and full corpora.

```bash
modal run modal_run.py --action prepare --pilot
modal run --detach modal_run.py --action train --pilot --gpu H100 --run-name pilot_ple_scale_none --ple-static-scale none
modal run --detach modal_run.py --action train --pilot --gpu H100 --run-name pilot_ple_scale_d_model --ple-static-scale d_model
modal run --detach modal_run.py --action train --pilot --gpu H100 --run-name pilot_ple_scale_ple_dim --ple-static-scale ple_dim

modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 --run-name track_a_ple_scale_none --ple-static-scale none
modal run --detach modal_run.py --action train --gpu H100 --run-name track_a_ple_scale_d_model --ple-static-scale d_model
```

The recorded three resumes used the same candidate configuration with `--resume latest`. The saved files called `latest.pt` were overwritten as training advanced. Each old resume input's SHA256 is **Missing locally**. The logged positions at restart are 9,000, 10,000 and 10,000 updates. The previous 1,500-update plan can be reproduced with the [matched short schedule](PROPOSAL_HORIZON_LR.md#training-commands) using `--ple-static-scale` and a fresh output directory for each arm.

The earlier 1,500-step plan was superseded by the documented 200-step pilots for `none` and `d_model`. Its planned Linux template is retained here for any resumption of that screen.

```bash
pilot=data/ple_static_scale_1500
python prepare_data.py --out-dir "$pilot" --stage1-tokens 163840000 \
  --decay-tokens 81920000 --mix-start-tokens 116981760
python train.py --data-dir "$pilot" --validate-data-only
for scale in none d_model ple_dim; do
  DATA_DIR="$pilot" OUT_DIR="runs/ple_static_pilot_$scale" \
    STAGE1_TOKENS=163840000 DECAY_TOKENS=81920000 MIX_START_TOKENS=116981760 \
    WARMUP_TOKENS=10000000 bash scripts/train.sh --ple-static-scale "$scale"
done
```

## Experiment ledger

Exact historical launch strings and run revisions/diffs are **Missing locally**. The matching Modal manifest hashes are in the master proposal. Logs preserve the effective arguments and corpus fingerprint. [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol). Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. End-to-end throughput remains unreported. GPU-hours are derived from trainer timestamps. The 200-update pilot scores come from the trainer's frozen validation routine. Standalone pilot scorer JSONs and pilot benchmarks are **Missing locally**.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `pilot_ple_scale_none` | No PLE scale, 200-update control | 1337 | 32,768,000 | 32,768,000 | H100 80GB HBM3 / 0.46723 | 19.29 / 424844.46 | 5.652327239513397 (trainer only) | risultato inconclusivo · control. Match short-schedule diagnostics. |
| `pilot_ple_scale_d_model` | √640 PLE scale, 200-update pilot | 1337 | 32,768,000 | 32,768,000 | H100 80GB HBM3 / 0.18057 | 19.30 / 424330.35 | 5.5953168869018555 (trainer only) | miglioramento · exploratory pilot. Use the full pair with its replay caveat. |
| `track_a_ple_scale_none` | No PLE scale, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 2.41558 | 19.29 / 418650.60 | [3.009510323405266](../evaluate/output/track_a_ple_scale_none_validation_check.json) | risultato inconclusivo · control. Retain as PLE comparator. |
| `track_a_ple_scale_d_model` | √640 PLE scale, full budget | 1337 | 2,999,910,400 | ≥ 3,268,608,000 | H100 80GB HBM3 / ≥ 2.27124 | 19.29 / 429858.86 | [2.9959704875946045](../evaluate/output/track_a_ple_scale_d_model_validation_check.json) | risultato inconclusivo · replayed candidate. Repeat without replay if pursuing PLE. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Zero-shot evidence |
|---|---|---|---|---|
| `pilot_ple_scale_none` | `/vol/data/pilot_32m` | Scratch, zero inherited, no logged resume. | `8c66d8e995c41e05133a5c6f1b11cd7b19e23bac4d7e71c8e07e659810c5b817` | Missing locally |
| `pilot_ple_scale_d_model` | `/vol/data/pilot_32m` | Scratch, zero inherited, no logged resume. | `da4c84be458908666b9a3c2f9610c7cd55467a617fb43cffdeeedc0e25bc7f75` | Missing locally |
| `track_a_ple_scale_none` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `f5c36abad36cb0d80077621b4fa1f757c19b524b2ed8833aafcdbffb07ed18e2` | [Four tasks](../evaluate/output/track_a_ple_scale_none_evaluation.json) |
| `track_a_ple_scale_d_model` | `/vol/data/ultrafineweb_3b` | Scratch then same-run `latest.pt` at 9,000, 10,000 and 10,000. At least 268,697,600 replayed tokens. Historical resume SHAs Missing locally. | `e35290cb00ab0bc3bf92813091ebd143d74a0f7ad424a880777c92c82c9369a5` | [Four tasks](../evaluate/output/track_a_ple_scale_d_model_evaluation.json) |
| `ablation_a2_ple_scale_ple_dim` | `/vol/data/ultrafineweb_3b` | One scratch start at step 0, zero inherited, no logged resume. Fingerprint matches the recovered manifest. | `cd78cd950536356e6bd4b0a770f175416d4b7be9fca7a36ea968ea0db8200db9` (local bytes match the evaluator) | [Four tasks](../evaluate/output/ablation_a2_ple_scale_ple_dim_benchmarks.json) |

A2's trainer interval was 7,862.7601173 seconds from `start` through `complete`. Its standalone CE used batch size 20, and the designated Horizon control standalone CE used batch size 1. The √640 run's lower final CE follows additional replayed exposures. A matched dose comparison and static/context RMS measurements are still needed to evaluate the proposed mechanism. [Recovery ledger](PROPOSAL.md#recovered-run-provenance) · [A2 position buckets](../evaluate/output/ablation_a2_ple_scale_ple_dim_position.json)

### Interrupted segments for `track_a_ple_scale_d_model`

| Start after update | Resume inherited targets | Last logged update | Logged duration (s) | Replay into next segment from logged updates |
|---:|---:|---:|---:|---:|
| 0 | 0 | 9,780 | 3558.220 | ≥ 127,795,200 |
| 9,000 | 1,474,560,000 | 10,430 | 764.123 | ≥ 70,451,200 |
| 10,000 | 1,638,400,000 | 10,430 | 397.754 | ≥ 70,451,200 |
| 10,000 | 1,638,400,000 | 18,310 | 3456.369 | None after completion |

Abrupt-stop tails, interruption cause, previous checkpoint SHA256s and total billed GPU time are **Missing locally**. A logged last update gives a lower bound. Keep interrupted rows and final trajectory rows in the raw evidence.

### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput and checkpoint SHA256 are **Not yet run** in the local record. Planned scratch runs start at zero inherited tokens and expect no restart. Frozen reference hashes follow the common protocol. Prepared manifest file hashes are pending. The linear replay instead requires the recorded 12,817-step root and its missing SHA256.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `pilot_ple_scale_ple_dim` | Partial √64 PLE dose | 1337 | 32,768,000 | Planned / Not yet run. Run with same short corpus for a dose test if pursuing PLE. |
| `ple_static_pilot_none` | Earlier 1,500-step PLE control | 1337 | 245,760,000 | Planned / Not yet run. Superseded by recorded 200-step pilot. |
| `ple_static_pilot_d_model` | Earlier 1,500-step full-scale PLE pilot | 1337 | 245,760,000 | Planned / Not yet run. Superseded by recorded 200-step pilot. |
| `ple_static_pilot_ple_dim` | Earlier 1,500-step partial-scale PLE pilot | 1337 | 245,760,000 | Planned / Not yet run. Deferred. No 1,500-step PLE results on file. |

### Intermediate dose full arm

The `ablation_a2_ple_scale_ple_dim` design uses `--ple-static-scale ple_dim` (√64). Its standalone evaluator records update 18,310, 2,999,910,400 checkpoint targets, and frozen CE **2.9993264749646187** at batch size 20. The evaluator's checkpoint SHA256 is `cd78cd950536356e6bd4b0a770f175416d4b7be9fca7a36ea968ea0db8200db9`. Effective config, seed, actual exposures, replay, corpus fingerprint, job timing, environment, VRAM and throughput are Missing. Archive the trainer logs and checkpoint to interpret it alongside the two earlier PLE arms. [Frozen validation](../evaluate/output/ablation_a2_ple_scale_ple_dim_validation.json) · [Position buckets](../evaluate/output/ablation_a2_ple_scale_ple_dim_position.json) · [Four tasks](../evaluate/output/ablation_a2_ple_scale_ple_dim_benchmarks.json)

The Modal volume also supplied original evaluation logs and small JSONs for `track_a_ple_scale_none` and `track_a_ple_scale_d_model`. Their trainer corpus fingerprint matches the recovered 3B manifest. The pilot pair's trainer fingerprints match the recovered 32M manifest. The full candidate's four recorded starts and at least 268,697,600 replayed targets still govern the exposure comparison. [Manifest hashes](PROPOSAL.md#data-provenance)
