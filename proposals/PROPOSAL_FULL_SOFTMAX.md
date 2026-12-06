# Track A experiment proposal — Full-vocabulary softmax throughout training

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Does training against all 32,768 vocabulary classes from the first update lower frozen CE at exactly 2,999,910,400 next-token targets?
- **Hypothesis and mechanism** — The full denominator gives each update gradients against every alternative. The `pr360` control uses restricted candidate sets before cooldown and switches to full vocabulary at cooldown. Changing `--sampled-softmax` to `off` tests whether the earlier exact gradients improve final generalization. Both runs use the same MuonAdamW optimizer and ordinary next-token labels.
- **Metric and falsification** — Use frozen CE from `scripts/evaluate_loss.py` under the [common protocol](PROPOSAL.md#team-and-common-protocol). For this retrospective audit, a candidate-minus-control difference ≤ −0.010 nats is practically favorable, ≥ +0.010 is a deterioration, and values between those bounds are inconclusive. The historical target is reported separately.
- **Control and treatment** — `track_a_control` uses `pr360` with `--full-softmax-at-decay`. `track_a_full_softmax` uses `off` for all updates. Both logs record the same seed, data fingerprint, context, batch geometry, linear WSD, optimizer peaks, BF16, FlashAttention, Liger, activation checkpointing and 2,048-token CE chunks. The recorded `full_softmax_at_decay=true` is inert for `off`. Exact hardware and launch revisions are missing locally.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, with zero auxiliary parameters. Active parameter use follows the same dense decoder and PLE lookup. The training head scores more classes before cooldown. No quantitative VRAM prediction was recorded. The ledger reports logged allocated peaks.
- **Start / data / budget** — Random weights, seed 1337, zero inherited targets. Shared `data/ultrafineweb_3b`, full-budget curriculum, validation grid and frozen hashes are in the [master proposal](PROPOSAL.md#data-provenance). No deliberate re-exposure or resume appears in either run.
- **GPU allocation and cost** — One CUDA device per run is the intended setup. GPU model, UUID, approved allocation, preprocessing cost, and billed hours are missing locally. The ledger gives the recorded training interval in hours.
- **Pilot, correctness and ablation** — No separate bounded full-softmax pilot is documented locally. Check shifted targets and verify exact CE/gradients against dense logits on a tiny batch, then confirm full-vocabulary candidate counts for every candidate update. The current [validation tests](../tests/test_evaluate_loss.py) passed. The training-specific gradient equivalence check for the fused Liger path and a separate transition-point ablation remain pending. The recorded `candidate_min=candidate_max=32768` throughout the candidate is an objective-path check.
- **Stopping and saving** — Stop at update 18,310 and save `final_l3_mix.pt`. Preserve any nonfinite-loss or OOM attempt in the ledger. The two local finals completed.
- **Final evaluation and held-out plan** — Both hashed finals have frozen CE and unlimited zero-shot suites. See the [loading and evaluation commands](PROPOSAL.md#final-artifacts-and-reproduction). Any instructor-held-out score remains pending.
- **References and code** — Objective dispatch in [train.py](../train.py), restricted candidates in [sampled_softmax.py](../sampled_softmax.py), and the full-softmax switch from Git revision `d7aa0e448eadf75abf858b1a42daffd0983acc52`. Exact run checkouts and diffs are missing locally.
- **Risks and decision** — The candidate improved early frozen checkpoints in the [curve](../evaluate/output/comparison.csv) but finished at **3.0122066661715508** versus **3.0099547803401947** for the control (Δ **+0.002252** nats, rounded). This is a numerically worse, inconclusive single-seed result. Keep the treatment in the exploratory report and retain `pr360` as the baseline recipe. Training loss series require separate scales by objective.

## Training commands

The original shell invocation and interpreter path are **Missing locally**. The following worker commands reproduce the effective settings from the two `start.args` records. Select only the allocated device, validate the prepared corpus first and use fresh output directories for any rerun. The historical launcher source is available in Git. Today's `scripts/train.sh` omits historical activation checkpointing and the inert `--full-softmax-at-decay` flag for `off`, so the direct commands preserve those details.

```bash
python train.py --data-dir data/ultrafineweb_3b --validate-data-only

run_full_softmax_comparison() {
  python -u train.py --data-dir data/ultrafineweb_3b --out-dir "runs/$1" \
    --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 \
    --micro-batch 20 --grad-accum 4 --seq-len 2048 --local-window 256 \
    --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 --decay-shape linear \
    --attn flash --loss-backend liger --dtype bf16 --grad-checkpointing --ce-chunk-size 2048 \
    --sampled-softmax "$2" --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs \
    --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337
}
# Recorded configurations, using the original run names for identification.
run_full_softmax_comparison track_a_control pr360
run_full_softmax_comparison track_a_full_softmax off
```

## Experiment ledger

Exact historical launch strings, run revision/diffs and prepared corpus metadata file hashes are **Missing locally** for recorded runs unless stated. Extracted run directories are **Missing locally** (`runs/track_a_control.7z` and `runs/track_a_full_softmax.7z` are archived locally and contain `metrics.jsonl`, `train.log`, `final_l3_mix.pt`, `stage1_end.pt`, `mix_start.pt`, `latest.pt`, `prepare.log`, `status`, `job.lock`, and a teammate's Modal volume also holds final checkpoint files for both arms). Logs preserve the effective arguments, corpus fingerprint (`4fe744660bcb81e8f1f73cfd9bb08df1dd7bcd91b21e72e599bd6847177ffc30`), and preparation confirmations (extracted in the `8a079d4` audit). [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol). Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. End-to-end throughput remains unreported. GPU-hours are derived from trainer timestamps. Both preparations logged successful verification of the prepared frozen tokenizer and validation. The raw training log has 1,832 observations in each arm. The full-softmax run logs all candidate counts as 32,768.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| [track_a_control](../runs/track_a_control.7z) | PR360 before cooldown, full vocabulary during cooldown | 1337 | 2,999,910,400 | 2,999,910,400 | Missing locally / 11.80186 | 4.49 / 67441.70 | [3.0099547803401947](../evaluate/output/track_a_control_validation_check.json) | risultato inconclusivo · control. Use for full-softmax comparison. |
| [track_a_full_softmax](../runs/track_a_full_softmax.7z) | Full vocabulary for all training updates | 1337 | 2,999,910,400 | 2,999,910,400 | Missing locally / 13.17781 | 4.47 / 67474.79 | [3.0122066661715508](../evaluate/output/track_a_full_softmax_validation_check.json) | risultato inconclusivo · numerical deterioration. Retain as negative exploration. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Zero-shot evidence |
|---|---|---|---|---|
| `track_a_control` | `data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `0794d5fc791c285993d9a6be51b1399bda85adcbc4a977d42de46c0647afd2dc` | [Four tasks](../evaluate/output/track_a_control_evaluation.json) |
| `track_a_full_softmax` | `data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `0ee363890537855f751a89b8e1217e4b8f755d9ae28f998f0d100f41b6ad79e6` | [Four tasks](../evaluate/output/track_a_full_softmax_evaluation.json) |
