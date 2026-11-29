# Track A — Horizon-scaled peak learning rates

The historical 3B and 50B runs used the same AdamW and Muon peaks (`6e-4` and `8e-4`) for 18,310 and 305,175 updates respectively. A larger step may improve learning within the shorter horizon. It also increases cumulative decoupled weight decay on the Muon group. The experiment tests their combined effect. [3B log](../baselines/3b/metrics.jsonl) · [50B log](../baselines/50b/metrics.jsonl)

In the 3B log, zero of 1,830 sampled gradient norms after step 10 exceeded the clip threshold of 1.0. Muon weight RMS rose from 0.01455 to a peak of 0.05881 and ended at 0.05605. These observations motivate testing a higher peak. Final validation CE determines whether it helped.

**Primary test.** At exactly 2,999,910,400 next-token targets, compare the candidate's frozen full-vocabulary CE against a fresh 1× control on the same reconstructed bytes. A decrease of at least 0.010 nats with stable gradients supports the hypothesis. A smaller decrease or persistent gradient spikes would count against it. The historical CE of 3.0081611946225166 is a separate reference.

**Controls.** Start every arm from random weights at seed 1337. Keep the 146,496,016-parameter model, batch geometry (20 × 4 × 2048), data order, PR360 schedule, linear cooldown, weight decay, and validation grid fixed within each comparison. Evaluate every 250 updates and at the final step on the first 128 × 2048 frozen targets. The two flags set absolute peaks. Scaling both by the same factor preserves their ratio. A Muon-only arm at the same Muon peak isolates the additional effect of scaling AdamW.

## Experiment ledger

All rows are planned. Rank 1 has consumed zero training tokens and zero GPU-hours. The source base is `f597f29ba81ef265e31cb9289bdab4e749ab5097` plus the launcher and test changes accompanying this proposal. Each arm starts without a checkpoint or inherited tokens.

CPU preflight passed the starter check, all 55 unit tests, frozen artifact verification (`--checkpoints none`), and `--validate-data-only` for the local 3B corpus. Its `metadata.json` SHA256 was `d7b59a11f3b6755bdf9fb6cd882a4614de0060583c35f30ee5528c7959a68107`. Pilot data preparation and GPU measurements are pending.

| Arm | AdamW peak | Muon peak | Planned tokens per arm | Decision |
|---|---:|---:|---:|---|
| Pilot control | 6e-4 | 8e-4 | 245,760,000 | Establish the matched pilot CE |
| Pilot 1.5× | 9e-4 | 1.2e-3 | 245,760,000 | Compare stability and final pilot CE |
| Pilot 2.5× | 1.5e-3 | 2e-3 | 245,760,000 | Same comparison |
| Pilot 4× | 2.4e-3 | 3.2e-3 | 245,760,000 | Same comparison at the upper stress point |
| Full control | 6e-4 | 8e-4 | 2,999,910,400 | Establish the matched full-budget CE |
| Full joint candidate | Selected pilot's AdamW peak | Selected pilot's Muon peak | 2,999,910,400 | Test the 0.010-nat criterion |
| Muon-only ablation | 6e-4 | Selected candidate's Muon peak | 2,999,910,400 | Compare with both control and joint candidate |

## Reproduction on the allocated Linux GPU

Use the environment in `docs/SETUP.md` and export `GPU_ID` with the assigned device index before training. The following CPU preparation uses a separate directory because the trainer checks the mix boundary against the prepared metadata. Reuse those bytes for every pilot. The 714 L2-only updates leave 286 stable mixed updates, which complete the eight-microbatch mixture cycle. The first 1,000 updates include the standard 62-update warmup. The remaining 500 cool down to zero.

```bash
pilot=data/horizon_lr_1500
python prepare_data.py --out-dir "$pilot" --stage1-tokens 163840000 \
  --decay-tokens 81920000 --mix-start-tokens 116981760
python train.py --data-dir "$pilot" --validate-data-only

run_pilot() {
  DATA_DIR="$pilot" OUT_DIR="runs/horizon_lr_pilot_$1" \
    STAGE1_TOKENS=163840000 DECAY_TOKENS=81920000 MIX_START_TOKENS=116981760 \
    WARMUP_TOKENS=10000000 bash scripts/train.sh --lr "$2" --muon-lr "$3"
}
run_pilot control 6e-4 8e-4
run_pilot x1_5    9e-4 1.2e-3
run_pilot x2_5    1.5e-3 2e-3
run_pilot x4      2.4e-3 3.2e-3
```

Read `metrics.jsonl` for each arm. Compare full-vocabulary validation CE at steps 1,000, 1,250, and 1,500. Compare `muon_weight_rms` and the fraction of **logged** pre-clip `grad_norm` values above 1.0, especially during warmup and softmax transitions. The launcher samples these norms at the first update and every ten updates. Stop an unstable arm on a nonfinite gradient, preserve its log and cost, and exclude arms with persistent spikes from promotion. Advance the stable candidate with the lowest final pilot CE only if it beats the pilot control. Pilot CE screens candidates for the full-budget test.

For example, if 2.5× wins, the full-budget commands below reproduce the control, candidate and Muon-only ablation. For another winner, substitute its table values and run names. Run from the standard full-budget environment using the same prepared `data/ultrafineweb_3b` directory in all three arms. Resume an interrupted arm with its original peaks, data directory and token budgets and `--resume <its-latest.pt>`.

```bash
OUT_DIR=runs/horizon_lr_control bash scripts/train.sh --lr 6e-4 --muon-lr 8e-4
OUT_DIR=runs/horizon_lr_x2_5 bash scripts/train.sh --lr 1.5e-3 --muon-lr 2e-3
OUT_DIR=runs/horizon_lr_muon_x2_5 bash scripts/train.sh --lr 6e-4 --muon-lr 2e-3
```

Keep each data directory's `metadata.json` and record the SHA256 of its tokenizer and packed files. The frozen validation SHA256 is `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` and the tokenizer SHA256 is `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`. Record each run's command, patch, hardware, GPU-hours, replayed exposures and checkpoint SHA256 with its raw log. Score each full-budget checkpoint with `scripts/evaluate_loss.py --batch-size 20` and the four-task suite per `docs/SETUP.md`. Use `templates/result.json` and `templates/REPORT.md` for measured results.
