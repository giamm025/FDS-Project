# Track A experiment proposal — Cosine and square-root cooldown

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A. Both branches inherit a scratch-trained common stem.
- **Research question** — Does changing only the learning-rate decay shape during the last 5,493 updates lower frozen full-vocabulary CE?
- **Hypothesis and mechanism** — Cosine holds the peak longer early in cooldown and approaches zero smoothly late. Square-root lowers the learning rate sooner. With zero-based update `i` and `f=(i−12817)/(5493−1)`, the multipliers are `1−f`, `0.5*(1+cos(pi*f))`, and `1−sqrt(f)` for linear, cosine and square-root respectively.
- **Metric and falsification** — Final frozen CE at update 18,310. Against the same-root linear branch, Δ ≤ −0.010 nats supports a treatment, Δ ≥ +0.010 is a deterioration, and the interval between them is inconclusive. Neither numerical observation against the closest reference clears the threshold.
- **Control and treatment** — The causal control is a linear replay from the same `runs/cooldown_roots/stage1_end.pt` with the same corpus and GPU setup. `pilot_5070ti` is the closest completed linear reference by data fingerprint, optimizer, batch size, activation checkpointing and 1,024-token CE chunk. Its identity as the root is unverified. `track_a_control` is another exploratory reference with a different CE chunk.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, with zero auxiliary parameters. Active computation is unchanged for a given objective phase. Expected memory is comparable by design. Actual allocated peaks are in the ledger.
- **Starting lineage / data** — Logged seed 1337, common root after 12,817 updates and 2,099,937,280 inherited targets, checkpoint SHA256 and original root run **Missing locally**. Full-budget `data/ultrafineweb_3b` and frozen hashes are in [data provenance](PROPOSAL.md#data-provenance). Each completed branch adds 899,973,120 targets on its retained trajectory. No planned repeats.
- **Budget and evaluation grid** — 2,999,910,400 targets at final including the stem. Validate every 250 updates and at final. Both optimizer groups keep baseline peaks and decay shape is the only proposed difference. PR360 switches to full CE at cooldown.
- **GPU allocation and cost** — Prior proposal reports one RTX 5070 Ti (16 GB, WSL2). Hardware capture, approved allocation, root cost and true all-attempt GPU-hours are missing locally. Branch timing in the ledger excludes the root. The first square-root attempt has no logged update and its duration is unknown.
- **Pilot, correctness, ablation** — The same-root linear replay remains planned. [Decay tests](../tests/test_decay_shape.py) passed and cover linear parity, common endpoints, monotonicity and equality before cooldown. Use logged LR against the shape formulas. Cosine is the original schedule candidate, and square-root is the shape-profile ablation.
- **Stopping and saving** — Save `final_l3_mix.pt` at 18,310 updates. Keep the interrupted first square-root attempt and both starts in the evidence.
- **Final evaluation and held-out plan** — Both branches and the closest reference have frozen CE and full zero-shot benchmarks. Use the [common evaluation commands](PROPOSAL.md#final-artifacts-and-reproduction) and the instructor-held-out split when provided.
- **References and code** — `wsd_lr` in [train.py](../train.py), [branch launcher](../scripts/train_branch.sh), and Git implementation `3790216ce32df072f6578576b3b96e6fad94a4b3`. Exact run revisions are missing locally.
- **Risks and decision** — Cosine finished at **3.013065218925476**, square-root at **3.0076755806803703**, and `pilot_5070ti` at **3.008884519338608**. The same-fingerprint exploratory deltas are **+0.004181** and **−0.001209** nats, rounded. Square-root also scores below the historical reference. Shared-root lineage and a matched linear replay are required for an isolated conclusion.

## Training commands

Exact historical outer commands are **Missing locally**. These launcher commands reproduce the logged settings and resume path. `train_branch.sh` forwards the resume and reads `DECAY_SHAPE`. The ordinary launcher uses linear decay and lacks these branch-specific activation and chunk flags. Use the allocated GPU and recover the original root bytes before reproducing the branches.

```bash
root=runs/cooldown_roots/stage1_end.pt
OUT_DIR=runs/pilot_5070ti DECAY_SHAPE=linear bash scripts/train_branch.sh
OUT_DIR=runs/cooldown_cosine DECAY_SHAPE=cosine bash scripts/train_branch.sh --resume "$root"
OUT_DIR=runs/cooldown_sqrt DECAY_SHAPE=sqrt bash scripts/train_branch.sh --resume "$root"
OUT_DIR=runs/cooldown_linear_replay DECAY_SHAPE=linear bash scripts/train_branch.sh --resume "$root"
```

The square-root worker shows two launches from the same root. The first logs Triton autotuning resource errors with no update records. The cause of termination and actual GPU time are **Missing locally**. The second completes. The `pilot_5070ti` log also contains autotuning resource warnings but records full completion. The cooldown CSV ([confronto_cooldown.csv](../runs/confronto_cooldown.csv)) and plot ([confronto_cooldown.png](../runs/confronto_cooldown.png)), along with all three extracted directories and archives (`pilot_5070ti.zip`, `cooldown_cosine.7z`, `cooldown_sqrt.7z`), are present in `runs/`. Note that `runs/pilot_5070ti/stage1_end.pt` has verified SHA256 `5961ca46cd02d737828325726d71c95c80438cb75211e3f06c140b9b063511a0`, while `runs/cooldown_roots/stage1_end.pt` itself remains **Missing locally**. The current [comparison CSV](../evaluate/output/comparison.csv) includes both branches, with the pre-branch curve unobserved in their own logs.

## Experiment ledger

Exact historical launch strings, run revision/diffs and prepared corpus metadata file hashes are **Missing locally** for recorded runs unless stated. Logs preserve the effective arguments and corpus fingerprint. [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol). Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. End-to-end throughput remains unreported. GPU-hours are derived from trainer timestamps. The logged branch interval starts after the shared checkpoint. It excludes the root training and any unlogged time.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| [pilot_5070ti](../runs/pilot_5070ti/metrics.jsonl) | Local linear ReLU² reference, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | RTX 5070 Ti (previous proposal) / 11.03939 | 4.48 / 76532.79 | [3.008884519338608](../evaluate/output/pilot_5070ti_validation_check.json) | risultato inconclusivo · reference. Use as exploratory cooldown comparison. |
| [cooldown_cosine](../runs/cooldown_cosine/metrics.jsonl) | Cosine schedule | 1337 | 2,999,910,400 | 899,973,120 new + 2,099,937,280 inherited | RTX 5070 Ti (previous proposal) / 3.33377 | 4.47 / 76562.81 | [3.013065218925476](../evaluate/output/cooldown_cosine_validation_check.json) | risultato inconclusivo. Recover same-root linear replay. |
| [cooldown_sqrt](../runs/cooldown_sqrt/metrics.jsonl) | Square-root schedule | 1337 | 2,999,910,400 | ≥ 899,973,120 new + 2,099,937,280 inherited | RTX 5070 Ti (previous proposal) / ≥ 3.40790 | 4.46 / 77003.78 | [3.0076755806803703](../evaluate/output/cooldown_sqrt_validation_check.json) | risultato inconclusivo. Recover root and first-attempt cost. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Zero-shot evidence |
|---|---|---|---|---|
| `pilot_5070ti` | `data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `ae1680185dcbd4d31d0f0d37da211c611ab6172bec781d3d82cbb208cced9ddf` | [Four tasks](../evaluate/output/pilot_5070ti_evaluation.json) |
| `cooldown_cosine` | `data/ultrafineweb_3b` | Shared `runs/cooldown_roots/stage1_end.pt` at 12,817, inherited 2,099,937,280. Root SHA256 Missing locally. No further logged restart. | `0ce99a241469fa30c046aef35bd792b20cd624e73c85de4553346da69c98cf4a` | [Four tasks](../evaluate/output/cooldown_cosine_evaluation.json) |
| `cooldown_sqrt` | `data/ultrafineweb_3b` | Same root at 12,817, inherited 2,099,937,280. Root SHA256 Missing locally. Two starts, first with no logged update. See attempt ledger. | `3b28169e92fee8028d47dd6f7e7fb5bf12e3a147df90c02d951300ff95bbdaa8` | [Four tasks](../evaluate/output/cooldown_sqrt_evaluation.json) |

| Attempt | Inherited targets | New exposures | Logged GPU-hours | End state and decision |
|---|---:|---|---|---|
| `cooldown_sqrt` first launch | 2,099,937,280 | No update logged. Exact value Missing locally. | Missing locally | `run fallita` / interrupted before logged progress. Recover process end, exit reason and elapsed time. |
| `cooldown_sqrt` second launch | 2,099,937,280 | 899,973,120 | 3.40790 | Completed. Use as an exploratory branch. |


### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput and checkpoint SHA256 are **Not yet run** in the local record. Planned scratch runs start at zero inherited tokens and expect no restart. Frozen reference hashes follow the common protocol. Prepared manifest file hashes are pending. The linear replay instead requires the recorded 12,817-step root and its missing SHA256.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `cooldown_linear_replay` | Same-root linear branch | 1337 | 899,973,120 new / 2,999,910,400 cumulative | Planned / Not yet run. Recover and hash the root first. |
