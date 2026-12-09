# Track A experiment proposal — Partial RoPE on global layers

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Does rotating 32 of 64 query/key dimensions in the six global attention layers lower final frozen CE, with gains concentrated at positions 256–2047?
- **Hypothesis and mechanism** — Use interleaved relative rotations on the first 16 pairs in each global head, leaving the other half unrotated. Keep full 64-dimensional RoPE in the 12 local layers, a 256-token local window, the same six global layers and the learned sinks. Relative rotations may help position-sensitive matching while the remaining dimensions preserve unrotated matching. This mechanism is a MiniPLE hypothesis. [Su et al., arXiv:2104.09864v5](https://arxiv.org/abs/2104.09864v5) · [Barbero et al., arXiv:2410.06205v3](https://arxiv.org/abs/2410.06205v3)
- **Metric and falsification** — At 2,999,910,400 targets, compare frozen CE to an otherwise matched NoPE control. Δ ≤ −0.010 nats with consistent gain in positions 256–2047 supports the proposal. Δ ≥ +0.010 or absence of that bucket gain counts against it. Smaller differences are inconclusive. The bucket statistic is indexed by target position within the row and serves as a proxy for access to longer context.
- **Control and treatment** — The downloaded H100 `baseline` is the NoPE control. The H100 `partial_rope50` treatment changes `--global-rope-fraction` from 0.0 to 0.5. Both logs share the corpus fingerprint, seed, batch geometry, FFN, PLE, optimizer, PR360/WSD and H100 class. The earlier L4 candidate is a historical screen.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed parameters, zero auxiliary parameters, and unchanged active use. Global rotary cosine/sine caches are nonlearned. The downloaded H100 candidate and control each peaked at 19.30 GiB allocated.
- **Start / data / budget** — Both downloaded runs start from random weights at seed 1337 and log one complete segment through update 18,310. The earlier 200-step L4 pilot used a 50-update evaluation cadence. [Data provenance](PROPOSAL.md#data-provenance)
- **GPU allocation and cost** — Both downloaded full runs used one NVIDIA H100 80GB HBM3. Prior pilot and full candidate records report one L4 each. Approved allocation, billing and offline preparation costs are open.
- **Pilot, correctness and ablation** — The historical 200-update L4 partial arm served as an engineering check. [Partial RoPE tests](../tests/test_partial_rope.py) passed for rotation dimensions, causality, cache consistency, gradients, resume guards and bucket aggregation. A 100% rotary arm would test the contribution of the unrotated subspace.
- **Stopping and saving** — Pilot ends at 200 updates and full at 18,310, with `final_l3_mix.pt`. Preserve failures, and use only a configuration-compatible resume if interrupted.
- **Final evaluation and held-out plan** — Both H100 finals have batch-20 frozen CE, position buckets and unlimited zero-shot reports. Use their position comparison below. Instructor-held-out evaluation awaits the split.
- **Primary code revisions** — Implementation `dd5182a9150bf8e84dc35d63458a761f137b08d1` and archived evaluation `609a31d5f33bee5022faea4b0220ff994b52b912`. Exact run revision is missing locally. [Implementation](../model.py) · [Position diagnostic](../evaluate/position_bucket_ce.py)
- **Risks and decision** — The H100 comparison is favorable on frozen CE and inconclusive under the 0.010-nat rule. Benchmark average is lower. The bucket comparison is a position diagnostic, with the largest benefit in the 256–511 range. The result remains exploratory.

## Experiment ledger

All rows used one NVIDIA H100 80GB HBM3, seed `1337`, and the same logged [training-data fingerprint](PROPOSAL.md#data-provenance). The checkpoints for these rows are at update `18,310` and represent trajectories of `2,999,910,400` targets. The exposure and GPU-hour columns cover the observed trainer segments. Timing ends at completion or the last logged event of an interrupted segment. Checkpoint hashes and original run paths are in the [artifact index](PROPOSAL.md#checkpoint-and-run-index).

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/metrics.jsonl) · ReLU² / NoPE / PR360 / linear control | [3.007856965](../submission/runs/baseline/validation_check.json) (20) | 20.243970 | 2,999,910,400 | 2.01642 | 19.30 | 422,537 |
| [partial_rope50](../submission/runs/partial_rope50/metrics.jsonl) · 50% global RoPE | [3.000301622](../submission/runs/partial_rope50/validation_check.json) (20) | 20.091596 | 2,999,910,400 | 2.12244 | 19.30 | 425,731 |

The downloaded H100 run is `track_a_partial_rope50_h100_retry1`. Its retained log starts from scratch and completes without a resume. A possible earlier attempt needs the original Modal record. Partial RoPE is below the H100 NoPE baseline at **all 74** checks and ends **−0.007555** nats lower. Positions 256–2047 gain **0.007828** nats, with the largest bucket gain at 256–511 (**0.012291**). The final CE change is below the 0.010-nat practical threshold. The benchmark average falls from **44.192% to 43.707%**.

### Validation curves

These values come from the trainer at microbatch 20. The cooldown boundary is step `12,817` at `2,099,937,280` targets. [Comparison CSV](../evaluate/output/comparison.csv) · [Full curves and cooldown zoom](../evaluate/output/comparison.png)

| Run | Points | 1,500 | 12,750 | 13,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 74 | 3.689929 | 3.188957 | 3.156509 | 3.008138 | 3.007857 |
| `partial_rope50` | 74 | 3.685359 | 3.181477 | 3.148858 | 3.000552 | 3.000302 |

### Position-bucket CE

| Run | 0–255 | 256–511 | 512–1023 | 1024–2047 | 256–2047 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/position_bucket_ce.json) | 3.216363 | 3.017374 | 2.977498 | 2.968530 | 2.978070 |
| [partial_rope50](../submission/runs/partial_rope50/position_bucket_ce.json) | 3.210714 | 3.005083 | 2.967139 | 2.963084 | 2.970243 |

### Zero-shot benchmarks

Accuracy is in percent. `Avg4` averages HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, and ARC-Challenge `acc_norm`. Every linked JSON covers the unlimited four-task suite with zero truncated requests and records task revisions, sample counts, and standard errors.

| Run | HellaSwag `acc` / `acc_norm` | PIQA `acc` / `acc_norm` | ARC-Easy `acc` / `acc_norm` | ARC-Challenge `acc` / `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../submission/runs/baseline/evaluation.json) | 29.606 / 33.091 | 64.581 / 63.547 | 52.988 / 47.896 | 23.294 / 26.109 | 44.192 |
| [partial_rope50](../submission/runs/partial_rope50/evaluation.json) | 29.506 / 33.041 | 63.493 / 62.840 | 52.441 / 46.801 | 23.549 / 25.853 | 43.707 |

### Historical L4 evidence and scope

`pilot_partial_rope50` logged trainer CE **5.649263828992844** and **0.44618** trainer GPU-hours. `track_a_partial_rope50` finished at **3.002613604068756**, with **20.42265** trainer GPU-hours and **44.007%** Avg4. These are separate L4 runs from the H100 candidate. The earlier full-run reports are in Git `cf07bb1^` and the raw directories may be on Modal.

Remove the L4 NoPE pilot and full control from the current plan. A corresponding L4 pair matters only for an L4-specific claim. The H100 NoPE comparison is already available. Defer `track_a_rope100` and the old L4 pilot evaluations. [Remaining evidence and decisions](../MISSING_DATA.md)

## Reproduction

The downloaded H100 logs record the effective arguments. Exact launch records are open. This [launcher](../modal_run.py) example uses fresh directories and the existing verified corpus.

```bash
modal run --detach modal_run.py --action train --gpu H100 --run-name reproduce_nope --global-rope-fraction 0.0 --seed 1337
modal run --detach modal_run.py --action train --gpu H100 --run-name reproduce_rope50 --global-rope-fraction 0.5 --seed 1337
```
