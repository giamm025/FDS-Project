# Track A experiment proposal — Partial RoPE on global layers

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining.
- **Research question** — Does rotating 32 of 64 query/key dimensions in the six global attention layers lower final frozen CE, with gains concentrated at positions 256–2047?
- **Hypothesis and mechanism** — Use interleaved relative rotations on the first 16 pairs in each global head, leaving the other half unrotated. Keep full 64-dimensional RoPE in the 12 local layers, a 256-token local window, the same six global layers and the learned sinks. Relative rotations may help position-sensitive matching while the remaining dimensions preserve unrotated matching. This mechanism is a MiniPLE hypothesis. [Su et al., arXiv:2104.09864v5](https://arxiv.org/abs/2104.09864v5) · [Barbero et al., arXiv:2410.06205v3](https://arxiv.org/abs/2410.06205v3)
- **Metric and falsification** — At 2,999,910,400 targets, compare frozen CE to an otherwise matched NoPE control. Δ ≤ −0.010 nats with consistent gain in positions 256–2047 supports the proposal. Δ ≥ +0.010 or absence of that bucket gain counts against it. Smaller differences are inconclusive. The bucket statistic is indexed by target position within the row and serves as a proxy for access to longer context.
- **Control and treatment** — Change `--global-rope-fraction 0.0` to `0.5`. The causal control is `track_a_control_l4`, trained from scratch on the same corpus and L4 stack. The H100 `track_a_ple_scale_none` has the same data fingerprint and default global NoPE. Use it as exploratory context. Hold seed, FFN, PLE, mixture, optimizer, PR360/WSD and batch geometry fixed.
- **Parameters / expected VRAM** — 146,496,016 total, trainable and deployed, with zero auxiliary parameters and unchanged active use. Global rotary cosine/sine caches are nonlearned. No numerical VRAM prediction was recorded. The measured allocated peak in the full L4 log is 19.25 GiB.
- **Start / data / budget** — Random weights, seed 1337, zero inherited targets. Pilot and full logs show no resume. [Data provenance](PROPOSAL.md#data-provenance) lists both corpora and hashes. The pilot has 200 updates and a 50-update evaluation cadence. The full run follows the 250-update grid, baseline peaks and linear cooldown.
- **GPU allocation and cost** — The observed pilot and full train environments each report one L4. Approved allocation, billing and offline data prep cost are missing locally. The ledger reports training intervals.
- **Pilot, correctness and ablation** — The L4 partial arm completed 200 updates. No matched L4 pilot is recorded. [Partial RoPE tests](../tests/test_partial_rope.py) passed, covering selected rotation dimensions, causality, cache consistency, gradients, resume guards and position-bucket aggregation. A prospective `1.0` full global RoPE arm tests whether retaining an unrotated subspace matters.
- **Stopping and saving** — Pilot ends at 200 updates and full at 18,310, with `final_l3_mix.pt`. Preserve failures, and use only a configuration-compatible resume if interrupted.
- **Final evaluation and held-out plan** — Frozen score, all four zero-shot benchmarks and [position buckets](../evaluate/output/track_a_partial_rope50_position_bucket_ce.json) exist for the full candidate. Score the matched NoPE control with the same evaluator settings and bucket definitions, then run the instructor-held-out check when available.
- **Primary code revisions** — Implementation `dd5182a9150bf8e84dc35d63458a761f137b08d1` and archived evaluation `609a31d5f33bee5022faea4b0220ff994b52b912`. Exact run revision is missing locally. [Implementation](../model.py) · [Position diagnostic](../evaluate/position_bucket_ce.py)
- **Risks and decision** — The full candidate scored **3.002613604068756**, a rounded Δ **−0.006897** against the H100 NoPE comparison. The observation is favorable and inconclusive. Hardware and the missing matched bucket comparison limit the mechanism inference. Retain the candidate as exploratory.

## Training commands

Exact historic outer argv is **Missing locally**. These current Modal commands reproduce the effective configuration and explicitly select L4. Run each prep on CPU before its training jobs.

```bash
modal run modal_run.py --action prepare --pilot
modal run --detach modal_run.py --action train --gpu L4 --pilot --run-name pilot_partial_rope50 --global-rope-fraction 0.5
modal run --detach modal_run.py --action train --gpu L4 --pilot --run-name pilot_rope_nope_l4 --global-rope-fraction 0.0
modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu L4 --run-name track_a_partial_rope50 --global-rope-fraction 0.5
modal run --detach modal_run.py --action train --gpu L4 --run-name track_a_control_l4 --global-rope-fraction 0.0
modal run --detach modal_run.py --action train --gpu L4 --run-name track_a_rope100 --global-rope-fraction 1.0
modal run --detach modal_run.py --action eval --gpu L4 --run-name track_a_partial_rope50
```

The candidate diagnostic reports CE **2.97235009979756** at positions 256–2047. Obtain the same L4 NoPE diagnostic before interpreting a gain by position.

## Experiment ledger

Exact historical launch strings, run revision/diffs and prepared corpus metadata file hashes are **Missing locally** for recorded runs unless stated. Raw Modal `runs/*` directories are **Missing locally** in this checkout (`8a079d4` audit extracted log stats, and a teammate recovery on `origin/main` verified `pilot_partial_rope50` and `track_a_partial_rope50` `env.txt` files: `NVIDIA L4`, driver `620.70.06`, CUDA UMD `13.5`, PyTorch `2.8.0+cu128`, CUDA `12.8`, FlashAttention `2.8.3.post1`, with corpus fingerprints matching the recovered 3B and 32M Modal manifests). [Data hashes and schedule](PROPOSAL.md#data-provenance) · [Timing boundaries](PROPOSAL.md#team-and-common-protocol). Peak is the largest logged allocated value in GiB. Throughput is measured in targets/s over the final logged training window. End-to-end throughput remains unreported. GPU-hours are derived from trainer timestamps. The pilot score comes from trainer validation. Its standalone scorer JSON and pilot benchmarks are **Missing locally**.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `pilot_partial_rope50` | 50% global RoPE, L4 smoke pilot | 1337 | 32,768,000 | 32,768,000 | L4 / 0.44618 | 19.26 / 37936.70 | 5.649263828992844 (trainer only) | risultato inconclusivo. Obtain same-hardware NoPE pilot if reopening. |
| `track_a_ple_scale_none` | No PLE scale, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 2.41558 | 19.29 / 418650.60 | [3.009510323405266](../evaluate/output/track_a_ple_scale_none_validation_check.json) | risultato inconclusivo · control. Retain as PLE comparator. |
| `track_a_partial_rope50` | 50% global RoPE, full budget | 1337 | 2,999,910,400 | 2,999,910,400 | L4 / 20.42265 | 19.25 / 37473.39 | [3.002613604068756](../evaluate/output/track_a_partial_rope50_validation_check.json) | risultato inconclusivo · numerical gain. Evaluate against a matched L4 NoPE control. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Zero-shot evidence |
|---|---|---|---|---|
| `pilot_partial_rope50` | `/vol/data/pilot_32m` | Scratch, zero inherited, no logged resume. | `13bc3f4017726574b9fc8974bdd01832e304cd3bfce1151049dcb932fea5f63e` | Missing locally |
| `track_a_ple_scale_none` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `f5c36abad36cb0d80077621b4fa1f757c19b524b2ed8833aafcdbffb07ed18e2` | [Four tasks](../evaluate/output/track_a_ple_scale_none_evaluation.json) |
| `track_a_partial_rope50` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `3a3f8200b68cc339fe912133b8ae40098e8e0b4fd78985421654493929c027e2` | [Four tasks](../evaluate/output/track_a_partial_rope50_evaluation.json) |

### Planned or deferred runs

For planned rows, consumed tokens, measured GPU-hours, CE, peak VRAM, throughput and checkpoint SHA256 are **Not yet run** in the local record. Planned scratch runs start at zero inherited tokens and expect no restart. Frozen reference hashes follow the common protocol. Prepared manifest file hashes are pending. The linear replay instead requires the recorded 12,817-step root and its missing SHA256.

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `pilot_rope_nope_l4` | L4 NoPE pilot | 1337 | 32,768,000 | Planned / Not yet run. Match the candidate's short hardware and corpus. |
| `track_a_control_l4` | Full L4 ReLU² / NoPE control | 1337 | 2,999,910,400 | Planned / Not yet run. Run only if needed for FFN or RoPE confirmation. |
| `track_a_rope100` | Full global RoPE fraction ablation | 1337 | 2,999,910,400 | Planned / Not yet run. Defer unless reopening the RoPE hypothesis. |
