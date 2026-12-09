# Historical attempts and cost evidence

The downloaded H100 runs are itemized in the [experiment ledger](experiment_ledger.csv) and [training segments](training_segments.csv). The rows below represent separate historical executions unless a note explicitly refers to a failed attempt preceding a downloaded run. Their identities, configurations and results come from the earlier audits and proposal records. Where reports survive in Git, JSON copies are in `evaluate/archived/`. Their original logs and checkpoints are still with the run owners or Modal workspaces. [Earlier team audit](../../TODO_REPORT.md) · [Recovery inventory](../../MISSING_DATA.md#evidence-to-retrieve)

## Earlier full-budget runs

Each row reports a final checkpoint at 2,999,910,400 trajectory targets and seed 1337. For the two local cooldown branches, GPU time covers only new work after the shared stem. The earlier attempts reused some local run names that also identify later H100 runs in the current download.

| Original run | Setup or change | Frozen CE | Logged trainer GPU-h | Peak allocated GiB | Final targets/s | Outcome |
|---|---|---:|---:|---:|---:|---|
| `track_a_control` | Historical local PR360 control with activation checkpointing | [3.009955](../evaluate/archived/track_a_control_validation_check.json) | 11.80186 | 4.49 | 67,442 | Historical control |
| `track_a_full_softmax` | Historical local all-vocabulary treatment with activation checkpointing | [3.012207](../evaluate/archived/track_a_full_softmax_validation_check.json) | 13.17781 | 4.47 | 67,475 | Slight increase in CE, inconclusive |
| `pilot_5070ti` | Reported RTX 5070 Ti linear reference, full-budget despite its name | [3.008885](../evaluate/archived/pilot_5070ti_validation_check.json) | 11.03939 | 4.48 | 76,533 | Historical reference, stem identity to branches unverified |
| `cooldown_cosine` (local) | Cosine cooldown, inherited 2,099,937,280 targets | [3.013065](../evaluate/archived/cooldown_cosine_validation_check.json) | 3.33377 | 4.47 | 76,563 | Slight increase in CE, inconclusive |
| `cooldown_sqrt` (local) | Square-root cooldown, inherited 2,099,937,280 targets | [3.007676](../evaluate/archived/cooldown_sqrt_validation_check.json) | ≥3.40790 | 4.46 | 77,004 | Slight reduction, unlogged first-attempt cost |
| `track_a_partial_rope50` | L4 global attention with 50% rotary | [3.002614](../evaluate/archived/track_a_partial_rope50_validation_check.json) | 20.42265 | 19.25 | 37,473 | Exploratory across hardware |
| `track_a_swiglu_d2048` | L4 SwiGLU FFN, width 2,048 | [3.013540](../evaluate/archived/track_a_swiglu_d2048_validation_check.json) | 21.66157 | 19.26 | 35,606 | Slight increase versus exploratory control |

## Completed engineering and systems pilots

The 200-update rows represent 32,768,000 targets on the retained trajectory. The 1,500-update rows represent 245,760,000 targets under a shorter schedule. The logged seed is 1337. CE comes from trainer validation unless noted.

| Run | Purpose | GPU | CE | Logged trainer GPU-h | Peak allocated GiB |
|---|---|---|---:|---:|---:|
| `pilot_200_a3_mha_kv8` | Full MHA engineering, resumed at step 150 | H100 | [5.673532](../evaluate/archived/pilot_200_a3_mha_kv8_validation.json), standalone | ≥0.33965 | 21.00 |
| `pilot_200_a4_ple_pre_norm` | PLE pre-norm engineering | H100 | [5.217236](../evaluate/archived/pilot_200_a4_ple_pre_norm_validation.json), standalone | 0.45474 | 19.29 |
| `pilot_ple_scale_none` | Static PLE engineering control | H100 | 5.652327 | 0.46723 | 19.29 |
| `pilot_ple_scale_d_model` | √640 PLE scaling engineering | H100 | 5.595317 | 0.18057 | 19.30 |
| `pilot_partial_rope50` | Partial global RoPE engineering | L4 | 5.649264 | 0.44618 | 19.26 |
| `pilot_swiglu` | SwiGLU engineering | L4 | 5.715727 | 0.44089 | 19.26 |
| `horizon_lr_pilot_control` | Short LR control | H100 | 3.587785 | 0.33410 | 19.30 |
| `horizon_lr_pilot_x1_5` | Short 1.5× joint peak | H100 | 3.513129 | 0.30826 | 19.29 |
| `horizon_lr_pilot_x2_5` | Short 2.5× joint peak | H100 | 3.464899 | 0.34195 | 19.29 |
| `horizon_lr_pilot_x4` | Short 4× joint peak | H100 | 3.445844 | 0.35718 | 19.29 |
| `gpu_bench_l4` | Short baseline timing | L4 | 5.653126 | 0.41959 | 19.25 |
| `gpu_bench_a10` | Short baseline timing | A10 | 5.653289 | 0.28339 | 19.25 |
| `gpu_bench_l40s` | Short baseline timing | L40S | 5.652790 | 0.27114 | 19.25 |
| `gpu_bench_a100_40gb` | Short baseline timing | A100 40GB | 5.652316 | 0.26672 | 19.25 |
| `gpu_bench_h100` | Short baseline timing | H100 | 5.652482 | 0.16336 | 19.30 |

The [Horizon proposal](../../proposals/PROPOSAL_HORIZON_LR.md) records the short-run peaks, corpus fingerprint and timing. The [master proposal](../../proposals/PROPOSAL.md#modal-gpu-benchmark--cost-pilots) records the cost-benchmark throughput and estimated rates. The pilot CE series are useful for engineering and cost history, with final model selection based on the full-budget records.

## Failed and interrupted executions

| Execution | Observed outcome | Missing records |
|---|---|---|
| Local square-root cooldown, first launch | Start recorded with no logged update | Last timestamp, exit reason and any unlogged work |
| Initial H100 SwiGLU, app `ap-WIEQaUg1kDp5B36J59ZyUX` | Stopped at step 30 with a cancellation or failure error | Function lifetime, exit details and cost |
| Earliest A3 MHA pilot attempt | Relaunched from its step-150 checkpoint | First-attempt tail, exit reason and resume-source SHA |
| 4× Muon-only full run | Restarted at step 12,000 after observed work through step 12,730 | Old resume-input hash, unlogged tail and total replay |
| √640 PLE full run | Three resumes at steps 9,000, 10,000 and 10,000 | Old resume-input hashes, unlogged tails and total replay |
| Predecessor of `track_a_partial_rope50_h100_retry1` | Existing retry completed, earlier job status unknown | Confirm whether an earlier attempt ran and recover its record if present |

The two replayed full runs and all of their observed segments are already in the downloaded subtotal. Append any recovered segments by matching job ID and timestamps before adding duration. For unrun plans and omitted pilot benchmark suites, consult the [pending-run disposition](../../MISSING_DATA.md#pending-runs-evaluations-and-pilots).
