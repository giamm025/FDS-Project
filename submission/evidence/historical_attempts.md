# Historical attempts and cost evidence

The Modal H100 runs are itemized in the [experiment ledger](experiment_ledger.csv) and [training segments](training_segments.csv). The rows below summarize separate Modal engineering pilots, multi-GPU benchmark cost pilots, and failed or interrupted H100 executions recorded in proposal and audit logs.

## Completed engineering and systems pilots

The 200-update rows represent 32,768,000 targets on the retained trajectory. The 1,500-update rows represent 245,760,000 targets under a shorter schedule. All pilots ran on Modal (with engineering and LR screening pilots on NVIDIA H100 80GB HBM3) at logged seed 1337. CE comes from trainer validation unless noted.

| Run | Purpose | GPU | CE | Logged trainer GPU-h | Peak allocated GiB |
|---|---|---|---:|---:|---:|
| `pilot_200_a3_mha_kv8` | Full MHA engineering, resumed at step 150 | Modal H100 | [5.673532](../runs/pilot_200_a3_mha_kv8/validation_check.json), standalone | ≥0.33965 | 21.00 |
| `pilot_200_a4_ple_pre_norm` | PLE pre-norm engineering | Modal H100 | [5.217236](../runs/pilot_200_a4_ple_pre_norm/validation_check.json), standalone | 0.45474 | 19.29 |
| `pilot_ple_scale_none` | Static PLE engineering control | Modal H100 | 5.652327 | 0.46723 | 19.29 |
| `pilot_ple_scale_d_model` | √640 PLE scaling engineering | Modal H100 | 5.595317 | 0.18057 | 19.30 |
| `horizon_lr_pilot_control` | Short LR control | Modal H100 | 3.587785 | 0.33410 | 19.30 |
| `horizon_lr_pilot_x1_5` | Short 1.5× joint peak | Modal H100 | 3.513129 | 0.30826 | 19.29 |
| `horizon_lr_pilot_x2_5` | Short 2.5× joint peak | Modal H100 | 3.464899 | 0.34195 | 19.29 |
| `horizon_lr_pilot_x4` | Short 4× joint peak | Modal H100 | 3.445844 | 0.35718 | 19.29 |
| `gpu_bench_a10` | Short baseline timing | Modal A10 | 5.653289 | 0.28339 | 19.25 |
| `gpu_bench_l40s` | Short baseline timing | Modal L40S | 5.652790 | 0.27114 | 19.25 |
| `gpu_bench_a100_40gb` | Short baseline timing | Modal A100 40GB | 5.652316 | 0.26672 | 19.25 |
| `gpu_bench_h100` | Short baseline timing | Modal H100 | 5.652482 | 0.16336 | 19.30 |

The [Horizon proposal](../../proposals/PROPOSAL_HORIZON_LR.md) records the short-run peaks, corpus fingerprint and timing. The [master proposal](../../proposals/PROPOSAL.md#modal-gpu-benchmark--cost-pilots) records the cost-benchmark throughput and estimated rates. The pilot CE series are useful for engineering and cost history, with final model selection based on the full-budget Modal H100 records.

## Failed and interrupted executions

| Execution | Observed outcome | Missing records |
|---|---|---|
| Initial H100 SwiGLU, app `ap-WIEQaUg1kDp5B36J59ZyUX` | Stopped at step 30 with a cancellation or failure error | Function lifetime, exit details and cost |
| Earliest A3 MHA pilot attempt | Relaunched from its step-150 checkpoint | First-attempt tail, exit reason and resume-source SHA |
| 4× Muon-only full run | Restarted at step 12,000 after observed work through step 12,730 | Old resume-input hash, unlogged tail and total replay |
| √640 PLE full run | Three resumes at steps 9,000, 10,000 and 10,000 | Old resume-input hashes, unlogged tails and total replay |
| Predecessor of `track_a_partial_rope50_h100_retry1` | Existing retry completed, earlier job status unknown | Confirm whether an earlier attempt ran and recover its record if present |

The two replayed full runs and all of their observed segments are already in the downloaded subtotal. Append any recovered segments by matching job ID and timestamps before adding duration.
