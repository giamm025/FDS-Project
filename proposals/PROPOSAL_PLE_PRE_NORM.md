# Track A experiment proposal — PLE injection pre-norm

- **Team / track** — [Track A team and scratch protocol](PROPOSAL.md#team-and-common-protocol).
- **Question and hypothesis** — Does normalizing the input to the PLE gate and removing the branch's output RMSNorm improve learning? The change is `--ple-pre-norm` against `horizon_lr_control`. The hypothesis is that smaller PLE updates at initialization and lower gate saturation improve training. The proposed full-run threshold is a drop of at least 0.010 nats. A 200-update pilot tests stability and checkpoint reload, with step-0 CE and gate/projection RMS to check the mechanism. [Experiment design](../Experiments.md)
- **Parameters and allocation** — Replacing one width-640 RMSNorm per layer with another preserves the expected 146,496,016 parameters. The expected groups are Muon 87,736,320 and AdamW 58,759,696. Actual logged counts are Missing. Scratch seed 1337 and one H100 were planned. The recorded seed, hardware, allocation, effective command, revision, corpus fingerprint, replay history, VRAM and timing are Missing. [Parity, gradients and resume checks](../tests/test_ple_pre_norm.py)

## Experiment ledger

The archived validation JSONs record CUDA BF16, FlashAttention, Liger and batch size 20 on the frozen 128 × 2,048 target grid. Checkpoint hashes below are evaluator records. The corresponding checkpoint files and raw trainer logs were absent from the local workspace and the inspected Modal volume.

| Run | Completed update | Checkpoint targets | Actual exposures | Frozen CE | Recorded checkpoint SHA256 | Evaluation evidence |
|---|---:|---:|---|---:|---|---|
| `pilot_200_a4_ple_pre_norm` | 200 | 32,768,000 | Missing | [5.217235580086708](../evaluate/output/pilot_200_a4_ple_pre_norm_validation.json) | `f2289b2150550c8eb74d0ad53f9bb3dc075341295f8050564e26706b8bcfd24d` | [Position buckets](../evaluate/output/pilot_200_a4_ple_pre_norm_position.json) |
| `ablation_a4_ple_pre_norm` | 18,310 | 2,999,910,400 | Missing | [2.9980889037251472](../evaluate/output/ablation_a4_ple_pre_norm_validation.json) | `60e00ccc0c44de0cb8778d39d8ca55631fc008dcfe3bd0b081435bbde0c78572` | [Position buckets](../evaluate/output/ablation_a4_ple_pre_norm_position.json) · [Four tasks](../evaluate/output/ablation_a4_ple_pre_norm_benchmarks.json) |

Step-0 CE and start/end per-layer `ple_gate_rms_by_layer` and `ple_out_proj_rms_by_layer` summaries are Missing for both runs. The current Modal launcher requests `--eval-at-start` for this pilot. Recover the actual trainer events to confirm it was used and compute the min, mean and max across layers. The full CE is numerically lower than the archived batch-1 control. Confirm common evaluator geometry, actual exposure and a shared corpus before applying the threshold. Instructor-held-out evidence is Missing. [Common protocol](../docs/PROTOCOL.md)
