# Track A experiment proposal — Eight key/value heads

- **Team / track** — [Track A team and scratch protocol](PROPOSAL.md#team-and-common-protocol).
- **Question and hypothesis** — Does giving each query head its own key/value projections improve frozen next-token CE, especially at longer context positions? The single architecture change is `--n-kv-heads 8`, compared with the two-KV-head `horizon_lr_control`. Hold data, training schedule and evaluator settings fixed. The proposed full-run target is a drop of at least 0.010 nats with lower loss in the 512–2047 context buckets. [Experiment design](../Experiments.md)
- **Parameters** — The design predicts 155,343,376 trainable parameters, with 96,583,680 in Muon and 58,759,696 in AdamW. The expected increase of 8,847,360 parameters means this test includes additional capacity. Actual logged counts are Missing. [Parameter, causality and resume checks](../tests/test_n_kv_heads.py)
- **Pilot and budget** — The design calls for scratch seed 1337, a 200-update pilot to check compilation, gradients, memory and checkpoint reload, and a full 18,310-update arm. The intended GPU is an H100. The recorded seed, hardware, allocation, exact command, code revision, corpus fingerprint, replay history, VRAM and trainer intervals are Missing for both runs.

## Experiment ledger

The archived validation JSONs record CUDA BF16, FlashAttention, Liger and batch size 20. Both use the frozen 128 × 2,048 target grid. Checkpoint hashes below are evaluator records. The corresponding checkpoint files and raw trainer logs were absent from the local workspace and the inspected Modal volume.

| Run | Completed update | Checkpoint targets | Actual exposures | Frozen CE | Recorded checkpoint SHA256 | Evaluation evidence |
|---|---:|---:|---|---:|---|---|
| `pilot_200_a3_mha_kv8` | 200 | 32,768,000 | Missing | [5.673532426357269](../evaluate/output/pilot_200_a3_mha_kv8_validation.json) | `102aba193fc467775bb3eef6eabd229184528a7b611b172b9ebb3b3588b37e8b` | [Position buckets](../evaluate/output/pilot_200_a3_mha_kv8_position.json) |
| `ablation_a3_mha_kv8` | 18,310 | 2,999,910,400 | Missing | [2.9841707572340965](../evaluate/output/ablation_a3_mha_kv8_validation.json) | `fba59f92b2b7253afd2bcf75457b4c601aba77eef56b52713e62800279fc7563` | [Position buckets](../evaluate/output/ablation_a3_mha_kv8_position.json) · [Four tasks](../evaluate/output/ablation_a3_mha_kv8_benchmarks.json) |

The full checkpoint has the lowest archived frozen CE among these Track A arms. The existing Horizon control was evaluated at batch size 1. Confirm common evaluator geometry, actual exposure, corpus bytes, and hardware before drawing the matched conclusion. Pilot promotion evidence and instructor-held-out results are Missing. [Common protocol](../docs/PROTOCOL.md)
