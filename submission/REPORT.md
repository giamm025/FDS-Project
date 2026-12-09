# Track A report — Which optimizer group benefits from a higher learning rate at 3B tokens?

Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213), Francesco Giammaria (2108040)

## Question and claim

Can MiniPLE learn more from exactly **2,999,910,400** next-token targets by raising the AdamW peak while keeping Muon at its original setting? The selected run, `horizon_lr_adamw_x4`, reached **2.9891551434993744** full-vocabulary validation CE. The matched `horizon_lr_control` measured **3.008138969540596** at the same batch size. The difference is **−0.018984 nats**, clearing the proposal's 0.010-nat practical threshold at the same parameter count and logged exposure. The comparison uses one seed on the public development set and one Modal H100 per run. Course acceptance of the H100 evidence remains open. [AdamW proposal](../proposals/PROPOSAL_ADAM.md) · [Candidate score](runs/horizon_lr_adamw_x4/validation_check.json) · [Matched control recheck](evaluate/recheck/horizon_lr_control_bs20_validation.json)

## Method

The shorter training horizon motivated testing which optimizer group benefits from a higher peak. The comparison raises AdamW from **0.0006 to 0.0024**, leaving Muon at **0.0008**. AdamW updates the embeddings, PLE lookup, normalization gains and attention sinks with zero weight decay. Muon updates the hidden matrices with weight decay 0.1. Our hypothesis was that increasing the AdamW step size would help the 3B run while preserving the original Muon update and decay. The ablation compares **4× AdamW / 1× Muon** with **4× AdamW / 4× Muon**. It tests the whole Muon peak change at fixed AdamW, including its effect on the amount of weight decay. [Optimizer implementation](../muon.py) · [Horizon proposal](../proposals/PROPOSAL_HORIZON_LR.md)

| Quantity | Matched control and selected candidate |
|---|---:|
| Total, trainable, and deployed parameters | 146,496,016 each |
| Muon / AdamW parameters | 87,736,320 / 58,759,696 |
| Active per token under the dense plus one PLE row convention | 108,748,432 |
| Auxiliary parameters and prediction targets | 0 |
| Seed / inherited training targets / logged replay | 1337 / 0 / 0 |
| Context / vocabulary | 2,048 / 32,768 |
| Batch geometry | 20 sequences × 4 microbatches × 2,048 targets |
| Effective batch / updates | 163,840 targets / 18,310 |
| Warmup / cooldown | 62 updates / 5,493 updates of linear decay |

Both runs start from random weights and log the same architecture, data fingerprint, mixture, validation grid and CUDA BF16 stack. Group peaks follow warmup, a stable phase, and linear cooldown starting after update 12,817. PR360 scores 10,240 and then 14,336 candidates before switching to full softmax for cooldown. The primary metric uses full-vocabulary ordinary next-token CE over all **262,144** frozen targets in the first **128 × 2,048** causal rows. The trainer validates every 250 updates and at the final checkpoint. The standalone selected pair uses batch 20, CUDA BF16, FlashAttention and Liger. The historical 3B CE is **3.0081611946225166** on the same frozen evaluation, with different training slices. [Protocol](../docs/PROTOCOL.md) · [Candidate logs](runs/horizon_lr_adamw_x4/metrics.jsonl) · [Control logs](runs/horizon_lr_control/metrics.jsonl) · [Historical 3B metadata](../baselines/3b/evaluation_metadata.json)

### Data and provenance

The worker logs identify the packed corpus as `/vol/data/ultrafineweb_3b`. The logged metadata fingerprint is `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`, and the recovered metadata file hash was `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`. The preparation uses English Ultra-FineWeb L2 at `02c85641e3d19a854be2e09139c25adaa9518063` and Ultra-FineWeb-L3 QA and multi-style synthetic at `bc3b1ba986fcaef6871b9790a413b16267c2de0f`. The curriculum starts with L2 only, switches at **1,499,955,200** targets to 75/12.5/12.5% L2/QA/style, and at **2,099,937,280** targets to 50/25/25%. This gives total exposures of 2,399,928,320 L2 and 299,991,040 for each L3 source. A read-only check on December 8 verified the four live training shard SHA256s, metadata, tokenizer and validation against the expected values. [Data hashes and pinned preparation](../proposals/PROPOSAL.md#data-provenance) · [Preparation code](../prepare_data.py)

The teammate independently reports matching the live training shard, validation and tokenizer SHA256s in `pierbattisti-2114213`, the storage workspace for the selected control. The original training workspace `filo-pierbatti3` had byte-identical metadata, with its live shard rehash unavailable because that workspace was paused. [Teammate corpus evidence](evidence/modal/teammate_2026-12-08/PROVENANCE.md#corpus-evidence-and-remaining-overlap-work)

**Validation and benchmark overlap.** Exact packed-token matching confirmed that 15 validation span occurrences overlap the verified training prefixes used by AdamW-only, with the same per-shard exposures logged for both Horizon comparators. These spans cover **8,987 of the 262,144 scored targets (3.43%)**. A separate 16-token passage screen flagged **21 of 357** eligible validation spans. The two counts may overlap. The screen found at least one matching passage in **39 HellaSwag, 3 PIQA, 3 ARC-Easy and 1 ARC-Challenge** item. These are passage matches and can include boilerplate. The official frozen scores remain as measured, and the overlap limits generalization claims. [Exact corpus audit](evidence/modal/mercuri-2145783/horizon_lr_adamw_x4/CORPUS_AUDIT.md) · [Passage audit scope and results](evidence/PASSAGE_AUDIT.md)

The packaged validation SHA256 is `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`. The tokenizer SHA256 is `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`. Both match the manifests and the selected evaluation reports. [Frozen asset manifest](../baselines/validation/manifest.json) · [Package SHA256s](SHA256SUMS)

## Results

### Equal-token comparison

CE and deltas are in nats. The control column identifies the comparator for each row. “Targets” includes the inherited stem for each cooldown branch and observed replay where logged. Trainer GPU-hours count each branch's **new** work. The original audits give lower bounds for the interrupted runs. The joint and Muon-only rows use their archived batch-1 standalone CE. Their batch-20 trainer endpoints agree at the precision displayed. [Full machine-readable ledger](evidence/experiment_ledger.csv) · [Attempt segments](evidence/training_segments.csv)

| Run | Change | Family control | Targets | Final CE ↓ | Δ CE | Parameters | Trainer GPU-h | Decision |
|---|---|---|---:|---:|---:|---:|---:|---|
| `horizon_lr_control` | AdamW 1× / Muon 1× | `horizon_lr_control` | 2,999,910,400 | 3.008139 | — | 146,496,016 | 1.91754 | Matched control |
| `horizon_lr_adamw_x4` | AdamW 4× / Muon 1× | `horizon_lr_control` | 2,999,910,400 | 2.989155 | −0.018984 | 146,496,016 | 2.08744 | Selected improvement |
| `horizon_lr_x4` | AdamW 4× / Muon 4× | `horizon_lr_control` | 2,999,910,400 | 2.994691 | −0.013448 | 146,496,016 | 1.89717 | Improvement, primary ablation |
| `horizon_lr_muon_x4` | AdamW 1× / Muon 4× | `horizon_lr_control` | ≥3,119,513,600 | 3.019188 | +0.011049 | 146,496,016 | ≥2.05302 | Higher CE with replay |
| `ablation_a1_muon_2x` | AdamW 1× / Muon 2× | `horizon_lr_control` | 2,999,910,400 | 3.002951 | −0.005188 | 146,496,016 | 1.97818 | Inconclusive |
| `ablation_a3_mha_kv8` | Full MHA, 8 KV heads | `horizon_lr_control` | 2,999,910,400 | 2.984171 | −0.023968 | 155,343,376 | 2.07546 | Best screening CE, +6.04% parameters |
| `ablation_a4_ple_pre_norm` | PLE pre-norm | `horizon_lr_control` | 2,999,910,400 | 2.998089 | −0.010050 | 146,496,016 | 2.01614 | Exploratory improvement |
| `ple_scale_none` | Unscaled static PLE | `ple_scale_none` | 2,999,910,400 | 3.009510 | — | 146,496,016 | 2.41558 | PLE scale control |
| `ablation_a2_ple_scale_ple_dim` | Static PLE ×8 | `ple_scale_none` | 2,999,910,400 | 2.999326 | −0.010184 | 146,496,016 | 2.18410 | Exploratory improvement |
| `ple_scale_d_model` | Static PLE ×√640 | `ple_scale_none` | ≥3,268,608,000 | 2.995970 | −0.013540 | 146,496,016 | ≥2.27124 | Lower CE with replay |
| `baseline` | PR360 / NoPE / linear / ReLU² | `baseline` | 2,999,910,400 | 3.007857 | — | 146,496,016 | 2.01642 | H100 family control |
| `partial_rope50` | 50% rotary on global layers | `baseline` | 2,999,910,400 | 3.000302 | −0.007555 | 146,496,016 | 2.12244 | Inconclusive |
| `full_softmax` | Full vocabulary throughout | `baseline` | 2,999,910,400 | 3.005385 | −0.002472 | 146,496,016 | 2.08300 | Inconclusive |
| `swiglu_d2048` | SwiGLU FFN, width 2,048 | `baseline` | 2,999,910,400 | 3.011842 | +0.003985 | 146,496,016 | 2.15570 | Inconclusive |
| `cooldown_cosine` | Cosine cooldown | `baseline` | 2,999,910,400 | 3.012315 | +0.004458 | 146,496,016 | 0.66176 | Inconclusive, shared stem |
| `cooldown_sqrt` | Square-root cooldown | `baseline` | 2,999,910,400 | 3.006476 | −0.001381 | 146,496,016 | 0.64917 | Inconclusive, shared stem |

[Historical runs, pilots and failures](evidence/historical_attempts.md) records the earlier local and L4 comparisons, the engineering pilots, and the known failed or interrupted attempts.

### Validation and training curves

![Full-vocabulary validation CE for the five optimizer arms, with cooldown detail](figures/validation_ce.png)

AdamW-only led the control at **all 74 scheduled checkpoints**. Joint 4× started ahead of AdamW-only at update 1,500 (3.625915 vs 3.654392) and ended behind it. At fixed 4× AdamW, keeping Muon at its original peak improved final CE by an additional **0.005536 nats**. Both arms logged the exact token budget without replay. The 4× Muon-only arm also started ahead of the control and finished **0.011049 nats higher**, with at least **119,603,200** replayed targets. The plotted x-axis follows checkpoint progress, with the replay costs accounted for in the ledger. [Figure data](figures/validation_ce.csv) · [All-run curves](../evaluate/output/comparison.png) · [All-run source CSV](../evaluate/output/comparison.csv)

![Control and AdamW-only training loss split by candidate count](figures/training_objectives.png)

Each panel uses training windows with one candidate count. Windows spanning an objective switch are retained in the CSV. The historical CE line belongs to the frozen validation figure. [Training figure data](figures/training_objectives.csv)

### Complete zero-shot suite

Rows show accuracy percentages as raw / normalized. Bold selects the course metric for each task. Avg4 is the unweighted mean of those four entries. The linked scores cover the entire suite with zero truncated requests and retain sample counts, dataset revisions and standard errors.

| Run | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | Avg4 |
|---|---:|---:|---:|---:|---:|
| Matched control | 29.695 / **33.031** | **64.255** / 63.166 | **54.461** / 47.980 | 23.038 / **26.195** | 44.485 |
| Selected AdamW-only | 30.104 / **33.380** | **64.037** / 62.786 | **52.988** / 46.465 | 22.355 / **25.768** | 44.043 |
| Joint 4× ablation | 29.884 / **33.280** | **64.581** / 63.819 | **55.177** / 48.022 | 22.696 / **26.365** | 44.851 |
| Matched control, December 8 repeat | 29.675 / **33.091** | **64.200** / 63.003 | **54.545** / 48.022 | 23.123 / **26.365** | 44.550 |

AdamW-only lowers frozen CE while its benchmark average is **0.442 percentage points below** the matched control. The strongest supported result is improved next-token CE under this recipe. The batch-20 position diagnostic also shows a reduction from **2.977950 to 2.959206** on positions 256–2047. [Candidate benchmarks](runs/horizon_lr_adamw_x4/evaluation.json) · [Control benchmarks](runs/horizon_lr_control/evaluation.json) · [Joint 4× benchmarks](runs/horizon_lr_x4/evaluation.json) · [Candidate position buckets](runs/horizon_lr_adamw_x4/position_bucket_ce.json) · [Control position buckets](evaluate/recheck/horizon_lr_control_bs20_position.json)

The December 8 repeat reproduced the control's batch-20 frozen CE exactly and produced **44.550%** Avg4 on the same checkpoint and pinned task revisions. The selected run is **0.507 percentage points below** that repeat. The two control suites are separate observations. [December 8 frozen score](runs/horizon_lr_control/evaluations/2026-12-08/validation_check.json) · [December 8 benchmarks](runs/horizon_lr_control/evaluations/2026-12-08/evaluation.json) · [Evaluation provenance](evidence/modal/teammate_2026-12-08/PROVENANCE.md#selected-control)

## Correctness, reproduction and demonstration

The optimizer test verifies independent peak settings, linear scheduling, and resume consistency for both groups. The Modal test verifies the AdamW-only flag leaves Muon's peak unchanged and selects the intended run directory. The broad unit suite and bundled reference verification are included. [Optimizer test](../tests/test_peak_lr.py) · [Modal flag test](../tests/test_modal_peak_lr.py) · [Unit test log](evidence/checks/unittest.log) · [Starter check](evidence/checks/check_starter.log) · [Frozen artifacts check](evidence/checks/verify_artifacts.log)

The packaged source snapshot comes from `ebe227526730a1f17c2a6a80bfc2bafafcdb64fa`. For AdamW-only, WSL shell history recovered `modal run --detach modal_run.py --action train --adamw-x4` and the matching `--action eval` invocation. The local Git reflog places HEAD at `6b97ea6` at training launch and `8a079d4` at evaluation. Their committed differences are documentation only. No deployment-time patch survives to verify the working-tree state. Modal records identify training call `fc-01M8VM7S6KGQEAEESBGHYK2VYH` and evaluation call `fc-01M8VVEQZCHE1JV13WP24CJ99X`, with their respective image IDs and resource requests. We independently hashed the packaged control and joint-4× checkpoints against their frozen CE reports. The owner recovered the control's evaluation calls and matched its checkpoint to the training archive. Retained Modal queries returned no original training deployment for either comparator. Their effective settings remain in the original trainer logs. The following commands reproduce the local evaluator workflow from the repository root in the matching Linux/CUDA environment. [Recovered AdamW provenance](evidence/modal/mercuri-2145783/horizon_lr_adamw_x4/PROVENANCE.md) · [Git evidence](evidence/modal/mercuri-2145783/horizon_lr_adamw_x4/GIT_EVIDENCE.md) [Comparator provenance](evidence/modal/teammate_2026-12-08/PROVENANCE.md)

```bash
sha256sum -c submission/SHA256SUMS
mkdir -p runs/repro_evaluation

for run in horizon_lr_control horizon_lr_adamw_x4; do
  checkpoint="runs/$run/final_l3_mix.pt"
  python scripts/evaluate_loss.py --checkpoint "$checkpoint" --data-dir baselines/validation \
    --device cuda --dtype bf16 --batch-size 20 --out "runs/repro_evaluation/${run}_validation.json"
done

python scripts/evaluate.py --checkpoint runs/horizon_lr_adamw_x4/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 --out runs/repro_evaluation/adamw_benchmarks.json

python scripts/generate.py --checkpoint runs/horizon_lr_adamw_x4/final_l3_mix.pt \
  --data-dir baselines/validation --prompt 'The reason for the experiment was' \
  --temperature 0 --max-new-tokens 64 --seed 1337 --no-compile --no-cuda-graph
```

On December 8 the packaged AdamW-only checkpoint reproduced **2.9891551434993744** in the Modal evaluation image. The fixed prompt also yielded a 64-token greedy continuation that repeated a full sentence, a concrete generation failure. The validation curves give a second failure case: Muon-only led the control early and finished worse after interruptions and replay. [Recorded demo and arguments](evidence/demo.json) · [Demo runner](scripts/modal_final_demo.py) · [Validation curves](figures/validation_ce.png)

Reproducing training requires the original verified packed corpus and available course compute. These example launcher invocations describe the effective peak settings with fresh output directories. [Training setup](../docs/SETUP.md) · [AdamW reproduction settings](../proposals/PROPOSAL_ADAM.md#training-commands)

```bash
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
GPU_ID=0 OUT_DIR=runs/repro_control bash scripts/train.sh --lr 6e-4 --muon-lr 8e-4
GPU_ID=0 OUT_DIR=runs/repro_adamw_x4 bash scripts/train.sh --lr 2.4e-3 --muon-lr 8e-4
```

## Cost, failures and limitations

The control logged **1.91754** trainer GPU-hours and the selected run logged **2.08744** on one NVIDIA H100 80GB HBM3 each. Their peak allocated memory was **19.29 GiB**. Final logged throughputs were **423,242** and **430,377** targets/s respectively. The joint ablation logged **1.89717** trainer GPU-hours. The environment records report driver 620.70.06, PyTorch 2.8.0+cu128, CUDA 12.8 and FlashAttention 2.8.3.post1. These times use trainer event timestamps from start to completion or the last logged event of an interrupted segment. Modal recorded **7,537.973053 s** from ready to finish for the selected training container and **304.706650 s** for evaluation. The usage costs were **$9.37660871** for training and **$0.37831575** for evaluation. Peak reserved VRAM was not recorded. The three focal runs total **5.90215** logged trainer GPU-hours. The two control evaluations cost **$0.05561652** (December 6) and **$0.36132815** (December 8 snapshot), according to the owner's billing records. [Candidate environment](runs/horizon_lr_adamw_x4/env.txt) · [Control environment](runs/horizon_lr_control/env.txt) · [Timing segments](evidence/training_segments.csv) · [Modal usage](evidence/modal/mercuri-2145783/horizon_lr_adamw_x4/billing_by_resource.json) [Control evaluation charges](evidence/modal/teammate_2026-12-08/PROVENANCE.md#selected-control)

The 16 downloaded runs sum to **at least 30.58435 trainer GPU-hours**. This subtotal counts the downloaded cooldown stem once and includes observed replay segments. Earlier logs and partial billing records cover a broader, overlapping set of attempts. The final project total requires matching workspaces, job IDs and attempt segments before combining measurements. The historical ledger records the earlier SwiGLU cancellation, the old square-root launch without a logged update, and other outcomes whose cost or tail remains unresolved. [Historical attempts](evidence/historical_attempts.md) · [Provenance and cost checklist](PENDING_EVIDENCE.md)

The reconciled ledger records **$10.20864393 in app usage attributed to known work** from the available exports and teammate summaries. The total includes **$0.03361368** for the final CE and generation demo and **$0.00198110** for the CPU passage audit. Two original-training app candidates carry **$15.84881566** in usage whose run attribution remains unresolved. The all-attempt project cost therefore remains unknown. [Per-app cost ledger](evidence/modal_usage_by_app.csv)

Full MHA reached the lowest screening CE (**2.984171**) with **6.04%** more parameters. Pre-norm and √64 PLE cleared the practical threshold against their family controls in one seed. The full-softmax, partial RoPE, cooldown and SwiGLU differences were smaller than 0.010 nats against their listed H100 controls. The √640 PLE and Muon-only 4× results include replay and remain descriptive comparisons. Selection used the public validation set. The result supports a single-seed AdamW peak choice with evidence from a meaningful ablation. Separating Muon peak LR from integrated decay or establishing held-out and across-seed generalization would require further evidence. [Experiment proposals and source revisions](../proposals/PROPOSAL.md#families-controls-and-decisions)

## Artifact index

| Artifact | Where to find it |
|---|---|
| Run checkpoints, logs and reports | [Selected run](runs/horizon_lr_adamw_x4/validation_check.json), [matched control](evaluate/recheck/horizon_lr_control_bs20_validation.json), [joint ablation](runs/horizon_lr_x4/validation_check.json) |
| Checkpoint and frozen reference hashes | [SHA256SUMS](SHA256SUMS) |
| Result metadata, run summaries and attempt cost | [result.json](result.json), [experiment ledger](evidence/experiment_ledger.csv), [training segments](evidence/training_segments.csv), [historical attempts](evidence/historical_attempts.md) |
| Figures and source | [Validation](figures/validation_ce.svg), [training objectives](figures/training_objectives.svg), [figure and ledger builder](scripts/build_report_assets.py) |
| Pending external records | [H100 disposition, Modal and provenance checklist](PENDING_EVIDENCE.md) |
| Teammate evidence and cost reconciliation | [Comparator provenance](evidence/modal/teammate_2026-12-08/PROVENANCE.md), [per-app usage](evidence/modal_usage_by_app.csv) |

## References

- MiniPLE Challenge assignment, especially the Track A token budget, frozen scorer and matched-control requirements. [Assignment slides](../assignment/project_assigment.pdf) · [Protocol](../docs/PROTOCOL.md)
- The training comparison uses the course PR360 scratch recipe with the group's independent peak-rate controls. The trainer assigns parameters to Muon and AdamW, sets group-specific rates and updates them under the same schedule. [Training source](../train.py) · [Optimizer](../muon.py) · [Tracked experiment revision](evidence/modal/mercuri-2145783/horizon_lr_adamw_x4/GIT_EVIDENCE.md)
- Data source revisions and preparation parameters, plus original zero-shot settings and dataset revisions. [Prepared corpus manifest](evidence/modal/mercuri-2145783/horizon_lr_adamw_x4/metadata.json) · [Pinned benchmark run](runs/horizon_lr_adamw_x4/evaluation.json)
