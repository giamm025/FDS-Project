# Track A evidence closeout and historical recovery ledger

The selected-run report, checkpoint hashes, matched-control and ablation evaluations, correctness evidence and recorded demonstration are ready. The remaining external decisions are instructor acceptance of the one-H100 evidence and availability of a document-disjoint held-out split. The unrecoverable historical fields and incomplete total cost are disclosed. The tables below retain the original audit trail and identify what would be needed to make stronger claims about the exploratory runs. [Submission index](submission/README.md) · [Point 2 closeout](submission/PENDING_EVIDENCE.md) · [Master proposal](proposals/PROPOSAL.md)

## Already available

- All 16 downloaded finals have a checkpoint, trainer metrics, environment and training logs, frozen CE, position-bucket CE and unlimited four-task zero-shot results. Their final checkpoint SHA256s match the evaluation records. The CSV matches the trainer validation grid. The starter check, three bundled artifact hashes and all 82 unit tests passed at `cf07bb1`. [Results and hashes](proposals/PROPOSAL.md#experiment-ledger)
- The H100 NoPE control, partial RoPE, full-softmax pair, SwiGLU repeat and common-parent cooldown branches are in hand. The AdamW-only artifacts and all other full Horizon runs are also present. The batch-20 Horizon control recheck and both A3/A4 pilot CE and bucket reports are retrievable from Git history.
- The downloaded baseline's `metrics.jsonl` contains valid records through completion followed by non-JSON data. All 74 validation points agree with the CSV. The local submission bundle at `runs/track_a_submission/` includes the validated prefix and preserves the original download in its run folder.
- The 16 downloaded logs account for **at least 30.58435 trainer GPU-hours**. A prior ledger covers a broader, overlapping inventory. Reconcile by job and segment before combining costs.

## Required for the selected Track A result

The local `runs/track_a_submission/` bundle includes the selected AdamW-only run's original shell commands, Modal call and image IDs, resource requests, container times, usage charges, and corpus metadata. Its `TEAMMATE_MODAL_RECOVERY.md` gives the original owner the commands for the control and joint-4× ablation. Exact historic Git state and several environment details remain open.

The December 8 CPU audits verified the four live training shard hashes in the AdamW workspace, confirmed exact content overlap on 8,987 of the 262,144 scored validation targets and screened near-overlap and benchmark passages in the consumed training. The submission report discloses what the audit can establish. The local Git reflog supports `6b97ea6` as HEAD at training launch, with the working-tree diff unverified. [Overlap findings](submission/evidence/PASSAGE_AUDIT.md)

The December 8 teammate handoff is reconciled in `runs/track_a_submission/PENDING_EVIDENCE.md`. Both comparator checkpoints match their recorded SHA256s locally, and the fresh `horizon_lr_control` evaluation reproduces the batch-20 frozen CE. The teammate reports matching live hashes in the selected control's storage workspace. The original workspace is paused and the original training deployments could not be recovered. The per-app cost ledger retains unassigned training-app candidates separately from attributed charges.

1. **Confirm the hardware rule for the selected AdamW-only result.** The team selected `horizon_lr_adamw_x4` with `horizon_lr_control` as its matched control. The course specifies one RTX 3090. Ask whether the observed one-H100 pair is accepted, and record the answer. If the instructor requires RTX 3090 results, run the selected candidate and its matched control on the assigned GPU. Match any memory-driven configuration changes across both arms and document them.
2. **Keep the provenance closeout with the report.** The selected run's launch, call and image records and the control's re-evaluation records are available. The retained Modal lookups did not recover either comparator's original training call, image, outer command or deployed Git state. The original `start.args` preserve effective settings. Record missing historical hardware and telemetry fields as unavailable unless an original artifact surfaces.
3. **Keep the verified hash records and overlap limitations.** The AdamW volume was directly audited and the teammate separately reports matching live hashes in the selected control's storage workspace. The bounded passage screen covers all four pinned benchmark splits. A document-disjoint held-out result remains necessary to support independent generalization. [Data integrity protocol](docs/PROTOCOL.md#data-and-benchmark-integrity) · [Passage audit scope](submission/evidence/PASSAGE_AUDIT.md)
4. **Deliver the collected submission.** The Git hand-in contains the report, result record, plots, checks, evaluation JSONs, run ledgers and recorded evaluation and generation. The course artifact channel is for the separate checkpoint archive. The repository has no specified course upload destination. [Submission index](submission/README.md)
5. **Use the available cost bounds.** The report and ledger include known failed and completed attempts, the attributable app usage, and the two unassigned training-app candidates. The total project cost remains unknown wherever old usage, job attribution or failed-attempt tails were unavailable. [Cost reconciliation](submission/PENDING_EVIDENCE.md#23-cost-reconciliation)

## Evidence to retrieve

Retrieve lightweight records first. The historical benchmark and evaluator JSONs removed from the working tree are still in `cf07bb1^`. Recover original run artifacts from the owner's Modal workspace or machine for any historical result kept in the report. The downloaded equivalent configurations below have independent measurements.

| Evidence | Likely source and missing fields | Needed for |
|---|---|---|
| A3/A4 200-step engineering pilots | `pilot_200_a3_mha_kv8` and `pilot_200_a4_ple_pre_norm` on the original teammates' `miniple-storage`. Get metrics, train/environment logs and attempt records. Archived position and validation JSONs are in Git. For A3, recover the first attempt's tail, exit reason and SHA256 of the step-150 resume input. Pilot checkpoint bytes are outside the current download. | Retain attempted work and known cost. Retrieve pilot checkpoint bytes only if reproducing that pilot. |
| Four 1,500-step Horizon pilots | `horizon_lr_pilot_control`, `horizon_lr_pilot_x1_5`, `horizon_lr_pilot_x2_5`, `horizon_lr_pilot_x4` from the prior `filo-pierbatti3` recovery. Get text logs, `data/horizon_lr_1500/metadata.json` and its SHA. [Historical pilot ledger](proposals/PROPOSAL_HORIZON_LR.md#historical-1500-step-horizon-pilots) | Confirm the spent cost and short-schedule evidence if included. The control pilot already ran. |
| Replayed Muon 4× and static PLE √640 | Get the job exit reason, restart/tail timing, exact replay count and prior resume-input hashes. Muon resumed from step 12,000. PLE √640 resumed at 9,000, 10,000 and 10,000. Today's `latest.pt` is a later file. | Keep lower bounds of **119,603,200** and **268,697,600** replayed targets until resolved. Their final files and reports are available. |
| Static PLE & partial RoPE engineering pilots | `pilot_ple_scale_none`, `pilot_ple_scale_d_model`, `pilot_partial_rope50` from the original owners. Get text logs and cost records, and the original `pilot_32m` manifest if needed. | Historical engineering and cost ledger. Standalone pilot CE, buckets and benchmarks can be skipped. |
| Historical L4 full runs and SwiGLU pilot | `track_a_partial_rope50`, `track_a_swiglu_d2048`, `pilot_swiglu`. Full-run JSONs survive in Git. Prior records locate the SwiGLU pilot and L4 run in `zu-dani2004`. Ask the RoPE run owner for its Modal workspace. Recover the raw logs and any missing timing and billing evidence if reporting them. | Prior attempts and negative results. The H100 equivalents have separate provenance and scores. |
| Earlier H100 attempts | For SwiGLU, get original app `ap-WIEQaUg1kDp5B36J59ZyUX` timing and cost for the run stopped at step 30. The completed training and eval calls are `fc-01M963Y6FK0N28JK8RFPVX52QW` and `fc-01M9803BQ1EW7SPAGHJ87512N3`. For partial RoPE, ask what preceded `track_a_partial_rope50_h100_retry1` and recover any additional attempt record. | Include failed work in the cost ledger. The completed retry logs alone do not establish original-attempt cost. |
| Historical local/5070 Ti experiments | Ask the owner for the older `track_a_control` and `track_a_full_softmax` archives and `pilot_5070ti` and original cooldown archives/plots if retaining their results. Recover original env and GPU model/UUID, logs and effective settings. For older square-root, get the first-launch end time and exit details. Recover old `runs/cooldown_roots/stage1_end.pt` or its launch-time SHA and identity. The prior 5070 Ti stem hash is `5961ca46cd02d737828325726d71c95c80438cb75211e3f06c140b9b063511a0`. | Historical record and cost. The old root matters for a same-root claim about the 5070 Ti runs. |
| Current H100 cooldown lineage | Both branches log `/vol/runs/track_a_control_h100/stage1_end.pt`. The current downloaded stem hashes to `c0e506631f9515908b3b32b65c84648e1821a79183298c85f8baf2328e956f3b`. Get the launch-time source hash or preserved job/volume record if asserting exact shared bytes. | The observed parent-trajectory comparison is reportable with the logged path and lineage limitation. An identical resumed linear replay is optional under that scope. |
| Systems cost pilots and billing | In the prior `zu-dani2004` audit, `gpu_bench_{l4,a10,l40s,a100_40gb,h100}` were measured. Retrieve `gpu_bench_cost_summary.json`, logs and billing. The recorded November `zu-dani2004` usage was **$28.00142**. The `filo-pierbatti3` Nov 28–Dec 5 export was **$73.2647395**. Pull remaining exports, including December and evaluation accounts, and match entries to function calls. | Total experiment cost. Keep 3B cost projections separate from billed costs and measured trainer GPU-hours. |
| Historical auxiliary plots and outputs | Old `confronto_cooldown.*` and SwiGLU diagnostics were archived separately. `confronta_swiglu.csv`, PNG and diagnostics survive in `cf07bb1^`. AdamW and MHA training-objective plots can be built from their downloaded raw logs. | The current comparison plot suffices for exploratory validation curves. Build the objective-split plots for the chosen pair. |

## Pending runs, evaluations and pilots

| Item named in the proposals or prior ledger | Disposition for the downloaded-run report |
|---|---|
| `pilot_1500_horizon_lr_adamw_x4`, `pilot_ple_scale_ple_dim`, `ple_static_pilot_none`, `ple_static_pilot_d_model`, `ple_static_pilot_ple_dim` | **Remove from active plans.** Completed full-budget runs answer the questions. Keep the four actually completed Horizon pilots in the historical ledger. |
| `pilot_rope_nope_l4`, `track_a_control_l4`, `track_a_rope100`, new H100 RoPE or SwiGLU repeats, and `track_a_reglu2_d2048` | **Remove from active plans.** H100 NoPE, partial RoPE and SwiGLU are already evaluated. The L4 control would support an L4-specific conclusion. The 100% RoPE and ReGLU² arms would test new mechanisms. |
| Standalone pilot CE, buckets or benchmark suites for `pilot_swiglu`, `pilot_partial_rope50`, `pilot_ple_scale_none` and `pilot_ple_scale_d_model` | **Skip.** Historical trainer CE is sufficient for the engineering ledger. The A3 and A4 pilot evaluations already exist in Git. |
| `cooldown_linear_replay` | **Remove from active plans.** The downloaded H100 parent gives a reference trajectory. A linear replay is needed only for a stronger claim with all arms resumed from the verified stem, including any claim about the older local pair. |
| `ablation_a3_gqa_kv4` and `ablation_a3_iso_dff3456` | **Drop the intermediate KV arm.** Keep the equal-size GQA control conditional on claiming an effect independent of parameter count, or on a course requirement for that ablation. If the unchanged baseline and full-MHA recipe are the whole comparison, report the +6.04% size change alongside the result. |
| Full-softmax bounded pilot, transition-point ablation and fused-Liger tiny shifted-target CE/gradient check | **Drop the pilot and transition ablation.** Keep the small correctness check only if choosing this objective as the main change or claiming fused training equivalence. |
| Final-checkpoint static/context RMS and effective AdamW step ratios for PLE scale | **Drop for a CE-only screen.** Retrieve or measure on existing artifacts only if using them to substantiate the proposed BF16 scaling mechanism. |
| Clean zero-replay repeats of `ple_scale_d_model` and `horizon_lr_muon_x4` | **Skip with explicit replay labels.** Required for exact-exposure causal claims about those arms. |
| Local attention window 512 | **Remove from active plans.** Configuration only, with no measured run in this inventory. |
| Batch-20 parity for legacy joint-4× and Muon-only validation/position reports | **Optional.** Label their standalone batch-1 results and show the matched batch-20 trainer curve. Re-score existing checkpoints if making a strict, same-evaluator standalone table for those arms. The Horizon control batch-20 recheck and both candidates' batch-20 scores are already available. |
| Independent CUDA evaluator smoke/recheck, main checkpoint demo and failure case | **Complete for the selected checkpoint.** A fresh H100 evaluation reproduced the frozen CE exactly and the fixed-prompt generation demonstrated a repetition failure. [Recorded demo](submission/evidence/demo.json) |
| Instructor-held-out evaluation, RTX 3090 confirmation and additional seeds | **Keep instructor decisions open.** Use the held-out split if supplied. Run an RTX 3090 pair only if required for acceptance, and keep added-seed replication conditional on course requirements and allocation. |

## Recovery commands

Run from the repository root in an environment signed in to the workspace that owned each Modal job. Volume paths under `/vol` correspond to paths relative to `miniple-storage`. Use a separate recovery directory so old runs with reused names stay distinct.

```bash
modal volume ls miniple-storage runs
modal volume ls miniple-storage data
modal volume ls miniple-storage evaluation
modal volume ls miniple-storage runs/track_a_control_h100
mkdir -p runs/_recovery/track_a_control_h100
modal volume get miniple-storage runs/track_a_control_h100/metrics.jsonl runs/_recovery/track_a_control_h100/metrics.jsonl
modal billing report --start 2026-11-25 --end 2026-12-08 --csv > runs/_recovery/modal-usage-current-workspace.csv
```

Substitute the relevant run path to fetch `train.log`, `env.txt`, `eval.log` and the evaluation JSONs. Inspect Modal Function Calls and Logs for the eval call ID, failure reason, runtime and image ID. Batch outputs can also be under `evaluation/<call_id>/`. Export billing per workspace and use distinct filenames. The command window above includes the known November and December attempts through December 7. Repeat for later submission costs. [Repository Modal workflow](evaluate/EVALUATION_WORKFLOW.md)

If the original baseline log is unavailable, extract the validated prefix into a new file from the repository root.

```bash
mkdir -p runs/_recovery
python - <<'PY'
import json
from pathlib import Path

source = Path('runs/baseline/metrics.jsonl')
destination = Path('runs/_recovery/baseline_metrics_clean.jsonl')
verified_lines = []
with source.open('rb') as stream:
    for line in stream:
        event = json.loads(line)
        verified_lines.append(line)
        if event['event'] == 'complete':
            if (event['step'], event['tokens']) != (18_310, 2_999_910_400):
                raise SystemExit('Unexpected baseline completion record')
            break
    else:
        raise SystemExit('Baseline completion record missing')
with destination.open('xb') as stream:
    stream.writelines(verified_lines)
PY
```

```bash
# Git history, lightweight evaluation records
git ls-tree -r --name-only cf07bb1^ evaluate/output evaluate/recheck
git show cf07bb1^:evaluate/recheck/horizon_lr_control_bs20_validation.json
git show cf07bb1^:evaluate/recheck/horizon_lr_control_bs20_position.json
git show cf07bb1^:evaluate/output/pilot_200_a3_mha_kv8_validation.json
git show cf07bb1^:evaluate/output/pilot_200_a4_ple_pre_norm_validation.json

# In a CPU worker with the original prepared corpus mounted
python train.py --data-dir /vol/data/ultrafineweb_3b --validate-data-only
sha256sum /vol/data/ultrafineweb_3b/{metadata.json,stage1_l2.bin,decay_l2.bin,decay_l3_qa.bin,decay_l3_style.bin,val_l2.bin,tokenizer.json}

# Record these on the original worker or at reproduction time, with the date
git rev-parse HEAD
git diff HEAD
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
```

Keep downloaded evidence alongside the original hashes and job IDs. Use the existing [evaluation commands](proposals/PROPOSAL.md#reproduce-a-selected-result) for the final demonstration and for any conditional parity check.
