# Track A report TODO

The [master proposal](proposals/PROPOSAL.md) and each family ledger contain the recoverable evidence. **Provisional main modification** is joint 4× peak LR (`horizon_lr_x4`). The archived matched H100 pair records frozen CE **2.9946908336132765 vs 3.0081390477716923** at the exact checkpoint budget, one seed and no logged replays. Confirm the team's final choice and the instructor's hardware rule before presenting it as the course result.

## Missing proposal and run fields

Across the 15 measured runs, local `start.args` identifies seed 1337 and the effective trainer configuration. Every local final has a computed SHA256. The 12 full-budget standalone CE records match their final hashes. Three bounded pilots have trainer frozen CE only. Missing fields for all recorded runs include the literal outer launch or resume command and activated interpreter, exact launch Git revision and dirty patch or image, prepared `metadata.json` file hash and packed shard hashes, GPU UUID and allocation approval, peak reserved VRAM, process/allocated GPU-hours outside the trainer's recorded intervals, and offline preprocessing cost. Some `env.txt` files capture GPU model, driver and software strings. Extend these with CPU/RAM/storage, cache policy, package versions and eval job cost. The observed hardware is H100/L4 for Modal runs. The previous cooldown proposal describes an RTX 5070 Ti setup. Archive its hardware record and the hardware record for the local softmax pair.

| Proposal | Runs | Remaining fields and evidence |
|---|---|---|
| [Master](proposals/PROPOSAL.md) | All families | Final team selection and decision chronology, instructor approval for recorded hardware or matched course-GPU confirmation, prepared manifests and verified packed bytes, source patches, full cost, held-out split and final artifact packaging. Window 512 has implementation evidence only. Recover its launch, seed and all metrics if it was attempted. |
| [Full softmax](proposals/PROPOSAL_FULL_SOFTMAX.md) | `track_a_control`, `track_a_full_softmax` | Historical wrapper/flags and exact GPU model/UUID. Extract a tiny training-specific full-CE and gradient check against dense logits. The finished logs, final SHA256s, standalone CE and full benchmarks exist for both. |
| [Cooldown](proposals/PROPOSAL-cosine-sqrt.md) | `pilot_5070ti`, `cooldown_cosine`, `cooldown_sqrt`, `cooldown_linear_replay` | Recover `runs/cooldown_roots/stage1_end.pt` SHA256 and root run, its preparation and cost. Verify whether `pilot_5070ti` produced that root. Recover first square-root attempt exit, exact tokens and time. Same-root linear replay remains planned. Final CE and complete benchmarks exist for all three finished runs. |
| [SwiGLU](proposals/PROPOSAL_SWIGLU.md) | `pilot_swiglu`, `track_a_swiglu_d2048`, `track_a_control_l4`, `track_a_reglu2_d2048` | Recover all raw pilot evidence, including actual argv/revision, seed confirmation, data, final hash, precise timing, VRAM, throughput, resume history and frozen CE. The proposal's pilot claims are secondary. Matched L4 control is pending and ReGLU² was deferred. Full candidate CE and benchmarks are present. |
| [PLE](proposals/PROPOSAL_PLE_STATIC_SCALE.md) | `pilot_ple_scale_none`, `pilot_ple_scale_d_model`, `track_a_ple_scale_none`, `track_a_ple_scale_d_model` and planned `ple_dim` / 1,500-step variants | Pilot standalone CE JSONs, trained static/context RMS, old candidate resume inputs and their hashes, interruption causes, per-segment environments and exact replay tails. Candidate consumed at least 3,268,608,000 targets across attempts. Full control and candidate exist. Earlier short arms are superseded or deferred. A clean equal-exposure repeat and intermediate dose remain open if extending PLE. |
| [Partial RoPE](proposals/PROPOSAL_PARTIAL_ROPE.md) | `pilot_partial_rope50`, `track_a_partial_rope50`, `pilot_rope_nope_l4`, `track_a_control_l4`, `track_a_rope100` | Pilot standalone CE JSON and matched L4 NoPE pilot and full outputs, including buckets and benchmarks. Full candidate CE, benchmarks and bucket file exist. Full global RoPE is deferred. |
| [Horizon LR](proposals/PROPOSAL_HORIZON_LR.md) | `horizon_lr_control`, `horizon_lr_x4`, `horizon_lr_muon_x4` and four `horizon_lr_pilot_*` arms | Recover pilot evidence or record the retrospective selection and full-budget promotion rationale. Muon-only old `latest.pt` SHA256, interruption cause, duration tail, per-attempt environment and exact exposure remain missing. Its minimum total is 3,119,513,600 targets. Full control and joint 4× have complete logged trajectories with fixed CE and suite. |
| [AdamW](proposals/PROPOSAL_ADAM.md) | `horizon_lr_pilot_control`, `pilot_1500_horizon_lr_adamw_x4`, `horizon_lr_adamw_x4` | Planned. Capture deployed commit/image, prepared pilot metadata and full-corpus hashes, hardware allocation, exact launch, exposure, timing, memory, throughput, score and final hash when run. Use the same frozen eval batch size for all factorial arms. |

## Unfinished runs and missing artifacts

- The evidence supports completion for all 15 local run directories, including both PLE full runs. It also shows an incomplete first square-root attempt, three interrupted PLE segments and one interrupted Muon-only segment. Preserve these attempts in the report. Record any other failures from the original job histories.
- `pilot_swiglu` and `runs/cooldown_roots/stage1_end.pt` are **Missing locally**. The project keeps extracted run directories for `track_a_control` and `track_a_full_softmax`. The named `.7z`/`.zip` packages are **Missing locally**. Recover archives only if they add evidence beyond the extracted logs and matching final checkpoints.
- `confronto_cooldown.csv` is absent from the current tree. Git revision `fddb9ba2585024ff4590cad7d706994b9b1a6c67` retains it. The current [comparison CSV](evaluate/output/comparison.csv) also includes both branches. Reconcile duplicate validations from resumed runs with their segment histories before submissions.
- `gpu_bench_cost_summary.json` is **Missing locally**. If the team executed the GPU-configuration pilot, retrieve its original outcomes, including failures, and distinguish its projected 3B cost from measured training intervals and billed hours.
- Needed for the proposed main result are course hardware disposition and a clean ablation if the mechanism is to be claimed. Other open family arms are conditional on reopening that hypothesis and the approved budget. The [master ledger](proposals/PROPOSAL.md#experiment-ledger) lists the planned run names and decisions.

## Mandatory main modification deliverables

| Item | Evidence available | To close |
|---|---|---|
| 2,999,910,400-token final checkpoint + SHA256 | `runs/horizon_lr_x4/final_l3_mix.pt`, local SHA256 `5e2323910cbc83694f291af96f5ab4cefe6995f0ff7d6ba7be67860167ab42e4`. Checkpoint metadata and completed log agree. | Copy to approved submission storage and verify SHA256 after upload. |
| Load, evaluation and demonstration | Verified CLI commands in the [master](proposals/PROPOSAL.md#final-artifacts-and-reproduction). | Capture final submission paths, exact eval command/environment and a fixed-prompt demonstration. |
| Verified frozen full-vocabulary CE | [Candidate](evaluate/output/horizon_lr_x4_validation.json) and [control](evaluate/output/horizon_lr_control_validation.json), batch size 1, CUDA BF16, Flash/Liger. | Archive these with evaluator code/image and matching artifacts. Rerun both together if changing precision, batch or GPU backend. |
| Complete zero-shot suite | Full [candidate](evaluate/output/horizon_lr_x4_benchmarks.json) and [control](evaluate/output/horizon_lr_control_benchmarks.json) with HellaSwag, PIQA, ARC-Easy and ARC-Challenge, no limit. | Import raw and normalized results, sample counts, stderr and dataset revisions into the report. |
| Training curves | [Comparison CSV](evaluate/output/comparison.csv), [figure](evaluate/output/comparison.png) and raw JSONLs. | Produce a matched-pair figure with data and cooldown boundaries, full-vocabulary validation CE versus tokens and training objectives split by candidate count/type. Explain how replay affects exposure and time. |
| Full parameter and cost report | 146,496,016 logged trainable parameters, optimizer group sizes, allocated peaks, final-window throughput and trainer timings. | Document total/trainable/deployed/active/auxiliary convention and buffers, compute ledger across all attempts, prep/eval cost, allocation environment/cache and reserved memory. |
| Specific correctness check | Audit starter/69 unit tests/frozen asset verifier passed. Focused optimizer group, linear WSD, launcher forwarding and resume guards exist. | Include the exact command, code revision and outputs from the submission checkout. Preserve the observed stability diagnostics. |
| Matched control | `horizon_lr_control` shares the recorded corpus fingerprint, seed, H100 model class and frozen evaluator settings. | Recover independently hashable corpus, same-source revision/patch and per-arm environment. Confirm course hardware acceptance or run matched RTX 3090 confirmation. |
| Meaningful ablation | Muon-only 4× exists, scored **3.0191875733435154**, replayed at least 119,603,200 targets. | Explain replay caveat. Complete AdamW-only pilot/full ablation if justified. Use an exact-exposure Muon-only repeat if claiming a clean group interaction. |
| Untouched test / limitations | Public frozen split was used for screening. | Obtain instructor-held-out split if supplied. Until then label claims as single-seed public development evidence. |

## Final Track A report checklist

The supplied [report template](templates/REPORT.md) has seven headings. The [course handout](assignment/project_assigment.pdf) and [deliverables](docs/DELIVERABLES.md) describe the required evidence without a named 12-section list. This twelve-item mapping covers those sources and the requested comparative summary. Check the instructor's separate brief for any prescribed section names, format or additional items.

| # | Section to complete | Evidence and remaining work |
|---:|---|---|
| 1 | Title, team and Track A question | Transfer team and project question from the master. Final title and submission details pending. |
| 2 | Claim, hypothesis and selection | Explain practical CE criterion, falsification, screening and provisional selection. Approve final main modification. |
| 3 | Baseline and matched controls | Document historical reference separately, reconstructed full controls, matched configuration and course hardware disposition. |
| 4 | Method and one principal change | Describe peak LR settings, LR-dependent Muon decay and controlled factors. Attach launch code/patch and clearly label candidate families. |
| 5 | Data provenance and exposure | Include manifests, hashes, tokenizer, source revisions, split/duplicate checks, mixture, precise schedules and exposure including replay. |
| 6 | Parameters and correctness | Report total/trainable/deployed/active/auxiliary, parameter-free buffers and focused test outputs. |
| 7 | Reproduction and environment | Pin runtime and launch revision, command and resume inputs, GPU UUID, software stack and cache policy. Include load and inference. |
| 8 | Pilot, ablation and negative results | Include all attempts, promotion rationale, the Muon-only replay caveat and planned AdamW arm or its outcomes if run. |
| 9 | Quantitative results and comparative table | Merge the experiment ledger and four-task table with run settings, hashes and memory/cost. Mark missing values explicitly. Use actual exposures when comparing equal tokens. |
| 10 | Curves and diagnostics | Plot matched frozen CE versus tokens, split training objectives, summarize gradient/weight diagnostics and reconcile replayed cost. |
| 11 | Interpretation, limits and total cost | Report effect size, single-seed and public development limitations, hardware departures, uncertainty, interrupted work and total billable/preprocess/eval cost if recovered. |
| 12 | Artifact index, references and demo | Package trusted checkpoint, verified hashes, immutable scoring files, code/patch, raw evaluations/logs and filled `result.json`. Record a reproducible demo and one failure example. |

In the final comparative summary, include row role and configuration, seed and hardware, total/trainable parameters, completed checkpoint targets, actual exposure, frozen CE and Δ versus the declared matched control, target met, GPU-hours and boundaries, peak allocated/reserved VRAM, throughput definition, and four primary benchmark metrics. Preserve raw and normalized accuracy in the linked outputs. Report any requested time-to-target only from scheduled observations. Add a row for the historical 3B reference and distinguish it from the fresh control. The master has [training outcomes](proposals/PROPOSAL.md#experiment-ledger) and [benchmark columns](proposals/PROPOSAL.md#zero-shot-comparison). Billed costs, packed corpus confirmation, exact provenance and any new measurements still need to be joined.

## Actions to close the gaps

1. **Recover original job records.** For the Modal arms, list the existing volume and retrieve any missing logs with the signed-in project account. Search by original run and function call for the literal argv, image and git IDs, billing timestamps, GPU IDs, interrupted-attempt logs and any archived checkpoints. Reconcile the earliest unsaved tails from job logs. For local jobs, check the original machine's command/job history and artifact storage. Do not substitute current `latest.pt` for an earlier resume input. Check any recovered root and candidate checkpoint hashes against original manifest records.

   ```bash
   modal volume ls miniple-storage runs
   modal volume ls miniple-storage runs/pilot_swiglu
   modal volume ls miniple-storage runs/horizon_lr_adamw_x4
   git show fddb9ba:evaluate/output/confronto_cooldown.csv
   sha256sum runs/cooldown_roots/stage1_end.pt
   ```

   If the root is recovered, compare it with `runs/pilot_5070ti/stage1_end.pt` and `runs/track_a_control/stage1_end.pt` by SHA256 and recorded lineage. Use `modal volume get miniple-storage runs/gpu_bench_cost_summary.json <fresh-local-destination>` only if it exists. Archive the associated short run logs.

2. **Verify the original prepared bytes.** Export `metadata.json` and `sha256sum` from both producing environments. Run these where the original prepared files live. Compare matching arms, source pins, preparation logs and data order. Keep the approved packed corpus fixed and include a documented exact/near-duplicate check across train, validation and benchmark examples.

   ```bash
   corpus=data/ultrafineweb_3b
   # Inside the Modal training environment use corpus=/vol/data/ultrafineweb_3b.
   python train.py --data-dir "$corpus" --validate-data-only
   sha256sum "$corpus"/metadata.json "$corpus"/tokenizer.json "$corpus"/val_l2.bin \
     "$corpus"/stage1_l2.bin "$corpus"/decay_l2.bin "$corpus"/decay_l3_qa.bin "$corpus"/decay_l3_style.bin
   python -c 'import hashlib,json,sys; print(hashlib.sha256(json.dumps(json.load(open(sys.argv[1])),sort_keys=True,separators=(",",":")).encode()).hexdigest())' "$corpus/metadata.json"
   ```

   A newly prepared corpus can support a new matched experiment with its own manifests and hashes. The historical file hash must come from the original bytes.

3. **Choose the final recipe and close the hardware/cost gaps.** Confirm the joint 4× choice and obtain the course hardware decision. If a new run is required and funded, verify CPU/data preflight and the assigned GPU before a matched confirmation on that GPU. Preserve a new exact-exposure control and candidate under the same corpus and environment. Use the same workflow for any approved AdamW-only follow-up.

   ```bash
   git rev-parse HEAD
   git status --short
   git diff -- train.py model.py muon.py scripts/train.sh modal_run.py
   python3 scripts/check_starter.py
   python3 scripts/verify_artifacts.py --checkpoints none
   python -m unittest discover -s tests -v
   nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv
   nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
   # Set GPU_ID to the assigned free RTX 3090 index before the full commands.
   GPU_ID="${GPU_ID:?Set the assigned GPU index}" OUT_DIR=runs/confirm_horizon_control_3090 \
     bash scripts/train.sh --lr 6e-4 --muon-lr 8e-4
   GPU_ID="${GPU_ID:?Set the assigned GPU index}" OUT_DIR=runs/confirm_horizon_x4_3090 \
     bash scripts/train.sh --lr 2.4e-3 --muon-lr 3.2e-3
   ```

   Reconcile provider/session wall time with trainer timestamp intervals, restarts, spent replay compute and evaluation/prep jobs. Collect reserved memory and full allocation metadata on future runs. The CPU checks in this audit did not launch training.

4. **Finish the evaluation and figures from recovered evidence.** Reuse the [matched evaluator commands](proposals/PROPOSAL.md#final-artifacts-and-reproduction). The following plot commands show how to render the existing main arms with training objectives split by candidate count. Produce a final matched overlay and a resume-aware exposure plot for the ablation.

   ```bash
   python loss_plots.py runs/horizon_lr_control runs/horizon_lr_x4
   python evaluate/comparison.py
   ```

   The comparison script regenerates the existing derived outputs. Copy those outputs before regenerating if preserving the current versions for the report. Use `templates/REPORT.md` and `templates/result.json` for final submission copies and keep unknown fields marked. Package logs, SHA256s, benchmark JSON, exact load/evaluation commands, fixed-prompt example and the instructor-held-out result if provided.
