# AdamW-only Modal provenance

Recovered on **2026-12-08** from workspace `mercuri-2145783`, environment `main`, and the previously downloaded trainer and evaluator records. Modal recorded one successful training input and one successful evaluation input in the respective applications. Their lifetimes bracket the exact run writes in the volume. [Volume run listing](volume_run.json) · [Training app statistics](train_app_stats.json) · [Evaluation app statistics](evaluation_app_stats.json)

| Job | Modal app | Function call | Image | Ready → finished (Europe/Rome) |
|---|---|---|---|---|
| Training | `ap-Q9cc3ZaAEJ9a9l8GgAYyBZ` | `fc-01M8VM7S6KGQEAEESBGHYK2VYH` | `im-dsg9ubLbXlyBcV4EuzQreN` | 2026-12-02 15:58:50.023 → 18:04:27.996 |
| Evaluation | `ap-FFVcskFiqevw7cuvijkmRv` | `fc-01M8VVEQZCHE1JV13WP24CJ99X` | `im-rYeD0OcxUPNwZYgQfv3z2S` | 2026-12-02 18:04:58.317 → 18:10:03.023 |

Both functions requested **one H100, 3 CPUs and 6,144 MiB RAM**. The ready-to-finished container intervals were **7,537.973053 s** (training) and **304.706650 s** (evaluation). The trainer's separate start-to-complete interval was **7,514.769439 s**. The SDK metadata retains call start and enqueue clocks, container IDs and function execution times. [Training metadata](train_call_metadata.json) · [Evaluation metadata](evaluation_call_metadata.json)

## Launch commands

The local WSL shell history retained the following entries. History timestamps were unavailable. The commands agree with the downloaded worker configuration, the stopped application lifetimes and their single successful calls. [Shell history matches](launch_history_matches.txt) · [Effective training arguments](../../../../runs/horizon_lr_adamw_x4/metrics.jsonl)

```bash
modal run --detach modal_run.py --action train --adamw-x4
modal run --detach modal_run.py --action eval --adamw-x4
```

## Corpus and cost

All seven live corpus file SHA256s match their previously recorded values, including the four training shards. An exact content audit found overlap covering 8,987 scored validation targets. The report preserves the measured frozen scores and discloses the overlap. Near-duplicate and benchmark contamination checks remain open. [Corpus audit](CORPUS_AUDIT.md) · [Metadata](metadata.json) · [Preparation log](prepare.log) · [Corpus listing](volume_corpus.json)

The December 2 Modal usage report attributes **$9.37660871** to the training app and **$0.37831575** to the evaluation app. These include the resources billed to each app and total **$9.75492446** in usage before any credit/payment accounting. A separate CPU preparation/check app that day cost **$0.00027835**. The original November corpus-building charges and the all-attempt project total need separate reconciliation. [Per-resource usage](billing_by_resource.json) · [Preparation app statistics](preparation_candidate_app_stats.json)

## Still missing from the original job records

The local reflog places HEAD at `6b97ea6ee56c6f9d91a855c3561d87899e8e4480` when the training app was created and at `8a079d45d208c7a76a49f03b4cc0b3e3ae5eabf7` at evaluation. The committed changes between them are documentation only. Both ephemeral deployment-history queries returned empty, so the launch-time working-tree diff remains unknown. The tracked launcher specifies the compiler-cache directories and thread settings. Historical startup cache occupancy, physical GPU UUID, CPU model and actual storage, clock/power policy, the complete environment package manifest, and peak reserved VRAM remain unrecorded in the recovered artifacts. [Git and cache evidence](GIT_EVIDENCE.md) · [Training app info](train_app_info.json) · [Deployment history](train_app_history.json) · [Environment banner](../../../../runs/horizon_lr_adamw_x4/env.txt)
