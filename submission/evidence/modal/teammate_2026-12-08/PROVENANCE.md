# Teammate evidence — Horizon control and joint-4× ablation

Source files received in `TEAMMATE/` are preserved as supplied. The teammate's notes describe raw Modal exports and archive checks retained on their machine. This bundle contains their two proposal summaries plus the four new evaluation files. [Supplied Horizon notes](supplied/PROPOSAL_HORIZON_LR.txt) · [Supplied master notes](supplied/PROPOSAL.txt)

## Selected control

The control delivered by `pierbattisti-2114213` has SHA256 `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1`. I independently hashed the local run and bundled checkpoint and matched both to the new CE and position-bucket JSONs. The teammate independently matched the same SHA256 to the checkpoint in their training archive. Its existing associated training logs support **18,310 updates**, all **74 validations**, **2,999,910,400** targets, seed **1337**, one H100 and **1.9175417874** trainer GPU-hours with one start and no logged resume. The checkpoint's present storage location is separate from the original training job. [New frozen CE](../../../runs/horizon_lr_control/evaluations/2026-12-08/validation_check.json) · [Trainer logs](../../../runs/horizon_lr_control/metrics.jsonl)

| Evaluation observation | App | Function call | Image | Execution | Usage USD |
|---|---|---|---|---:|---:|
| December 6 frozen CE and position recheck | `ap-I1ZIVNag7ch4xE3dtp8f3a` | `fc-01M962F4WZE34WAWFJDQVKM3XS` | `im-o9GhjtghXoG6xgvB40J4Gu` | 24.969732 s | 0.05561652 |
| December 8 frozen CE, position CE and complete four-task repeat | `ap-ArRZPW5IgQXUFvYFykRLLz` | `fc-01M9B4E4NVYAH0HCEP6S69BPM8` | `im-o9GhjtghXoG6xgvB40J4Gu` | 287.863645 s | 0.36132815 |

The two evaluation jobs requested one H100 each, three CPU cores and 6,144 MiB RAM. Times and billing figures here come from the supplied recovery notes. The December 6 app usage includes container startup costs from the reported container error. The December 8 figure is a usage snapshot. Both app IDs are separate ledger entries. [December 6 validation recheck](../../../evaluate/recheck/horizon_lr_control_bs20_validation.json) · [December 8 evaluator log](../../../runs/horizon_lr_control/evaluations/2026-12-08/eval.log)

December 8 reproduces **3.008138969540596** at batch 20 and **2.97795038770086** CE over positions 256–2047. The unlimited zero-shot repeat covers the same pinned dataset revisions and example counts as the archived control benchmark. Its Avg4 is **44.550469%**, versus **44.485428%** in the earlier observation. The repeat benchmark JSON identifies the same checkpoint path and step as its adjacent checksum-bearing reports. It does not record its own checkpoint SHA or scoring batch. The older suite continues to anchor the previously reported comparison. [December 8 benchmark JSON](../../../runs/horizon_lr_control/evaluations/2026-12-08/evaluation.json) · [Earlier benchmark JSON](../../../runs/horizon_lr_control/evaluation.json)

## Joint 4× and original training job records

The joint-4× checkpoint is present in this workspace and bundle. Both local copies match SHA256 `5e2323910cbc83694f291af96f5ab4cefe6995f0ff7d6ba7be67860167ab42e4` in the archived evaluator JSON. Its batch-1 CE is **2.9946908336132765**, with **1.8971673635** trainer GPU-hours observed in the original logs. The teammate's new evaluation files concern the control only. [Joint-4× validation](../../../runs/horizon_lr_x4/validation_check.json) · [Joint-4× trainer logs](../../../runs/horizon_lr_x4/metrics.jsonl)

The teammate verified the six original control and joint-4× training artifacts against their local copies and investigated the November 29 H100 billing windows. The candidate apps returned `NotFoundError` on retained job lookups. The app costs below are recorded by Modal and the possible association comes from hourly usage only. The ledger leaves them **unassigned**. [Supplied billing and recovery notes](supplied/PROPOSAL_HORIZON_LR.txt)

| Possible training run | Candidate app | App usage USD |
|---|---|---:|
| Horizon control | `ap-f4M00ZwA07tKIRtMrO10g6` | 7.97677412 |
| Joint 4× | `ap-HFyhCbovZ6H3tjv1Fw0LdB` | 7.87204154 |

The exact outer training commands, historical deployed Git state, original training call and image IDs, GPU UUIDs, reserved VRAM and confirmed training app billing remain unavailable for these two runs. Their trainer startup records do preserve the effective hyperparameters. Reconstructed commands and recorded training arguments remain sufficient to describe the comparison, with the provenance limits stated in the report.

## Corpus evidence and remaining overlap work

The teammate reports retrieving identical `metadata.json` bytes from `filo-pierbatti3` and `pierbattisti-2114213` (SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`). The canonical fingerprint agrees with both local training start records, `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`. The teammate reports matching the four live training SHA256s, validation, tokenizer and file sizes in the selected control's storage account `pierbattisti-2114213` against the earlier hash inventory. Its CPU verification used one CPU, zero GPUs and zero training exposures in app `ap-wHhDQ1vHmVaZCLPvM4wWho`, call `fc-01M9B5YSZQCKGH47FKBT65YB7K`, image `im-q7IMY5b4abGThyYiMbt805`. Worker elapsed was **20.351369 s**, with a usage snapshot of **$0.00030471**. The original workspace `filo-pierbatti3` was paused and its full live shard rehash remains unavailable. [Supplied corpus verification](supplied/PROPOSAL_HORIZON_LR.txt)

The separately packaged AdamW volume audit establishes exact content overlap on **8,987 scored validation targets**. The teammate found no dedicated split, filtering or deduplication manifests in the accounts searched. The subsequent bounded passage scan covers validation and all four pinned benchmark splits. An instructor-held-out result remains unavailable. [AdamW corpus audit](../mercuri-2145783/horizon_lr_adamw_x4/CORPUS_AUDIT.md) · [Passage audit](../../PASSAGE_AUDIT.md)
