# Point 2 closeout and remaining limitations

The available owner evidence has been reconciled for the selected AdamW-only run, the Horizon control and the joint-4× ablation. The December 8 control evaluation is stored beside the earlier evaluation, and both comparator checkpoints independently matched their recorded SHA256s in this workspace and bundle. [Report](REPORT.md) · [Teammate evidence](evidence/modal/teammate_2026-12-08/PROVENANCE.md) · [AdamW evidence](evidence/modal/mercuri-2145783/horizon_lr_adamw_x4/PROVENANCE.md)

## 2.1 Job provenance

| Run | Evidence available | Original records unavailable |
|---|---|---|
| AdamW-only | Shell launch lines, training and evaluation calls and images, container times, requested resources and billing. The local Git reflog places HEAD at `6b97ea6` at training launch. | Launch-time working-tree diff, physical GPU UUID, reserved VRAM and cache startup state. |
| Horizon control | SHA-matched checkpoint and associated original trainer logs. The owner supplied December 6 and 8 evaluation calls, image and usage. The December 8 full evaluation reproduces batch-20 CE **3.008138969540596**. | Original training call, image, literal outer command, deployed Git state, GPU UUID and reserved VRAM. |
| Joint 4× | SHA-matched checkpoint, original logs and archived full evaluation. | Original training call, image, literal outer command, deployed Git state, GPU UUID and reserved VRAM. |

The teammate searched both Modal profiles for the original training deployments. Retained app and job records were unavailable. The effective training arguments are recorded in the existing `start` entries. Reopen this part only if a dated launch log, source snapshot or billing-to-job record surfaces. [Training lineage and lookup results](evidence/modal/teammate_2026-12-08/PROVENANCE.md#joint-4-and-original-training-job-records)

## 2.2 Corpus and overlap

The AdamW workspace's seven live SHA256s are verified from the direct audit. The teammate reports matching live hashes in the selected control's storage workspace `pierbattisti-2114213`. Both of their workspaces have matching prepared metadata. The original workspace `filo-pierbatti3` was paused and its full live shard rehash remains unavailable. The current-volume hashes and logged metadata fingerprints are recorded separately from historical immutability. [Direct live hash audit](evidence/modal/mercuri-2145783/horizon_lr_adamw_x4/live_corpus_exposure_audit.json) · [Teammate hash audit summary](evidence/modal/teammate_2026-12-08/PROVENANCE.md#corpus-evidence-and-remaining-overlap-work)

Exact packed content overlap covers **8,987 of 262,144 scored validation targets**. A bounded near-overlap scan flagged **21 of 357** eligible validation spans and measured training passage matches for the four pinned benchmark splits. The report carries the official frozen scores and discloses both findings. An independent document-disjoint held-out score and full-item benchmark leakage adjudication remain unavailable. [Overlap findings](evidence/PASSAGE_AUDIT.md) · [Data protocol](../docs/PROTOCOL.md#data-and-benchmark-integrity)

## 2.3 Cost reconciliation

The three focal training logs account for **5.90215 trainer GPU-hours**. The 16 downloaded runs account for at least **30.58435 trainer GPU-hours**. The per-app ledger records **$10.20864393 attributable usage** across recovered training, evaluations and CPU jobs, including the final demo and passage audit. It retains **$15.84881566** from two possible original training apps as unassigned. The full project total remains unknown because broader older expenses, missing billing records and failed-attempt tails have incomplete run attribution. Dollar usage figures are distinct from logged GPU-hours and credit/payment amounts. [Per-app cost ledger](evidence/modal_usage_by_app.csv) · [Trainer time segments](evidence/training_segments.csv) · [Historical attempts](evidence/historical_attempts.md)

## Instructor and delivery items

The brief specifies one RTX 3090. The measured matched comparison used one H100 per run. Instructor acceptance or a course-required RTX 3090 repeat remains an external decision. The demonstration is recorded. The selected checkpoint and two comparator checkpoints are packaged separately for the course artifact channel. The assignment files do not specify that channel's destination. [Recorded demo](evidence/demo.json) · [Submission index](README.md) · [Course deliverables](../docs/DELIVERABLES.md)
