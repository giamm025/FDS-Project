# LaTeX Report Divergence & Assignment Gap Audit (`submission/report/`)

This document records (1) every divergence of `submission/report/` from `fds_project_report_template/`, and (2) every assignment requirement from `docs/PROTOCOL.md`, `docs/DELIVERABLES.md`, `docs/TRACKS.md`, `templates/REPORT.md`, and `track_a_consegna.md` that is either missing in the underlying submission data or abbreviated/omitted in the 2-page PDF due to the strict 2-page body cap (with pointers to full artifacts under `submission/`).

---

## 1. Divergences from `fds_project_report_template/`

1. **Missing author emails and institutional affiliations (`main.tex`):**
   - `fds_project_report_template/main.tex` shows placeholder `Institution`, address, and `{\tt\small ...@i1.org}` lines inside `\author{...}`.
   - No author emails or institutional affiliations appear anywhere in the repository (`submission/`, `proposals/`, `docs/`, `README.md`, or `.py` files). Rather than inventing emails or affiliations, `\author{...}` lists only the four verified student names and matriculation numbers (`Daniele Zu (2114393)`, `Lorenzo Mercuri (2145783)`, `Filippo Pierbattisti (2114213)`, `Francesco Giammaria (2108040)`) in two compact lines.
   - **Action needed if required by instructor:** Insert official Sapienza / institutional affiliation and student email addresses into `submission/report/main.tex` if desired, and verify the body still ends on Page 2.
2. **Title handling (`\title{\vspace*{-1.5cm}}`):**
   - Retained the exact `\title{\vspace*{-1.5cm}}` default from `fds_project_report_template/main.tex` (and `sec/0_abstract.tex` guidance: *"INCLUDE THE TRACK YOU CHOSE IN THIS SECTION (you can also add a title, but it will remove a bit of space)"*) to preserve vertical space for the strict 2-page body limit. **Track A (Quality at Equal Tokens)** is explicitly stated in the opening sentence of `sec/0_abstract.tex` and again in `sec/1_intro.tex`.
3. **Enabled `preamble.tex` layout tweaks:**
   - Enabled `\usepackage{microtype}` (commented-out in the template's `preamble.tex` specifically for tightening text near the 2-page limit).
   - Enabled compact paragraph spacing (`\renewcommand{\paragraph}[1]{\vspace{.28em}\noindent\textbf{#1.}}`), caption spacing (`\setlength{\abovecaptionskip}{.3em}`, `\setlength{\belowcaptionskip}{-.2em}`), and float spacing (`\textfloatsep`, `\dbltextfloatsep`, `\floatsep`) to keep the full body strictly within Pages 1--2.
   - Kept `\documentclass[10pt,twocolumn,letterpaper]{article}`, `\usepackage{cvpr}`, `\centering` (no `center` environments), `booktabs` tables, and numbered 9-pt Times references via `{\small \bibliographystyle{ieeenat_fullname} \bibliography{main}}`.
4. **Bibliography placement (`\clearpage` before References):**
   - Added `\clearpage` before the bibliography block in `main.tex` so References begin cleanly at the top of Page 3 with zero body prose, tables, or figures spilling onto Page 3.
5. **Table and figure compaction:**
   - All 16 controlled H100 runs are consolidated in a single full-width `table*` (`\scriptsize`, `\renewcommand{\arraystretch}{0.85}`, `\setlength{\tabcolsep}{2.4pt}`, GPU-hours rounded to 3 decimal places, family controls abbreviated `H`/`P`/`B` and expanded in the caption). Full unrounded values and attempt segments live in `submission/evidence/experiment_ledger.csv` and `submission/evidence/training_segments.csv`.
   - The 4-task zero-shot benchmark table (`tab:benchmarks`) displays raw/normalized accuracy to 2 decimal places (`\scriptsize`, `\renewcommand{\arraystretch}{0.86}`, `\setlength{\tabcolsep}{2.8pt}`) and Avg4 to 3 decimal places; exact 3-decimal raw/normalized scores, sample counts, and standard errors live in `submission/REPORT.md` and `submission/runs/*/evaluation.json`.
   - Only the primary validation curve figure (`submission/report/figures/validation_ce.pdf`, vector remake of `submission/figures/validation_ce.svg` styled to match CVPR Times typography) is embedded in the 2-page body; the secondary training-objectives figure remains at `submission/figures/training_objectives.svg` (and `.png`/`.csv`).
6. **Conservative, repo-verified bibliography (`main.bib`):**
   - To avoid fabricating unverified author lists, titles, venues, or years not present in the repository, `main.bib` cites only URLs, arXiv IDs, and pinned Hugging Face dataset revisions explicitly recorded in `muon.py`, `docs/READING.md`, `prepare_data.py`, `proposals/PROPOSAL.md`, and `submission/runs/horizon_lr_adamw_x4/evaluation.json`, marking undated web/dataset revisions as `year = {undated}` (avoiding `ieeenat_fullname.bst` empty-year warnings without inventing publication years) and inserting `\allowbreak` mid-hash to prevent line overflow. Techniques mentioned by name without repo citations (AdamW, RMSNorm, RoPE, SwiGLU, ReLU$^2$, GQA/MHA, Attention Sinks, Gemma-4-inspired PLE, WSD, PR360 sampled softmax, FlashAttention, Liger Kernel) are described in prose without fabricated BibTeX entries.

---

## 2. Assignment Requirements Missing in Underlying Data

These items are requested by `docs/PROTOCOL.md`, `docs/DELIVERABLES.md`, `docs/TRACKS.md`, `templates/REPORT.md`, or `track_a_consegna.md` and are **not present or incomplete in the underlying `submission/` data** (cannot be filled without new runs or billing exports):

1. **Course RTX 3090 hardware departure (`docs/PROTOCOL.md`, `docs/TRACKS.md`):** All 16 controlled runs and pilots ran on single **Modal NVIDIA H100 80GB HBM3** GPUs (`modal_run.py`) rather than the course RTX 3090 (24 GB). Single-GPU matched-hardware comparability is preserved, but wall-clock/hardware portability to RTX 3090 is unverified.
2. **Single seed (`1337`) only (`docs/PROTOCOL.md`):** Multi-seed confirmation (e.g., seeds `1338`, `1339`) was not executed; results are explicitly framed as single-seed / preliminary.
3. **Instructor held-out test set pending (`docs/PROTOCOL.md`, `submission/result.json`):** `submission/result.json` records `"Instructor-held-out result pending availability"`; all claims are public dev-set only.
4. **Validation overlap and benchmark passage leakage unadjudicated (`docs/PROTOCOL.md`, `submission/evidence/corpus/CORPUS_AUDIT.md`, `submission/evidence/PASSAGE_AUDIT.md`):** Exact packed-token overlap covers `8,987 / 262,144` (`3.43%`) scored validation targets across 15 spans; a 16-token passage screen flagged `21 / 357` validation spans plus `39` HellaSwag, `3` PIQA, `3` ARC-Easy, and `1` ARC-Challenge items. Full-item, paraphrase, and answer-key leakage remain unadjudicated.
5. **Peak reserved VRAM missing (`docs/PROTOCOL.md`, `submission/result.json`):** Only peak allocated VRAM (`19.29 GiB` for control and `adamw_x4`, `21.00 GiB` for `a3_mha_kv8`, `19.31 GiB` for `swiglu_d2048`) was recorded; `peak_reserved_gib` is `null`.
6. **Unconsolidated cross-attempt Modal billing (`docs/PROTOCOL.md`, `submission/result.json`, `submission/evidence/modal_usage_by_app.csv`):** Direct Modal billing export covers `$10.20864393` (selected run + control evals + demo + passage audit), while `all_attempts_total_usd` and `all_attempts_gpu_hours` are `null` across the `>= 30.58435` H100 GPU-h of exploratory runs and failed/interrupted attempts.
7. **Preprocessing / offline data preparation wall-clock missing (`docs/PROTOCOL.md`, `submission/result.json`):** `preprocessing_seconds` is `null` (only `$0.00027835` CPU prep cost is recorded for `ultrafineweb_3b`).
8. **Missing environment fields in `submission/result.json`:** `gpu_uuid`, `gpu_power_clock_policy`, `package_versions_file`, `ephemeral_storage_mib`, `threads`, and `compile_cache_policy.startup_state` are `null`.
9. **Confounded Muon LR / weight-decay mechanism (`submission/REPORT.md`):** Scaling Muon LR (`0.0008 -> 0.0032`) simultaneously scales step size and integrated weight decay (`1.2426 -> 4.9706`); separating these requires a constant-$\eta\lambda$ ablation not yet run.
10. **Incomplete replay / predecessor logs (`submission/evidence/historical_attempts.md`, `submission/evidence/training_segments.csv`):** Replayed runs (`horizon_lr_muon_x4` `>= 119.6M` replay; `ple_scale_d_model` `>= 268.7M` replay) report lower bounds without exact replay totals or resume-input hashes; the cancelled initial SwiGLU run (`ap-WIEQaUg1kDp5B36J59ZyUX`) and the predecessor of `track_a_partial_rope50_h100_retry1` lack full logs/costs.
11. **Zero-shot benchmark divergence (`submission/REPORT.md`):** `horizon_lr_adamw_x4` lowers frozen CE by `-0.018984` nats but trails matched control by `-0.442 pp` Avg4 (`44.043%` vs. `44.485%`; `-0.507 pp` vs. Dec 8 repeat `44.550%`), whereas `horizon_lr_x4` reaches `44.851%` Avg4.

---

## 3. Assignment Details Abbreviated/Omitted Due to the 2-Page PDF Cap

All abbreviated details remain preserved in full in the submission package:

| Omitted / Abbreviated in 2-Page PDF | Full Artifact Path |
|---|---|
| Exact software/driver stack (`driver 620.70.06`, `PyTorch 2.8.0+cu128`, `CUDA 12.8`, `FlashAttention 2.8.3.post1`, `torch.compile` `max-autotune-no-cudagraphs`) | `submission/result.json`, `submission/runs/horizon_lr_adamw_x4/env.txt`, `submission/runs/horizon_lr_control/env.txt` |
| Packed corpus path (`/vol/data/ultrafineweb_3b`), logged fingerprint (`2d5d8beb...`), and metadata SHA256 (`72b2c7cd...`) | `submission/result.json`, `submission/evidence/corpus/metadata.json`, `submission/evidence/corpus/live_corpus_exposure_audit.json` |
| Full 64-char SHA256 hashes & comparator prefixes (`control` `743bb1e8`, `horizon_lr_x4` `5e232391`, validation `cd9b0e5c`, tokenizer `78025606`, corpus shards) | `submission/SHA256SUMS`, `proposals/PROPOSAL.md`, `submission/evidence/corpus/metadata.json` |
| Full local `train.sh`, `evaluate_loss.py` (b20 BF16), `evaluate.py` (b8), and `generate.py` (`temp=0`, 64 tok, seed 1337) reproduction commands | `submission/REPORT.md` (lines 93--119), `proposals/PROPOSAL_ADAM.md` |
| Training-loss curves split by PR360 candidate count (`10,240` / `14,336` / `32,768`) | `submission/figures/training_objectives.svg`, `submission/figures/training_objectives.csv` |
| All 16 runs' full precision metrics, attempt segments, and per-step validation curves | `submission/evidence/experiment_ledger.csv`, `submission/evidence/training_segments.csv`, `submission/figures/validation_ce.csv` |
| Detailed 200-step, 1,500-step, GPU throughput pilots & failed attempt log | `submission/evidence/historical_attempts.md` |
| Full 4-bucket position CE breakdown (`0-255`, `256-511`, `512-1023`, `1024-2047`, `256-2047`) | `submission/runs/horizon_lr_adamw_x4/position_bucket_ce.json`, `submission/runs/horizon_lr_control/evaluations/2026-12-08/position_bucket_ce.json` |
| Full zero-shot benchmark JSONs (sample counts, exact 3-decimal metrics, SEs, task revisions) | `submission/runs/horizon_lr_adamw_x4/evaluation.json`, `submission/runs/horizon_lr_control/evaluation.json`, `submission/runs/horizon_lr_x4/evaluation.json` |
| Verbatim 64-token greedy generation output and CLI arguments | `submission/evidence/demo.json`, `submission/scripts/modal_final_demo.py` |
| Exact corpus & 16-token passage contamination reports | `submission/evidence/corpus/CORPUS_AUDIT.md`, `submission/evidence/corpus/live_corpus_exposure_audit.json`, `submission/evidence/PASSAGE_AUDIT.md` |
| Per-app Modal billing table (`$0.42` control evals, `$0.03` demo, `$0.002` audit) and container wall-clock breakdowns | `submission/evidence/modal_usage_by_app.csv`, `submission/evidence/billing/billing_by_resource.json` |
| Machine-readable result record & check logs (`unittest` 27.62s, `check_starter`, `verify_artifacts`) | `submission/result.json`, `submission/evidence/checks/` |
