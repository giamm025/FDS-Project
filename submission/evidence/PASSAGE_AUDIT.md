# Training overlap closeout

The original exact-content audit found 15 validation span occurrences in the consumed training prefixes, covering **8,987 of the 262,144 scored targets (3.43%)**. A separate read-only CPU scan checked the same **2,999,910,400** training targets using the SHA256-verified shards and the frozen tokenizer. It did not change the validation split or scoring. [Exact-content audit](modal/mercuri-2145783/horizon_lr_adamw_x4/CORPUS_AUDIT.md) · [Passage scan output](passage_audit.json)

The passage scan marked **21 of 357 eligible validation spans**. Eligibility required at least four distinct non-overlapping 16-token passages. To be flagged, at least 80% of a validation span's passages had to occur in a single training span. A flagged span can include an already documented exact match. These counts cannot be added to compute contamination prevalence.

| Pinned evaluation split | Total examples | Examples with at least one 16-token passage | Examples with a passage found in training |
|---|---:|---:|---:|
| HellaSwag validation | 10,042 | 10,042 | 39 |
| PIQA validation | 1,838 | 1,441 | 3 |
| ARC-Easy test | 2,376 | 1,894 | 3 |
| ARC-Challenge test | 1,172 | 1,046 | 1 |

The benchmark scan uses the pinned raw prompts and choices, including prompt–choice pairs. Matching passages can reflect shared source material or boilerplate. This test measures passage reuse and cannot establish full-example or answer leakage, or rule out paraphrase and shorter matches. The public development CE is reported on the official frozen split. Independent generalization requires a document-disjoint held-out split. [Scanner and data revisions](../scripts/modal_passage_audit.py) · [Token scanner](../scripts/scan_passages.cpp)
