# MiniPLE Track A submission

Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213), Francesco Giammaria (2108040)

The selected recipe raises the AdamW peak from 0.0006 to 0.0024 and keeps Muon at 0.0008. At **2,999,910,400** training targets and **146,496,016** parameters in each arm, it reduced frozen next-token CE from **3.008139** to **2.989155**. The joint 4× AdamW and Muon ablation scored **2.994691**. All controlled experiments were executed on **one NVIDIA H100 80GB HBM3 GPU per run on Modal** (`modal_run.py`), preserving a single-GPU matched-hardware comparison; the result uses one seed on the public development set with disclosed training overlap. [Final report](REPORT.md)

| What to review | Files |
|---|---|
| Experiment design and all measured variants | [Master proposal and family index](../proposals/PROPOSAL.md) · [Selected AdamW experiment](../proposals/PROPOSAL_ADAM.md) |
| Machine-readable result and raw evidence | [Result record](result.json) · [Experiment ledger](evidence/experiment_ledger.csv) · [Raw run folders](runs/) · [Historical attempts](evidence/historical_attempts.md) |
| Figures and source data | [Validation CE](figures/validation_ce.png) · [Training objectives](figures/training_objectives.png) · [Figures and CSVs](figures/) · [All-run comparison](../evaluate/output/comparison.png) |
| Demonstration and failure case | [Recorded scoring and generation](evidence/demo.json) · [Early Muon lead and final reversal](REPORT.md#validation-and-training-curves) |
| Correctness, corpus audit, and cost | [Check logs](evidence/checks/) · [Corpus audit](evidence/corpus/CORPUS_AUDIT.md) · [Passage audit](evidence/PASSAGE_AUDIT.md) · [Modal usage](evidence/modal_usage_by_app.csv) |

## Checkpoint delivery and reproduction

The separate course artifact is `track_a_checkpoints.tar`. It includes the selected final checkpoint, matched control and joint-4× ablation, plus their integrity manifest. In a clean checkout, extract it at the repository root and verify the checkpoint and frozen-reference bytes. The evaluator writes its output below the ignored `runs/` directory.

```bash
tar -xf /path/to/track_a_checkpoints.tar
sha256sum -c submission/SHA256SUMS
python scripts/evaluate_loss.py --checkpoint runs/horizon_lr_adamw_x4/final_l3_mix.pt \
  --data-dir baselines/validation --device cuda --dtype bf16 --batch-size 20 \
  --out runs/adamw_reproduced_validation.json
```

The selected run's checkpoint SHA256 is `c223849c0d1862b7b9d4e6b0ba1e15b64e1a4482c8c1ba0d9141497bed6ab793`. Use the matching Linux/CUDA environment and the same frozen files for the reported CE. The report includes commands for the control, zero-shot suite, and fixed-prompt generation. [Hash manifest](SHA256SUMS) · [Reproduction commands](REPORT.md#correctness-reproduction-and-demonstration) · [Environment setup](../docs/SETUP.md)
