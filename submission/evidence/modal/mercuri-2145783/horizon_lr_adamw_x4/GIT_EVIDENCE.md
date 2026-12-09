# Git checkout and historical environment evidence

The local repository reflog and recovered Modal app records give the following sequence on **2026-12-02** (Europe/Rome).

| Time | Recorded event |
|---|---|
| 15:52:04 | Local HEAD changed to `6b97ea6ee56c6f9d91a855c3561d87899e8e4480`, which added the AdamW-only flag |
| 15:58:42 | Modal created the AdamW training app |
| 17:54:37 | Local HEAD changed to `8a079d45d208c7a76a49f03b4cc0b3e3ae5eabf7` |
| 18:04:50 | Modal created the AdamW evaluation app |
| 18:23:23 | Local HEAD changed to `9b85a28d1805fb608d51cdd008945c6f9ca6d177`, containing the new evaluation results |

The interval from `6b97ea6` to `8a079d4` changed Markdown documentation only. A Git diff restricted to Python, shell scripts, requirements and frozen validation assets is empty. The local checkout evidence makes `6b97ea6` the supported training revision and `8a079d4` the evaluation revision. The reflog records local HEAD, and both ephemeral Modal application histories are empty. A deployment-time source snapshot or diff would establish whether extra edits were mounted. [Training app](train_app_info.json) · [Evaluation app](evaluation_app_info.json)

```bash
git reflog show HEAD --date=iso --format='%H %gD %gs'
git diff --name-status 6b97ea6 8a079d4
git diff --name-status 6b97ea6 8a079d4 -- '*.py' '*.sh' 'requirements*.txt' 'baselines/validation/*'
```

The `6b97ea6` launcher configures a persistent TorchInductor cache at `/vol/cache/inductor` and Triton cache at `/vol/cache/triton`, with four OMP and four compile threads. The actual training log confirms `torch.compile` mode `max-autotune-no-cudagraphs`. Startup cache occupancy, hit/miss counts, physical GPU UUID and PyTorch peak reserved VRAM were not captured in the recovered records. The training code logged allocated memory and the measured peak is **19.29 GiB**. [Training log](../../../../runs/horizon_lr_adamw_x4/train.log) · [GPU banner](../../../../runs/horizon_lr_adamw_x4/env.txt)
