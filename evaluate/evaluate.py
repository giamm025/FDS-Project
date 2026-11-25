"""Run frozen validation loss and the four-task benchmark for each final checkpoint."""

import os
from pathlib import Path
import subprocess
import sys


def main():
    project_dir = Path(__file__).resolve().parent.parent
    output_dir = Path("benchmark/output")
    checkpoints = sorted(
        path.relative_to(project_dir)
        for path in (project_dir / "runs").glob("*/final_l3_mix.pt")
        if path.is_file()
    )
    if not checkpoints:
        print("Nessun checkpoint final_l3_mix.pt trovato in runs/.", file=sys.stderr)
        return 1

    (project_dir / output_dir).mkdir(parents=True, exist_ok=True)
    loss_batch_size = os.environ.get("BATCH_SIZE") or "20"
    for checkpoint in checkpoints:
        run_name = checkpoint.parent.name
        commands = (
            ["scripts/evaluate_loss.py", "--checkpoint", str(checkpoint),
             "--batch-size", loss_batch_size,
             "--out", str(output_dir / f"{run_name}_validation_check.json")],
            ["scripts/evaluate.py", "--checkpoint", str(checkpoint),
             "--data-dir", "baselines/validation", "--batch-size", "8",
             "--out", str(output_dir / f"{run_name}_evaluation.json")],
        )
        for command in commands:
            print(f"{run_name}: {command[0]}", flush=True)
            result = subprocess.run([sys.executable, *command], cwd=project_dir)
            if result.returncode:
                return result.returncode if result.returncode > 0 else 128 - result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
