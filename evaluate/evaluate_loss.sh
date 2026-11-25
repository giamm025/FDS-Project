#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

mkdir -p benchmark/output
found=0
for checkpoint in runs/*/final_l3_mix.pt; do
  [ -f "$checkpoint" ] || continue
  found=1
  run_name=$(basename "$(dirname "$checkpoint")")

  echo "Validazione di $run_name"
  python3 scripts/evaluate_loss.py \
    --checkpoint "$checkpoint" \
    --batch-size "${BATCH_SIZE:-20}" \
    --out "benchmark/output/${run_name}_validation_check.json"
done

if [ "$found" -eq 0 ]; then
  echo "Nessun checkpoint final_l3_mix.pt trovato in runs/." >&2
  exit 1
fi
