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

  echo "Valutazione di $run_name"
  python3 scripts/evaluate.py \
    --checkpoint "$checkpoint" \
    --data-dir baselines/validation \
    --batch-size 8 \
    --out "benchmark/output/${run_name}_evaluation.json"
done

if [ "$found" -eq 0 ]; then
  echo "Nessun checkpoint final_l3_mix.pt trovato in runs/." >&2
  exit 1
fi
