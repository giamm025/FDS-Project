#!/usr/bin/env bash
# Default 3B-token single-GPU recipe, initialized from scratch.
# Peak learning rates can be set separately for auxiliary AdamW (--lr) and Muon (--muon-lr).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:-runs/baseline_3b}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
gpu_id="${GPU_ID:-0}"
stage1_tokens="${STAGE1_TOKENS:-2100000000}"
decay_tokens="${DECAY_TOKENS:-900000000}"
mix_start_tokens="${MIX_START_TOKENS:-1500000000}"
warmup_tokens="${WARMUP_TOKENS:-10000000}"
lr="${LR:-6e-4}"
muon_lr="${MUON_LR:-8e-4}"
sampled_softmax="${SAMPLED_SOFTMAX:-pr360}"
local_window="${LOCAL_WINDOW:-256}"
n_kv_heads="${N_KV_HEADS:-2}"
global_rope_fraction="${GLOBAL_ROPE_FRACTION:-0.0}"
ffn_type="${FFN_TYPE:-relu2}"
d_ff="${D_FF:-}"
ple_static_scale="${PLE_STATIC_SCALE:-none}"
ple_pre_norm="${PLE_PRE_NORM:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }
resume=0
resume_args=()
usage="Usage: GPU_ID=0 OUT_DIR=runs/my_run bash scripts/train.sh [--lr RATE] [--muon-lr RATE] [--sampled-softmax pr360|off] [--local-window N] [--n-kv-heads 1|2|4|8] [--global-rope-fraction F] [--ffn-type relu2|swiglu|reglu2] [--d-ff N] [--ple-static-scale none|d_model|ple_dim] [--ple-pre-norm|--no-ple-pre-norm] [--resume CHECKPOINT]"
while (( $# > 0 )); do
  case "$1" in
    --lr|--muon-lr)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      if [[ "$1" == --lr ]]; then lr="$2"; else muon_lr="$2"; fi
      shift 2
      ;;
    --lr=*)
      lr="${1#--lr=}"
      shift
      ;;
    --muon-lr=*)
      muon_lr="${1#--muon-lr=}"
      shift
      ;;
    --resume)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      resume=1
      [[ -f "$2" ]] || { echo "Checkpoint not found: $2" >&2; exit 1; }
      resume_args=(--resume "$2")
      shift 2
      ;;
    --resume=*)
      resume=1
      ckpt="${1#--resume=}"
      [[ -f "$ckpt" ]] || { echo "Checkpoint not found: $ckpt" >&2; exit 1; }
      resume_args=("$1")
      shift
      ;;
    --sampled-softmax)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      sampled_softmax="$2"
      shift 2
      ;;
    --sampled-softmax=*)
      sampled_softmax="${1#--sampled-softmax=}"
      shift
      ;;
    --local-window)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      local_window="$2"
      shift 2
      ;;
    --local-window=*)
      local_window="${1#--local-window=}"
      shift
      ;;
    --n-kv-heads)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      n_kv_heads="$2"
      shift 2
      ;;
    --n-kv-heads=*)
      n_kv_heads="${1#--n-kv-heads=}"
      shift
      ;;
    --global-rope-fraction)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      global_rope_fraction="$2"
      shift 2
      ;;
    --global-rope-fraction=*)
      global_rope_fraction="${1#--global-rope-fraction=}"
      shift
      ;;
    --ffn-type)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      ffn_type="$2"
      shift 2
      ;;
    --ffn-type=*)
      ffn_type="${1#--ffn-type=}"
      shift
      ;;
    --d-ff)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      d_ff="$2"
      shift 2
      ;;
    --d-ff=*)
      d_ff="${1#--d-ff=}"
      shift
      ;;
    --ple-static-scale)
      (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
      ple_static_scale="$2"
      shift 2
      ;;
    --ple-static-scale=*)
      ple_static_scale="${1#--ple-static-scale=}"
      shift
      ;;
    --ple-pre-norm)
      ple_pre_norm=1
      shift
      ;;
    --no-ple-pre-norm)
      ple_pre_norm=0
      shift
      ;;
    *)
      echo "$usage" >&2
      exit 2
      ;;
  esac
done
for rate in "$lr" "$muon_lr"; do
  if ! LC_ALL=C awk '
    /^[+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ {
      valid = ($0 + 0 > 0 && $0 + 0 <= 1.7976931348623157e308)
    }
    END { exit !(NR == 1 && valid) }
  ' <<< "$rate"; then
    echo "Invalid peak learning rate: $rate (expected a positive finite number)" >&2
    exit 2
  fi
done
case "$sampled_softmax" in
  pr360|off) ;;
  *)
    echo "Invalid --sampled-softmax value: $sampled_softmax (expected 'pr360' or 'off')" >&2
    exit 2
    ;;
esac
if [[ ! "$local_window" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid --local-window value: $local_window (expected a positive integer)" >&2
  exit 2
fi
case "$n_kv_heads" in
  1|2|4|8) ;;
  *)
    echo "Invalid --n-kv-heads value: $n_kv_heads (expected 1, 2, 4, or 8)" >&2
    exit 2
    ;;
esac
if [[ ! "$global_rope_fraction" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]]; then
  echo "Invalid --global-rope-fraction value: $global_rope_fraction (expected a float in [0.0, 1.0])" >&2
  exit 2
fi
case "$ffn_type" in
  relu2|swiglu|reglu2) ;;
  *)
    echo "Invalid --ffn-type value: $ffn_type (expected 'relu2', 'swiglu', or 'reglu2')" >&2
    exit 2
    ;;
esac
if [[ -z "$d_ff" ]]; then
  if [[ "$ffn_type" == "relu2" ]]; then
    d_ff=3072
  else
    d_ff=2048
  fi
fi
if [[ ! "$d_ff" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid --d-ff value: $d_ff (expected a positive integer)" >&2
  exit 2
fi
case "$ple_static_scale" in
  none|d_model|ple_dim) ;;
  *)
    echo "Invalid --ple-static-scale value: $ple_static_scale (expected 'none', 'd_model', or 'ple_dim')" >&2
    exit 2
    ;;
esac
case "$ple_pre_norm" in
  0) ple_pre_norm_flag=--no-ple-pre-norm ;;
  1) ple_pre_norm_flag=--ple-pre-norm ;;
  *)
    echo "Invalid PLE_PRE_NORM value: $ple_pre_norm (expected 0 or 1)" >&2
    exit 2
    ;;
esac
if (( ! resume )) && [[ -e "$out_dir/metrics.jsonl" || -e "$out_dir/latest.pt" ]]; then
  echo "Output directory already contains training. Use OUT_DIR for a fresh run or --resume PATH." >&2
  exit 1
fi
trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT

for reference in baselines/validation/val_l2.bin baselines/validation/tokenizer.json; do
  [[ -f "$reference" ]] || { echo "Missing frozen course reference: $reference" >&2; exit 1; }
done
if [[ ! -f "$data_dir/metadata.json" ]]; then
  printf '%s\n' preparing_data >"$out_dir/status"
  prepare_args=(--out-dir "$data_dir"
    --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens"
    --mix-start-tokens "$mix_start_tokens" --val-tokens 5000000
    --validation-reference baselines/validation/val_l2.bin
    --tokenizer-json baselines/validation/tokenizer.json)
  "$python_bin" -u prepare_data.py "${prepare_args[@]}" \
    2>&1 | tee -a "$out_dir/prepare.log"
fi
printf '%s\n' validating_data >"$out_dir/status"
CUDA_VISIBLE_DEVICES="" "$python_bin" -u train.py --data-dir "$data_dir" --validate-data-only \
  2>&1 | tee -a "$out_dir/prepare.log"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
printf '%s\n' waiting_for_gpu >"$out_dir/status"
while [[ -n "$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo "$(date -Is) Waiting for GPU $gpu_id" >>"$out_dir/job.log"
  sleep 60
done
printf '%s\n' training >"$out_dir/status"
sampled_softmax_args=(--sampled-softmax "$sampled_softmax")
if [[ "$sampled_softmax" == "pr360" ]]; then
  sampled_softmax_args+=(--full-softmax-at-decay)
fi
"$python_bin" -u train.py --data-dir "$data_dir" --out-dir "$out_dir" \
  --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens" \
  --mix-start-tokens "$mix_start_tokens" \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 --local-window "$local_window" \
  --n-kv-heads "$n_kv_heads" \
  --global-rope-fraction "$global_rope_fraction" \
  --ffn-type "$ffn_type" --d-ff "$d_ff" \
  --ple-static-scale "$ple_static_scale" "$ple_pre_norm_flag" \
  --lr "$lr" --muon-lr "$muon_lr" --warmup-tokens "$warmup_tokens" \
  --attn flash --loss-backend liger --dtype bf16 \
  "${sampled_softmax_args[@]}" \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337 \
  ${resume_args[@]+"${resume_args[@]}"} 2>&1 | tee -a "$out_dir/train.log"
printf '%s\n' complete >"$out_dir/status"
