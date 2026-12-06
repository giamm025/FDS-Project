"""Modal wrapper for MiniPLE Track A experiments on NVIDIA H100 (default).

Supported experiments:
- Horizon-scaled peak learning rates (`--lr`, `--muon-lr`, and the 1,500-update `--horizon-lr-pilot`).
  Matched launch commands are in proposals/PROPOSAL_HORIZON_LR.md.
- AdamW-only 4× peak (`--adamw-x4`) uses AdamW 0.0024 and Muon 0.0008.
  Train the bounded candidate with `modal run --detach modal_run.py --action train --adamw-x4 --horizon-lr-pilot`.
- Experiment 1: Iso-Parameter SwiGLU FFN (`--ffn-type swiglu --d-ff 2048`, plus `--ffn-type reglu2` ablation)
- Experiment 2: Partial RoPE on Global Layers (`--global-rope-fraction 0.5`, plus `1.0` full-RoPE ablation)
- Experiment 2 (PLE Static Scale): Fix 640:1 variance imbalance & BF16 truncation (`--ple-static-scale d_model`, plus `ple_dim` ablation)
- Cooldown Shape: `--decay-shape {linear,cosine,sqrt}`
- Full Softmax: `--sampled-softmax {pr360,off}`
- Matched Control: unchanged baseline (`--ffn-type relu2 --d-ff 3072 --global-rope-fraction 0.0 --ple-static-scale none`)

Design goals (aligned with docs/PROTOCOL.md, AGENTS.md, and $30 free-credit budget):
- Data preparation runs on CPU-only (2 cores, 4 GiB baseline, no GPU) to avoid paying for an idle GPU.
- Persistent Modal Volume ("miniple-storage", v2) stores prepared data, checkpoints,
  logs, and torch.compile caches so runs share data and resume cleanly.
- Training and evaluation default to 1x NVIDIA H100 (80 GB VRAM) + 3 CPUs / 6 GiB RAM. Override the GPU with --gpu if needed.
- Supports a bounded 200-step pilot (--pilot) and 1,500-step Horizon-LR pilot (--horizon-lr-pilot).

Quickstart (Experiment 2 — Partial RoPE 50%):
  1. pip install modal && modal setup
  2. modal run --detach modal_run.py --action prepare --pilot
  3. modal run --detach modal_run.py --action train --run-name pilot_partial_rope50 --global-rope-fraction 0.5 --pilot
  4. modal run --detach modal_run.py --action prepare
  5. modal run --detach modal_run.py --action train --run-name track_a_partial_rope50 --global-rope-fraction 0.5
  6. modal run --detach modal_run.py --action eval --run-name track_a_partial_rope50
  7. modal volume get miniple-storage runs/track_a_partial_rope50 ./runs/
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import modal

APP_NAME = "miniple-experiments"
VOLUME_NAME = "miniple-storage"
VOL_MOUNT = "/vol"
WORKSPACE = "/workspace"

# Verified Modal standard hourly rates (https://modal.com/pricing).
MODAL_GPU_HOURLY_USD: dict[str, float] = {
    "L4": 0.80,
    "A10": 1.10,
    "L40S": 1.95,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "RTX-PRO-6000": 3.03,
    "H100": 3.95,
    "H200": 4.54,
    "B200": 6.25,
    "B300": 7.10,
}
MODAL_CPU_HOURLY_USD = 0.0473   # per physical core / hr
MODAL_MEM_HOURLY_USD = 0.0080   # per GiB / hr
EST_STEADY_CPU_CORES = 3.0
EST_STEADY_MEM_GIB = 6.0
DEFAULT_GPU = "H100"
DEFAULT_BENCH_GPUS = "L4,A10,L40S,A100-40GB,H100"

FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)
LM_EVAL_SPEC = (
    "lm_eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@"
    "d6de81643928d653435c431bae19945d41d32520"
)

LOCAL_IGNORE = [
    ".git",
    ".venv",
    ".venv*",
    "runs",
    "modal_runs",
    "horizon_lr_1500",
    "data",
    "presentation",
    "assignment",
    "__pycache__",
    "**/__pycache__",
    "**/.pytest_cache",
    "baselines/3b/*.pt",
    "baselines/50b/*.pt",
]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Lightweight CPU image for data preparation (no flash-attn or liger-kernel needed).
prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "numpy>=1.26",
        "tokenizers>=0.20",
        "datasets==5.0.1",
        "tqdm>=4.66",
        "huggingface_hub>=0.24",
        "matplotlib>=3.8",
    )
    .env(
        {
            "OMP_NUM_THREADS": "4",
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": f"{VOL_MOUNT}/cache/hf",
        }
    )
    .add_local_dir(".", remote_path=WORKSPACE, ignore=LOCAL_IGNORE)
)

# Full GPU image matching scripts/install.sh (Python 3.12, PyTorch 2.8.0 cu128, Liger 0.8.4, FA 2.8.3.post1).
# Use explicit https://pypi.org/simple for --no-deps installs so Modal's local pip mirror doesn't time out.
gpu_base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git")
    .pip_install(
        "torch==2.8.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "numpy>=1.26",
        "tokenizers>=0.20",
        "datasets==5.0.1",
        "tqdm>=4.66",
        "huggingface_hub>=0.24",
        "matplotlib>=3.8",
        "packaging",
        "ninja",
        "psutil",
        "einops==0.8.2",
    )
    .run_commands(
        "pip install --no-deps --index-url https://pypi.org/simple liger-kernel==0.8.4",
        f"pip install --no-deps '{FLASH_ATTN_WHEEL}'",
    )
    .env(
        {
            "OMP_NUM_THREADS": "4",
            "TORCHINDUCTOR_COMPILE_THREADS": "4",
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": f"{VOL_MOUNT}/cache/hf",
            "TORCHINDUCTOR_CACHE_DIR": f"{VOL_MOUNT}/cache/inductor",
            "TRITON_CACHE_DIR": f"{VOL_MOUNT}/cache/triton",
        }
    )
)

base_image = gpu_base_image.add_local_dir(".", remote_path=WORKSPACE, ignore=LOCAL_IGNORE)
eval_image = gpu_base_image.pip_install(LM_EVAL_SPEC).add_local_dir(".", remote_path=WORKSPACE, ignore=LOCAL_IGNORE)


def _run_and_tee(cmd: list[str], log_path: Path, cwd: str = WORKSPACE, env: dict | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[modal_run] Executing: {' '.join(cmd)}", flush=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _resolve_d_ff(ffn_type: str, d_ff: int) -> int:
    if d_ff > 0:
        return d_ff
    return 3072 if ffn_type == "relu2" else 2048


def _budget_for_mode(pilot: bool, horizon_lr_pilot: bool = False) -> dict[str, int | str]:
    if horizon_lr_pilot:
        if pilot:
            raise ValueError("Choose either --pilot (200 updates) or --horizon-lr-pilot (1,500 updates).")
        # 714 L2-only + 286 stable mixed updates, followed by a 500-update cooldown.
        return {
            "data_subdir": "horizon_lr_1500",
            "stage1_tokens": 163_840_000,
            "mix_start_tokens": 116_981_760,
            "decay_tokens": 81_920_000,
            "warmup_tokens": 10_000_000,
            "eval_interval": 250,
            "save_interval": 1000,
        }
    if pilot:
        # 200 updates (32,768,000 tokens): warmup 20, L2-only 100, stable-mix 50, cooldown 50.
        return {
            "data_subdir": "pilot_32m",
            "stage1_tokens": 24_576_000,
            "mix_start_tokens": 16_384_000,
            "decay_tokens": 8_192_000,
            "warmup_tokens": 3_276_800,
            "eval_interval": 50,
            "save_interval": 100,
        }
    return {
        "data_subdir": "ultrafineweb_3b",
        "stage1_tokens": 2_100_000_000,
        "mix_start_tokens": 1_500_000_000,
        "decay_tokens": 900_000_000,
        "warmup_tokens": 10_000_000,
        "eval_interval": 250,
        "save_interval": 1000,
    }


@app.function(
    image=prep_image,
    cpu=2,
    memory=4096,
    timeout=21600,  # 6 hours max for CPU-only streaming data prep
    volumes={VOL_MOUNT: volume},
)
def prepare_data_cpu(pilot: bool = False, horizon_lr_pilot: bool = False) -> None:
    """Reconstruct training data on CPU-only (no GPU cost) and verify against frozen references."""
    cfg = _budget_for_mode(pilot, horizon_lr_pilot)
    data_dir = Path(VOL_MOUNT) / "data" / str(cfg["data_subdir"])
    log_path = data_dir / "prepare.log"

    try:
        if not (data_dir / "metadata.json").exists():
            cmd = [
                sys.executable,
                "-u",
                "prepare_data.py",
                "--out-dir",
                str(data_dir),
                "--stage1-tokens",
                str(cfg["stage1_tokens"]),
                "--decay-tokens",
                str(cfg["decay_tokens"]),
                "--mix-start-tokens",
                str(cfg["mix_start_tokens"]),
                "--val-tokens",
                "5000000",
                "--validation-reference",
                "baselines/validation/val_l2.bin",
                "--tokenizer-json",
                "baselines/validation/tokenizer.json",
            ]
            _run_and_tee(cmd, log_path)
        else:
            print(f"[modal_run] Found existing {data_dir / 'metadata.json'}; skipping preparation.", flush=True)

        # Always run CPU data & frozen reference verification.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        _run_and_tee(
            [sys.executable, "-u", "train.py", "--data-dir", str(data_dir), "--validate-data-only"],
            log_path,
            env=env,
        )
    finally:
        volume.commit()


@app.function(
    image=base_image,
    gpu=DEFAULT_GPU,
    cpu=3,
    memory=6144,
    timeout=86400,  # 24 hours max per Modal invocation; use --resume latest to continue if needed
    volumes={VOL_MOUNT: volume},
)
def train_on_l4(
    run_name: str,
    ffn_type: str = "relu2",
    d_ff: int = 0,
    local_window: int = 256,
    global_rope_fraction: float = 0.0,
    ple_static_scale: str = "none",
    seed: int = 1337,
    resume: str = "",
    pilot: bool = False,
    grad_checkpointing: bool = False,
    lr: float = 6e-4,
    muon_lr: float = 8e-4,
    horizon_lr_pilot: bool = False,
    n_kv_heads: int = 2,
    ple_pre_norm: bool = False,
    decay_shape: str = "linear",
    sampled_softmax: str = "pr360",
) -> None:
    """Train MiniPLE on 1x NVIDIA H100 (default, overridable via --gpu) with persistent checkpointing."""
    cfg = _budget_for_mode(pilot, horizon_lr_pilot)
    resolved_d_ff = _resolve_d_ff(ffn_type, d_ff)
    data_dir = Path(VOL_MOUNT) / "data" / str(cfg["data_subdir"])
    out_dir = Path(VOL_MOUNT) / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    if not (data_dir / "metadata.json").exists():
        mode_flag = " --horizon-lr-pilot" if horizon_lr_pilot else (" --pilot" if pilot else "")
        raise FileNotFoundError(
            f"Prepared data not found at {data_dir}. Run CPU preparation first:\n"
            f"  modal run --detach modal_run.py --action prepare{mode_flag}"
        )

    resume_path: Path | None = None
    if resume:
        resume_path = (out_dir / "latest.pt") if resume == "latest" else Path(resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    elif (out_dir / "metrics.jsonl").exists() or (out_dir / "latest.pt").exists():
        raise FileExistsError(
            f"Output directory {out_dir} already contains training artifacts. "
            "Use a new --run-name or pass --resume latest."
        )

    try:
        # Record hardware/software provenance per docs/PROTOCOL.md.
        env_cmd = (
            "nvidia-smi && python -c \""
            "import torch, flash_attn; "
            "from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss; "
            "print('torch:', torch.__version__, 'cuda:', torch.version.cuda, "
            "'flash_attn:', flash_attn.__version__, 'gpu:', torch.cuda.get_device_name(0))\""
        )
        env_out = subprocess.check_output(["bash", "-lc", env_cmd], text=True)
        (out_dir / "env.txt").write_text(env_out, encoding="utf-8")
        print(env_out, flush=True)

        # Validate data integrity on CPU before training.
        _run_and_tee(
            [sys.executable, "-u", "train.py", "--data-dir", str(data_dir), "--validate-data-only"],
            log_path,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        )

        cmd = [
            sys.executable,
            "-u",
            "train.py",
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--stage1-tokens", str(cfg["stage1_tokens"]),
            "--decay-tokens", str(cfg["decay_tokens"]),
            "--mix-start-tokens", str(cfg["mix_start_tokens"]),
            "--micro-batch", "20",
            "--grad-accum", "4",
            "--seq-len", "2048",
            "--local-window", str(local_window),
            "--n-kv-heads", str(n_kv_heads),
            "--global-rope-fraction", str(global_rope_fraction),
            "--ffn-type", ffn_type,
            "--d-ff", str(resolved_d_ff),
            "--ple-static-scale", ple_static_scale,
            "--ple-pre-norm" if ple_pre_norm else "--no-ple-pre-norm",
            "--lr", str(lr),
            "--muon-lr", str(muon_lr),
            "--warmup-tokens", str(cfg["warmup_tokens"]),
            "--decay-shape", decay_shape,
            "--attn", "flash",
            "--loss-backend", "liger",
            "--dtype", "bf16",
            "--sampled-softmax", sampled_softmax,
            "--full-softmax-at-decay",
            "--compile",
            "--compile-mode", "max-autotune-no-cudagraphs",
            "--log-interval", "10",
            "--eval-interval", str(cfg["eval_interval"]),
            "--eval-sequences", "128",
            "--save-interval", str(cfg["save_interval"]),
            "--seed", str(seed),
        ]
        if grad_checkpointing:
            cmd.append("--grad-checkpointing")
        if pilot and ple_pre_norm:
            cmd.append("--eval-at-start")
        if resume_path is not None:
            cmd.extend(["--resume", str(resume_path)])

        _run_and_tee(cmd, log_path)
    finally:
        volume.commit()


def _summarize_pilot_cost(metrics_path: Path, gpu: str, wall_seconds: float) -> dict[str, object]:
    """Compute steady-state Stage 1/Stage 2 throughput and projected full 3B Modal cost from metrics.jsonl."""
    stage1_tps: list[float] = []
    stage2_tps: list[float] = []
    eval_overhead_samples: list[float] = []
    prev_step: int | None = None
    prev_tps: float | None = None
    tokens_per_window = 10 * 20 * 4 * 2048  # log_interval=10

    if metrics_path.exists():
        for raw_line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            if rec.get("event") != "train":
                continue
            step = int(rec.get("step", 0))
            tps = float(rec.get("tokens_per_second", 0.0))
            if tps <= 0:
                continue
            cmin = int(rec.get("candidate_min", 0))
            cmax = int(rec.get("candidate_max", 0))
            # Skip compile warmup (steps <= 20) and windows immediately after eval/checkpoint (steps 60, 110, 160).
            is_post_eval = step in {60, 110, 160}
            if is_post_eval and prev_step == step - 10 and prev_tps and prev_tps > 0 and step in {60}:
                pure_window_s = tokens_per_window / prev_tps
                eval_window_s = tokens_per_window / tps
                if eval_window_s > pure_window_s:
                    eval_overhead_samples.append(eval_window_s - pure_window_s)
            if step >= 30 and not is_post_eval:
                if cmax < 32768:
                    stage1_tps.append(tps)
                elif cmin >= 32768:
                    stage2_tps.append(tps)
            prev_step = step
            prev_tps = tps

    s1_med = statistics.median(stage1_tps) if stage1_tps else 0.0
    s2_med = statistics.median(stage2_tps) if stage2_tps else s1_med
    eval_s = statistics.median(eval_overhead_samples) if eval_overhead_samples else 0.0

    # Full 3B run: 12,817 Stage 1 steps + 5,493 Stage 2 steps = 2,999,910,400 tokens, 74 evals, ~2 min compile.
    full_s1_tokens = 12_817 * 163_840
    full_s2_tokens = 5_493 * 163_840
    est_3b_s = (
        (full_s1_tokens / s1_med if s1_med > 0 else 0.0)
        + (full_s2_tokens / s2_med if s2_med > 0 else 0.0)
        + 74 * eval_s
        + 150.0  # compile + checkpointing overhead
    )
    est_3b_hours = est_3b_s / 3600.0
    gpu_rate = MODAL_GPU_HOURLY_USD.get(gpu, 0.0)
    cpu_mem_rate = EST_STEADY_CPU_CORES * MODAL_CPU_HOURLY_USD + EST_STEADY_MEM_GIB * MODAL_MEM_HOURLY_USD
    total_rate = gpu_rate + cpu_mem_rate
    return {
        "gpu": gpu,
        "gpu_hourly_usd": gpu_rate,
        "total_hourly_usd": round(total_rate, 4),
        "pilot_wall_s": round(wall_seconds, 1),
        "pilot_est_cost_usd": round((wall_seconds / 3600.0) * total_rate, 3),
        "stage1_tok_s": round(s1_med, 1),
        "stage2_tok_s": round(s2_med, 1),
        "est_3b_hours": round(est_3b_hours, 2),
        "est_3b_cost_usd": round(est_3b_hours * total_rate, 2),
    }


@app.function(
    image=prep_image,
    cpu=0.25,
    memory=512,
    timeout=14400,  # 4 hours max to orchestrate all sequential GPU pilots
    volumes={VOL_MOUNT: volume},
)
def benchmark_gpus_seq(
    run_prefix: str = "gpu_bench",
    gpus: list[str] | None = None,
    seed: int = 1337,
) -> list[dict[str, object]]:
    """Run a 200-step pilot sequentially across candidate GPUs and project exact 3B Modal costs."""
    gpu_list = gpus or [g.strip() for g in DEFAULT_BENCH_GPUS.split(",") if g.strip()]
    print(f"[gpu_bench] Preparing 200-step pilot_32m corpus (CPU-only)...", flush=True)
    prepare_data_cpu.remote(pilot=True, horizon_lr_pilot=False)

    results: list[dict[str, object]] = []
    for gpu in gpu_list:
        slug = gpu.lower().replace("-", "_")
        run_name = f"{run_prefix}_{slug}"
        print(f"\n[gpu_bench] === Starting 200-step pilot on {gpu} (run: {run_name}) ===", flush=True)
        t0 = time.monotonic()
        try:
            train_on_l4.with_options(gpu=gpu).remote(
                run_name=run_name,
                seed=seed,
                pilot=True,
            )
            wall_s = time.monotonic() - t0
            volume.reload()
            metrics_path = Path(VOL_MOUNT) / "runs" / run_name / "metrics.jsonl"
            row = _summarize_pilot_cost(metrics_path, gpu, wall_s)
            row["status"] = "ok"
            row["run_name"] = run_name
        except Exception as exc:
            wall_s = time.monotonic() - t0
            row = {
                "gpu": gpu,
                "run_name": run_name,
                "status": f"error: {exc}",
                "pilot_wall_s": round(wall_s, 1),
            }
            print(f"[gpu_bench] ERROR on {gpu}: {exc}", flush=True)
        results.append(row)

    summary_path = Path(VOL_MOUNT) / "runs" / f"{run_prefix}_cost_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    volume.commit()

    print("\n================ GPU COST BENCHMARK SUMMARY (PROJECTED 3B RUN) ================", flush=True)
    print(
        f"{'GPU':<12} {'$/hr*':>7} {'Pilot s':>8} {'Pilot $':>8} "
        f"{'S1 tok/s':>10} {'S2 tok/s':>10} {'Est 3B h':>9} {'Est 3B $':>9}  Status",
        flush=True,
    )
    for r in sorted(results, key=lambda x: x.get("est_3b_cost_usd", 1e9)):
        if r.get("status") == "ok":
            print(
                f"{r['gpu']:<12} {r['total_hourly_usd']:>7.3f} {r['pilot_wall_s']:>8.1f} "
                f"{r['pilot_est_cost_usd']:>8.3f} {r['stage1_tok_s']:>10,.0f} "
                f"{r['stage2_tok_s']:>10,.0f} {r['est_3b_hours']:>9.2f} "
                f"{r['est_3b_cost_usd']:>9.2f}  ok",
                flush=True,
            )
        else:
            print(f"{r['gpu']:<12} {'-':>7} {r['pilot_wall_s']:>8.1f} {'-':>8} {'-':>10} {'-':>10} {'-':>9} {'-':>9}  {r['status']}", flush=True)
    print(f"*Total $/hr includes GPU + est. {EST_STEADY_CPU_CORES} CPU + {EST_STEADY_MEM_GIB} GiB RAM.", flush=True)
    print(f"Saved JSON summary to {summary_path}", flush=True)
    return results


@app.function(
    image=eval_image,
    gpu=DEFAULT_GPU,
    cpu=3,
    memory=6144,
    timeout=7200,  # 2 hours max
    volumes={VOL_MOUNT: volume},
)
def evaluate_on_l4(
    run_name: str,
    run_benchmarks: bool = True,
    run_position_buckets: bool = True,
    batch_size: int = 8,
) -> None:
    """Run official frozen validation CE check, per-position bucket CE, and optional 4-task benchmarks."""
    out_dir = Path(VOL_MOUNT) / "runs" / run_name
    ckpt = out_dir / "final_l3_mix.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Final checkpoint not found: {ckpt}")
    log_path = out_dir / "eval.log"

    try:
        _run_and_tee(
            [
                sys.executable,
                "-u",
                "scripts/evaluate_loss.py",
                "--checkpoint", str(ckpt),
                "--data-dir", "baselines/validation",
                "--batch-size", "20",
                "--out", str(out_dir / "validation_check.json"),
            ],
            log_path,
        )
        if run_position_buckets:
            _run_and_tee(
                [
                    sys.executable,
                    "-u",
                    "evaluate/position_bucket_ce.py",
                    "--checkpoint", str(ckpt),
                    "--data-dir", "baselines/validation",
                    "--batch-size", "20",
                    "--out", str(out_dir / "position_bucket_ce.json"),
                ],
                log_path,
            )
        if run_benchmarks:
            _run_and_tee(
                [
                    sys.executable,
                    "-u",
                    "scripts/evaluate.py",
                    "--checkpoint", str(ckpt),
                    "--data-dir", "baselines/validation",
                    "--batch-size", str(batch_size),
                    "--out", str(out_dir / "evaluation.json"),
                ],
                log_path,
            )
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    action: str = "train",
    run_name: str | None = None,
    ffn_type: str = "relu2",
    d_ff: int = 0,
    local_window: int = 256,
    global_rope_fraction: float = 0.0,
    ple_static_scale: str = "none",
    seed: int = 1337,
    resume: str = "",
    pilot: bool = False,
    grad_checkpointing: bool = False,
    run_benchmarks: bool = True,
    run_position_buckets: bool = True,
    spawn: bool = False,
    lr: float | None = None,
    muon_lr: float = 8e-4,
    horizon_lr_pilot: bool = False,
    gpu: str = DEFAULT_GPU,
    gpus: str = DEFAULT_BENCH_GPUS,
    adamw_x4: bool = False,
    n_kv_heads: int = 2,
    ple_pre_norm: bool = False,
    decay_shape: str = "linear",
    sampled_softmax: str = "pr360",
) -> None:
    """Run the local recipe on Modal, or use --spawn with a current deployment."""
    if horizon_lr_pilot and pilot:
        raise ValueError("Choose only one pilot budget.")
    if adamw_x4:
        if action not in {"train", "eval"}:
            raise ValueError("--adamw-x4 selects a training or evaluation run.")
        if lr not in (None, 2.4e-3) or muon_lr != 8e-4:
            raise ValueError("--adamw-x4 requires --lr 0.0024 and --muon-lr 0.0008.")
        lr = 2.4e-3
        if run_name is None:
            prefix = "pilot_1500_" if horizon_lr_pilot else "pilot_200_" if pilot else ""
            run_name = f"{prefix}horizon_lr_adamw_x4"
    if run_name is None:
        run_name = "track_a_partial_rope50"
    if lr is None:
        lr = 6e-4
    if action == "prepare":
        fn_name = "prepare_data_cpu"
        kwargs = {"pilot": pilot, "horizon_lr_pilot": horizon_lr_pilot}
    elif action == "train":
        if not all(math.isfinite(rate) and rate > 0 for rate in (lr, muon_lr)):
            raise ValueError("--lr and --muon-lr must be positive finite learning rates.")
        if n_kv_heads <= 0 or 8 % n_kv_heads != 0:
            raise ValueError(f"Invalid --n-kv-heads value: {n_kv_heads!r} (must divide n_heads=8).")
        if ple_static_scale not in {"none", "d_model", "ple_dim"}:
            raise ValueError(
                f"Invalid --ple-static-scale value: {ple_static_scale!r} (expected 'none', 'd_model', or 'ple_dim')."
            )
        if decay_shape not in {"linear", "cosine", "sqrt"}:
            raise ValueError(
                f"Invalid --decay-shape value: {decay_shape!r} (expected 'linear', 'cosine', or 'sqrt')."
            )
        if sampled_softmax not in {"pr360", "off"}:
            raise ValueError(
                f"Invalid --sampled-softmax value: {sampled_softmax!r} (expected 'pr360' or 'off')."
            )
        fn_name = "train_on_l4"
        kwargs = {
            "run_name": run_name,
            "ffn_type": ffn_type,
            "d_ff": d_ff,
            "local_window": local_window,
            "n_kv_heads": n_kv_heads,
            "global_rope_fraction": global_rope_fraction,
            "ple_static_scale": ple_static_scale,
            "ple_pre_norm": ple_pre_norm,
            "decay_shape": decay_shape,
            "sampled_softmax": sampled_softmax,
            "seed": seed,
            "resume": resume,
            "pilot": pilot,
            "grad_checkpointing": grad_checkpointing,
            "lr": lr,
            "muon_lr": muon_lr,
            "horizon_lr_pilot": horizon_lr_pilot,
        }
    elif action == "eval":
        fn_name = "evaluate_on_l4"
        kwargs = {
            "run_name": run_name,
            "run_benchmarks": run_benchmarks,
            "run_position_buckets": run_position_buckets,
        }
    elif action == "bench-gpus":
        fn_name = "benchmark_gpus_seq"
        gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
        if not gpu_list:
            raise ValueError("--gpus must contain at least one GPU name.")
        kwargs = {
            "run_prefix": run_name,
            "gpus": gpu_list,
            "seed": seed,
        }
    else:
        raise ValueError(f"Unknown --action {action!r}; expected one of: prepare, train, eval, bench-gpus")

    if spawn:
        deployed_fn = modal.Function.from_name(APP_NAME, fn_name)
        if action in {"train", "eval"} and gpu != DEFAULT_GPU:
            deployed_fn = deployed_fn.with_options(gpu=gpu)
        call = deployed_fn.spawn(**kwargs)
        print(f"Spawned {action} job on deployed app '{APP_NAME}': {call.object_id}", flush=True)
        print("Safe to close this terminal / turn off your PC.", flush=True)
    else:
        fn = app.registered_functions[fn_name]
        if action in {"train", "eval"} and gpu != DEFAULT_GPU:
            fn = fn.with_options(gpu=gpu)
        fn.remote(**kwargs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Spawn a deployed Modal job and exit immediately.")
    parser.add_argument("--action", choices=["prepare", "train", "eval", "bench-gpus"], default="train")
    parser.add_argument("--run-name")
    parser.add_argument("--ffn-type", default="relu2")
    parser.add_argument("--d-ff", type=int, default=0)
    parser.add_argument("--local-window", type=int, default=256)
    parser.add_argument("--n-kv-heads", type=int, default=2)
    parser.add_argument("--global-rope-fraction", type=float, default=0.0)
    parser.add_argument("--ple-static-scale", choices=("none", "d_model", "ple_dim"), default="none")
    parser.add_argument("--ple-pre-norm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--decay-shape", choices=("linear", "cosine", "sqrt"), default="linear")
    parser.add_argument("--sampled-softmax", choices=("pr360", "off"), default="pr360")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", default="")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--horizon-lr-pilot", action="store_true")
    parser.add_argument("--adamw-x4", action="store_true", help="Use the 4x AdamW peak with baseline Muon.")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--muon-lr", type=float, default=8e-4)
    parser.add_argument("--gpu", default=DEFAULT_GPU, help="GPU type for train/eval (default: H100; e.g. H100, A100-40GB, L40S, A10, L4)")
    parser.add_argument("--gpus", default=DEFAULT_BENCH_GPUS, help="Comma-separated GPU list for --action bench-gpus")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--no-benchmarks", dest="run_benchmarks", action="store_false")
    parser.add_argument("--no-position-buckets", dest="run_position_buckets", action="store_false")
    main(**vars(parser.parse_args()), spawn=True)
