"""Modal wrapper for MiniPLE Track A experiments on L4 GPU + 4 CPU cores.

Supports both:
- Experiment 1: Iso-Parameter SwiGLU FFN (`--ffn-type swiglu --d-ff 2048`, plus `--ffn-type reglu2` ablation)
- Experiment 2: Partial RoPE on Global Layers (`--global-rope-fraction 0.5`, plus `1.0` full-RoPE ablation)
- Matched Control: unchanged baseline (`--ffn-type relu2 --d-ff 3072 --global-rope-fraction 0.0`)

Design goals (aligned with docs/PROTOCOL.md, AGENTS.md, and $30 free-credit budget):
- Data preparation runs on CPU-only (4 cores, no GPU) to avoid paying for an idle L4.
- Persistent Modal Volume ("miniple-storage", v2) stores prepared data, checkpoints,
  logs, and torch.compile caches so runs share data and resume cleanly across 24h timeouts.
- Training and evaluation run on 1x NVIDIA L4 (24 GB VRAM) + 4 physical CPU cores.
- Supports a bounded 200-step pilot (--pilot) before committing to a full 3B scratch run.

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

import os
from pathlib import Path
import subprocess
import sys

import modal

APP_NAME = "miniple-experiments"
VOLUME_NAME = "miniple-storage"
VOL_MOUNT = "/vol"
WORKSPACE = "/workspace"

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
    "runs",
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


def _budget_for_mode(pilot: bool) -> dict[str, int | str]:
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
    cpu=4,
    memory=16384,
    timeout=21600,  # 6 hours max for CPU-only streaming data prep
    volumes={VOL_MOUNT: volume},
)
def prepare_data_cpu(pilot: bool = False) -> None:
    """Reconstruct training data on CPU-only (no GPU cost) and verify against frozen references."""
    cfg = _budget_for_mode(pilot)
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
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=86400,  # 24 hours max per Modal invocation; use --resume latest to continue if needed
    volumes={VOL_MOUNT: volume},
)
def train_on_l4(
    run_name: str,
    ffn_type: str = "relu2",
    d_ff: int = 0,
    local_window: int = 256,
    global_rope_fraction: float = 0.0,
    seed: int = 1337,
    resume: str = "",
    pilot: bool = False,
    grad_checkpointing: bool = False,
) -> None:
    """Train MiniPLE on 1x NVIDIA L4 (24 GB) + 4 CPU cores with persistent checkpointing."""
    cfg = _budget_for_mode(pilot)
    resolved_d_ff = _resolve_d_ff(ffn_type, d_ff)
    data_dir = Path(VOL_MOUNT) / "data" / str(cfg["data_subdir"])
    out_dir = Path(VOL_MOUNT) / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    if not (data_dir / "metadata.json").exists():
        raise FileNotFoundError(
            f"Prepared data not found at {data_dir}. Run CPU preparation first:\n"
            f"  modal run --detach modal_run.py --action prepare{' --pilot' if pilot else ''}"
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
            "--global-rope-fraction", str(global_rope_fraction),
            "--ffn-type", ffn_type,
            "--d-ff", str(resolved_d_ff),
            "--lr", "6e-4",
            "--muon-lr", "8e-4",
            "--warmup-tokens", str(cfg["warmup_tokens"]),
            "--attn", "flash",
            "--loss-backend", "liger",
            "--dtype", "bf16",
            "--sampled-softmax", "pr360",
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
        if resume_path is not None:
            cmd.extend(["--resume", str(resume_path)])

        _run_and_tee(cmd, log_path)
    finally:
        volume.commit()


@app.function(
    image=eval_image,
    gpu="L4",
    cpu=4,
    memory=16384,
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
    run_name: str = "track_a_partial_rope50",
    ffn_type: str = "relu2",
    d_ff: int = 0,
    local_window: int = 256,
    global_rope_fraction: float = 0.0,
    seed: int = 1337,
    resume: str = "",
    pilot: bool = False,
    grad_checkpointing: bool = False,
    run_benchmarks: bool = True,
    run_position_buckets: bool = True,
    spawn: bool = False,
    spawn: bool = False,
) -> None:
    """Entry point for Modal CLI.

    Use `modal run --detach modal_run.py --spawn ...` for long jobs so the
    local terminal exits immediately and you can safely turn off your PC.
    """
    """Entry point for Modal CLI.

    Use `modal run --detach modal_run.py --spawn ...` for long jobs so the
    local terminal exits immediately and you can safely turn off your PC.
    """
    if action == "prepare":
        fn, kwargs = prepare_data_cpu, {"pilot": pilot}
        fn, kwargs = prepare_data_cpu, {"pilot": pilot}
    elif action == "train":
        fn, kwargs = train_on_l4, {
            "run_name": run_name,
            "ffn_type": ffn_type,
            "d_ff": d_ff,
            "local_window": local_window,
            "global_rope_fraction": global_rope_fraction,
            "seed": seed,
            "resume": resume,
            "pilot": pilot,
            "grad_checkpointing": grad_checkpointing,
        }
        fn, kwargs = train_on_l4, {
            "run_name": run_name,
            "ffn_type": ffn_type,
            "d_ff": d_ff,
            "local_window": local_window,
            "global_rope_fraction": global_rope_fraction,
            "seed": seed,
            "resume": resume,
            "pilot": pilot,
            "grad_checkpointing": grad_checkpointing,
        }
    elif action == "eval":
        fn, kwargs = evaluate_on_l4, {
            "run_name": run_name,
            "run_benchmarks": run_benchmarks,
            "run_position_buckets": run_position_buckets,
        }
        fn, kwargs = evaluate_on_l4, {
            "run_name": run_name,
            "run_benchmarks": run_benchmarks,
            "run_position_buckets": run_position_buckets,
        }
    else:
        raise ValueError(f"Unknown --action {action!r}; expected one of: prepare, train, eval")

    if spawn:
        deployed_fn = modal.Function.from_name(APP_NAME, fn.info.function_name)
        call = deployed_fn.spawn(**kwargs)
        print(f"Spawned {action} job on deployed app '{APP_NAME}': {call.object_id}", flush=True)
        print("Safe to close this terminal / turn off your PC.", flush=True)
    else:
        fn.remote(**kwargs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Spawn a deployed Modal job and exit immediately.")
    parser.add_argument("--action", choices=["prepare", "train", "eval"], default="train")
    parser.add_argument("--run-name", default="track_a_partial_rope50")
    parser.add_argument("--ffn-type", default="relu2")
    parser.add_argument("--d-ff", type=int, default=0)
    parser.add_argument("--local-window", type=int, default=256)
    parser.add_argument("--global-rope-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", default="")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--no-benchmarks", action="store_true")
    parser.add_argument("--no-position-buckets", action="store_true")
    cli_args = parser.parse_args()

    if cli_args.action == "prepare":
        fn_name, kwargs = "prepare_data_cpu", {"pilot": cli_args.pilot}
    elif cli_args.action == "train":
        fn_name, kwargs = "train_on_l4", {
            "run_name": cli_args.run_name,
            "ffn_type": cli_args.ffn_type,
            "d_ff": cli_args.d_ff,
            "local_window": cli_args.local_window,
            "global_rope_fraction": cli_args.global_rope_fraction,
            "seed": cli_args.seed,
            "resume": cli_args.resume,
            "pilot": cli_args.pilot,
            "grad_checkpointing": cli_args.grad_checkpointing,
        }
    else:
        fn_name, kwargs = "evaluate_on_l4", {
            "run_name": cli_args.run_name,
            "run_benchmarks": not cli_args.no_benchmarks,
            "run_position_buckets": not cli_args.no_position_buckets,
        }

    deployed = modal.Function.from_name(APP_NAME, fn_name)
    call = deployed.spawn(**kwargs)
    print(f"Spawned {cli_args.action} job ({fn_name}): {call.object_id}", flush=True)
    print("Safe to close this terminal / turn off your PC.", flush=True)
