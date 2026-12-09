"""Run a read-only checkpoint demonstration in the recorded Modal evaluation image."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import modal


APP = modal.App("miniple-track-a-final-demo")
VOLUME = modal.Volume.from_name("miniple-storage", create_if_missing=False)
WORKSPACE = "/workspace"
RUN = "horizon_lr_adamw_x4"
CHECKPOINT_SHA256 = "c223849c0d1862b7b9d4e6b0ba1e15b64e1a4482c8c1ba0d9141497bed6ab793"
PROMPT = "The reason for the experiment was"

image = modal.Image.from_id("im-rYeD0OcxUPNwZYgQfv3z2S").add_local_file(
    __file__, "/root/modal_final_demo.py"
)
if modal.is_local():
    source = Path.cwd()
    if not (source / "scripts/evaluate_loss.py").is_file():
        raise ValueError("Run from the repository root")
    for filename in (
        "attention_sinks.py", "data_progress.py", "inference.py", "model.py", "muon.py",
        "sampled_softmax.py", "tokenizer_utils.py", "train.py", "validation_reference.py",
        "scripts/evaluate_loss.py", "scripts/generate.py",
        "baselines/validation/metadata.json", "baselines/validation/tokenizer.json",
        "baselines/validation/val_l2.bin",
    ):
        image = image.add_local_file(source / filename, f"{WORKSPACE}/{filename}")


@APP.function(image=image, gpu="H100", cpu=3, memory=6144, timeout=180, retries=0,
              include_source=False, volumes={"/vol": VOLUME.with_mount_options(read_only=True)})
def demonstrate():
    checkpoint = Path(f"/vol/runs/{RUN}/final_l3_mix.pt")
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Unexpected AdamW checkpoint SHA256")
    with tempfile.TemporaryDirectory() as directory:
        validation_out = Path(directory) / "validation.json"
        common = ["--checkpoint", str(checkpoint), "--data-dir", "baselines/validation"]
        validation_command = [
            "scripts/evaluate_loss.py", *common, "--device", "cuda", "--dtype", "bf16",
            "--batch-size", "20", "--out", str(validation_out),
        ]
        generated_command = [
            "scripts/generate.py", *common, "--prompt", PROMPT, "--max-new-tokens", "64",
            "--temperature", "0", "--seed", "1337", "--no-compile", "--no-cuda-graph",
        ]
        subprocess.run([sys.executable, *validation_command], cwd=WORKSPACE, check=True, capture_output=True, text=True)
        generated = subprocess.run([sys.executable, *generated_command], cwd=WORKSPACE,
                                   check=True, capture_output=True, text=True)
        return {
            "modal_call_id": modal.current_function_call_id(),
            "validation": json.loads(validation_out.read_text()),
            "validation_arguments": validation_command,
            "generation_arguments": generated_command,
            "generation_stdout": generated.stdout,
        }


@APP.local_entrypoint()
def main():
    report = demonstrate.remote()
    output = Path(os.environ.get("MINIPLE_DEMO_OUTPUT", "submission/evidence/demo.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"Modal call {report['modal_call_id']}; frozen CE {report['validation']['loss']:.12f}")
