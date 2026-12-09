"""Rebuild the Track A figures and ledgers from the packaged logs."""

import csv
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
EVIDENCE = ROOT / "evidence"
MAIN = "horizon_lr_adamw_x4"
CONTROL = "horizon_lr_control"
JOINT = "horizon_lr_x4"
BUDGET = 2_999_910_400
TARGET = 3.0081611946225166
TOKENS_PER_STEP = 163_840
FINGERPRINT = "2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3"
RUNS = {
    CONTROL: ("AdamW 1× / Muon 1×", CONTROL, "Matched control"),
    MAIN: ("AdamW 4× / Muon 1×", CONTROL, "Selected improvement"),
    JOINT: ("AdamW 4× / Muon 4×", CONTROL, "Improvement; primary ablation"),
    "horizon_lr_muon_x4": ("AdamW 1× / Muon 4×", CONTROL, "Higher CE with replay"),
    "ablation_a1_muon_2x": ("AdamW 1× / Muon 2×", CONTROL, "Inconclusive"),
    "ablation_a3_mha_kv8": ("Full MHA, 8 KV heads", CONTROL, "Best screening CE; +6.04% parameters"),
    "ablation_a4_ple_pre_norm": ("PLE pre-norm", CONTROL, "Exploratory improvement"),
    "ple_scale_none": ("Unscaled static PLE", "ple_scale_none", "PLE scale control"),
    "ablation_a2_ple_scale_ple_dim": ("Static PLE ×8", "ple_scale_none", "Exploratory improvement"),
    "ple_scale_d_model": ("Static PLE ×√640", "ple_scale_none", "Lower CE with replay"),
    "baseline": ("PR360 / NoPE / linear / ReLU²", "baseline", "H100 family control"),
    "partial_rope50": ("50% rotary on global layers", "baseline", "Inconclusive"),
    "full_softmax": ("Full vocabulary throughout", "baseline", "Inconclusive"),
    "swiglu_d2048": ("SwiGLU FFN, width 2,048", "baseline", "Inconclusive"),
    "cooldown_cosine": ("Cosine cooldown", "baseline", "Inconclusive; shared stem"),
    "cooldown_sqrt": ("Square-root cooldown", "baseline", "Inconclusive; shared stem"),
}
BENCHMARKS = (
    ("hellaswag", "acc_norm"),
    ("piqa", "acc"),
    ("arc_easy", "acc"),
    ("arc_challenge", "acc_norm"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_run(name):
    folder = ROOT / "runs" / name
    with (folder / "metrics.jsonl").open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    indices = [index for index, row in enumerate(events) if row["event"] == "start"]
    if events[-1]["event"] != "complete" or events[-1]["tokens"] != BUDGET:
        raise ValueError(f"{name}: missing exact-budget completion")
    start = events[indices[0]]
    validation = {}
    train = {}
    attempts = []
    for number, (left, right) in enumerate(zip(indices, indices[1:] + [len(events)]), start=1):
        segment = events[left:right]
        launch = segment[0]
        if (
            launch["schedule"]["tokens_per_step"] != TOKENS_PER_STEP
            or launch["schedule"]["data_fingerprint"] != FINGERPRINT
            or launch["args"]["seed"] != 1337
        ):
            raise ValueError(f"{name}: unexpected schedule or seed")
        last_step = max(row["step"] for row in segment if "step" in row)
        attempts.append({
            "run": name,
            "segment": number,
            "start_step": launch["step"],
            "last_observed_step": last_step,
            "resume_input": launch["resume"],
            "elapsed_trainer_seconds": segment[-1]["time_unix"] - launch["time_unix"],
            "observed_new_targets": (last_step - launch["step"]) * TOKENS_PER_STEP,
            "last_event": segment[-1]["event"],
            "interval_status": "completed" if segment[-1]["event"] == "complete" else "lower bound",
        })
        validation.update({row["step"]: row for row in segment if row["event"] == "validation"})
        train.update({row["step"]: row for row in segment if row["event"] == "train"})

    report = read_json(folder / "validation_check.json")
    if name == CONTROL:
        recheck = read_json(ROOT / "runs/horizon_lr_control/evaluations/2026-12-08/validation_check.json")
        if recheck["checkpoint_sha256"] != report["checkpoint_sha256"]:
            raise ValueError("Horizon batch-20 control recheck uses different checkpoint bytes")
        report = recheck
    benchmarks = read_json(folder / "evaluation.json")
    if benchmarks["limit"] is not None or not benchmarks["zero_shot"] or benchmarks["truncated_requests"]:
        raise ValueError(f"{name}: benchmark coverage is incompatible")
    train_log = (folder / "train.log").read_text(encoding="utf-8", errors="replace")
    params = re.search(r"^trainable parameters: ([0-9,]+)", train_log, re.MULTILINE)
    peaks = re.findall(r"peak ([\d.]+) GiB", train_log)
    return {
        "start": start,
        "attempts": attempts,
        "train": train,
        "validation": validation,
        "report": report,
        "benchmark": benchmarks["results"],
        "parameters": int(params[1].replace(",", "")),
        "peak_allocated_gib": max(map(float, peaks)),
    }


def audit_grid(runs):
    with (ROOT.parent / "evaluate/output/comparison.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for name, run in runs.items():
        curve = {int(row["step"]): float(row[name]) for row in rows if row[name]}
        if curve != {step: row["loss"] for step, row in run["validation"].items()}:
            raise ValueError(f"{name}: CSV and trainer validation differ")
    for step, row in runs[MAIN]["validation"].items():
        if row["loss"] >= runs[CONTROL]["validation"][step]["loss"]:
            raise ValueError(f"Unexpected ranking at update {step}")


def build_ledger(runs):
    rows = []
    for name, (change, control, status) in RUNS.items():
        run = runs[name]
        report = run["report"]
        attempts = run["attempts"]
        observed_new = sum(row["observed_new_targets"] for row in attempts)
        inherited = attempts[0]["start_step"] * TOKENS_PER_STEP
        scores = [run["benchmark"][task][f"{metric},none"] for task, metric in BENCHMARKS]
        rows.append({
            "run": name,
            "change": change,
            "family_control": control,
            "seed": run["start"]["args"]["seed"],
            "gpu": "NVIDIA H100 80GB HBM3",
            "data_fingerprint": run["start"]["schedule"]["data_fingerprint"],
            "final_checkpoint_sha256": report["checkpoint_sha256"],
            "final_checkpoint_targets": report["training_tokens"],
            "observed_new_targets": observed_new,
            "inherited_targets": inherited,
            "actual_trajectory_exposure_lower_bound": observed_new + inherited,
            "observed_replayed_targets": observed_new + inherited - BUDGET,
            "exposure_and_time_status": "lower bound" if len(attempts) > 1 else "single logged trainer segment",
            "standalone_ce": report["loss"],
            "eval_batch": report["batch_size"],
            "delta_vs_family_control": report["loss"] - runs[control]["report"]["loss"],
            "parameters": run["parameters"],
            "trainer_gpu_hours": sum(row["elapsed_trainer_seconds"] for row in attempts) / 3600,
            "peak_allocated_gib": run["peak_allocated_gib"],
            "final_targets_per_second": run["train"][18310]["tokens_per_second"],
            "hellaswag_acc_norm": scores[0],
            "piqa_acc": scores[1],
            "arc_easy_acc": scores[2],
            "arc_challenge_acc_norm": scores[3],
            "avg4": sum(scores) / len(scores),
            "decision": status,
            "effective_config": f"runs/{name}/metrics.jsonl",
            "historical_deploy_evidence": "Modal H100 (modal_run.py)",
        })
    write_csv(EVIDENCE / "experiment_ledger.csv", rows)
    write_csv(EVIDENCE / "training_segments.csv", [
        entry for run in runs.values() for entry in run["attempts"]
    ])


def mark_boundaries(ax, schedule):
    for key, label in (
        ("mix_start_scheduled_tokens", "L3 mix starts"),
        ("stage1_scheduled_tokens", "Cooldown starts"),
    ):
        boundary = schedule[key] / 1e9
        ax.axvline(boundary, color="#68727b", linewidth=1, linestyle="--")
        low, high = ax.get_xlim()
        if low <= boundary <= high:
            near_right = high - boundary < 0.06 * (high - low)
            ax.annotate(label, (boundary, 0.98), xycoords=ax.get_xaxis_transform(),
                        xytext=(-3 if near_right else 3, 0), textcoords="offset points",
                        ha="right" if near_right else "left", rotation=90, va="top",
                        fontsize=8, color="#485461")


def save_figure(fig, basename):
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"{basename}.{extension}", dpi=190)
    plt.close(fig)


def create_figures(runs):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.23,
    })
    colors = {CONTROL: "#34495e", MAIN: "#007d72", JOINT: "#aa5023",
              "horizon_lr_muon_x4": "#815594", "ablation_a1_muon_2x": "#767676"}
    styles = {CONTROL: "--", MAIN: "-", JOINT: "-.",
              "horizon_lr_muon_x4": ":", "ablation_a1_muon_2x": (0, (5, 2, 1, 2, 1, 2))}
    selected = (CONTROL, MAIN, JOINT, "horizon_lr_muon_x4", "ablation_a1_muon_2x")
    schedule = runs[MAIN]["start"]["schedule"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    validation_rows = []
    for name in selected:
        points = list(runs[name]["validation"].values())
        validation_rows.extend({
            "run": name,
            "step": row["step"],
            "checkpoint_targets": row["tokens"],
            "full_vocabulary_ce": row["loss"],
        } for row in points)
        label = RUNS[name][0] + (" (replayed)" if name == "horizon_lr_muon_x4" else "")
        for ax in axes:
            ax.plot([row["tokens"] / 1e9 for row in points], [row["loss"] for row in points],
                    label=label, color=colors[name], linestyle=styles[name],
                    linewidth=2.25 if name == MAIN else 1.65)
    labels = ("Full training trajectory", "Cooldown detail")
    for ax, title in zip(axes, labels):
        ax.axhline(TARGET, color="#5e6459", linewidth=1.1, linestyle=(0, (2, 4)),
                   label="Historical 3B CE (3.008161)")
        ax.set(title=title, xlabel="Targets on checkpoint trajectory (billions)", ylabel="Validation CE (nats)")
    axes[0].set_xlim(0, 3.05)
    axes[1].set(xlim=(2.075, 3.015), ylim=(2.976, 3.27))
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=3, fontsize=9, frameon=False)
    for ax in axes:
        mark_boundaries(ax, schedule)
    fig.suptitle("Horizon learning-rate experiments on the frozen validation set", fontweight="bold")
    save_figure(fig, "validation_ce")
    write_csv(FIGURES / "validation_ce.csv", validation_rows)

    train_rows = []
    for name in (CONTROL, MAIN):
        train_rows.extend({
            "run": name,
            "step": row["step"],
            "targets": row["tokens"],
            "training_ce": row["loss"],
            "candidate_min": row["candidate_min"],
            "candidate_max": row["candidate_max"],
            "averaged_steps": row["averaged_steps"],
        } for row in runs[name]["train"].values())
    write_csv(FIGURES / "training_objectives.csv", train_rows)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), layout="constrained")
    for ax, width in zip(axes, (10240, 14336, 32768)):
        bounds = []
        for name in (CONTROL, MAIN):
            rows = [row for row in train_rows if row["run"] == name
                    and row["candidate_min"] == row["candidate_max"] == width]
            values = [row["targets"] / 1e9 for row in rows]
            bounds.extend(values)
            ax.plot(values, [row["training_ce"] for row in rows], color=colors[name],
                    linestyle=styles[name], linewidth=1.4, label=RUNS[name][0])
        ax.set(title=f"Sampled {width:,}" if width != 32768 else "Full vocabulary",
               xlabel="Targets trained (billions)", ylabel="Training CE (nats)")
        step = 0.012 if width == 14336 else 0.035
        ax.set_xlim(max(0, min(bounds) - step), max(bounds) + step)
        mark_boundaries(ax, schedule)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=2, fontsize=9, frameon=False)
    fig.suptitle("Control and AdamW-only training loss by objective", fontweight="bold")
    save_figure(fig, "training_objectives")


def main():
    FIGURES.mkdir(exist_ok=True)
    EVIDENCE.mkdir(exist_ok=True)
    runs = {name: read_run(name) for name in RUNS}
    audit_grid(runs)
    build_ledger(runs)
    create_figures(runs)
    print(f"PASS: {len(runs)} run records match comparison.csv; {len(runs[MAIN]['validation'])} main evaluations.")


if __name__ == "__main__":
    main()
