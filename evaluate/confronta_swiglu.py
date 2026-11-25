"""Verify and compare Track A Experiment 1 runs (ReLU^2 control vs SwiGLU / ReGLU^2).

Adapted from evaluate/confronta_cooldown.py to follow docs/PROTOCOL.md and TODO.md:
- Validates metrics.jsonl start/completion metadata, ffn_type, d_ff, seed, tokens/step,
  micro-batch x grad-accum geometry, and resume counts.
- Scans train.log for NaN/inf/Traceback errors, trainable parameter counts, and peak VRAM.
- Marks data-mix start (step 9,155 / 1.5B tokens), cooldown start (step 12,817 / 2.1B tokens),
  and historical 3B reference CE (3.0081611946225166, context only) on plots.
- Computes delta = CE(candidate) - CE(control) (negative = candidate better).
- Exports CSV and plots to evaluate/output/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

MIX_START_STEP = 9_155
STAGE1_STEP = 12_817
TOTAL_STEP = 18_310
TOK_PER_STEP = 163_840
EXPECTED_PARAMS = 146_496_016
HISTORICAL_3B_CE = 3.0081611946225166

PEAK_RE = re.compile(r"peak\s+([0-9]+(?:\.[0-9]+)?)\s+GiB")
PARAM_RE = re.compile(r"trainable parameters:\s*([0-9,]+)")
ERROR_RE = re.compile(r"\b(nan|inf|traceback|runtimeerror|outofmemoryerror)\b", re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def inspect_train_log(run_dir: Path) -> dict:
    log_path = run_dir / "train.log"
    if not log_path.exists():
        return {"exists": False, "peaks_gib": [], "params": [], "error_lines": []}
    peaks: list[float] = []
    params: list[int] = []
    error_lines: list[str] = []
    for idx, line in enumerate(log_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        for match in PEAK_RE.findall(line):
            peaks.append(float(match))
        for match in PARAM_RE.findall(line):
            params.append(int(match.replace(",", "")))
        if ERROR_RE.search(line) and "select_algorithm.py" not in line:
            error_lines.append(f"L{idx}: {line.strip()[:140]}")
    return {
        "exists": True,
        "peaks_gib": peaks,
        "max_peak_gib": max(peaks) if peaks else None,
        "params": sorted(set(params)),
        "error_lines": error_lines,
    }


def estimate_active_seconds(rows: list[dict]) -> float:
    """Sum elapsed wall time per continuous segment between start events."""
    segments: list[list[float]] = []
    current: list[float] = []
    for row in rows:
        t = row.get("time_unix")
        if t is None:
            continue
        if row.get("event") == "start":
            if current:
                segments.append(current)
            current = [float(t)]
        else:
            current.append(float(t))
    if current:
        segments.append(current)
    return sum(max(0.0, seg[-1] - seg[0]) for seg in segments if len(seg) >= 2)


def discover_runs(run_args: list[str] | None) -> dict[str, Path]:
    if run_args:
        found = {}
        for item in run_args:
            p = Path(item)
            if not p.is_absolute():
                p = (ROOT / p) if (ROOT / p).exists() else (RUNS_DIR / p)
            if not (p / "metrics.jsonl").exists():
                raise FileNotFoundError(f"Missing metrics.jsonl in {p}")
            found[p.name] = p
        return found
    return {
        path.parent.name: path.parent
        for path in sorted(RUNS_DIR.glob("*/metrics.jsonl"))
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Run directories to compare (default: all runs/*/metrics.jsonl)",
    )
    parser.add_argument(
        "--control",
        default=None,
        help="Run name to treat as the matched ReLU^2 control for delta calculations",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for output CSV and PNG plots (default: evaluate/output)",
    )
    parser.add_argument(
        "--prefix",
        default="confronta_swiglu",
        help="Filename prefix for saved CSV and PNG outputs",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs = discover_runs(args.runs)
    if not runs:
        print(f"No runs with metrics.jsonl found in {RUNS_DIR}.", file=sys.stderr)
        return 1

    curves: dict[str, dict[int, float]] = {}
    train_series: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}

    for name, path in runs.items():
        rows = load_jsonl(path / "metrics.jsonl")
        starts = [r for r in rows if r.get("event") == "start"]
        if not starts:
            print(f"Skipping {name} ({path}): missing 'start' event")
            continue
        last_start = starts[-1]
        run_args = last_start.get("args", {})
        model_cfg = last_start.get("model_config", {})
        schedule = last_start.get("schedule", {})

        tok_per_step = schedule.get("tokens_per_step")
        if tok_per_step != TOK_PER_STEP:
            print(
                f"WARNING {name}: tokens_per_step={tok_per_step} != expected {TOK_PER_STEP}",
                file=sys.stderr,
            )

        # Keep latest validation value per step if resumed.
        val_curve = {int(r["step"]): float(r["loss"]) for r in rows if r.get("event") == "validation"}
        if not val_curve:
            print(f"Skipping {name} ({path}): no validation events yet")
            continue

        train_rows = [r for r in rows if r.get("event") == "train"]
        completed = any(r.get("event") == "complete" for r in rows)
        log_info = inspect_train_log(path)
        ffn_type = model_cfg.get("ffn_type", run_args.get("ffn_type", "relu2 (legacy)"))
        d_ff = model_cfg.get("d_ff", run_args.get("d_ff", 3072))
        local_window = model_cfg.get("local_window", run_args.get("local_window", 256))
        seed = run_args.get("seed")
        active_sec = estimate_active_seconds(rows)
        mean_tok_s = (
            sum(float(r["tokens_per_second"]) for r in train_rows if "tokens_per_second" in r) / len(train_rows)
            if train_rows else None
        )

        curves[name] = val_curve
        train_series[name] = train_rows
        summaries[name] = {
            "path": path,
            "ffn_type": ffn_type,
            "d_ff": d_ff,
            "local_window": local_window,
            "seed": seed,
            "starts": len(starts),
            "resume": last_start.get("resume"),
            "start_step": last_start.get("step"),
            "micro_batch": run_args.get("micro_batch"),
            "grad_accum": run_args.get("grad_accum"),
            "completed": completed,
            "last_val_step": max(val_curve),
            "last_val_ce": val_curve[max(val_curve)],
            "active_hours": active_sec / 3600.0,
            "mean_tok_s": mean_tok_s,
            "log_info": log_info,
        }

        print(f"\n=== {name} ({path}) ===")
        print(f"ffn_type: {ffn_type} | d_ff: {d_ff} | local_window: {local_window} | seed: {seed}")
        print(f"start events: {len(starts)} (>1 = resumed) | resume: {last_start.get('resume')} | start_step: {last_start.get('step')}")
        print(f"batch geometry: {run_args.get('micro_batch')} x {run_args.get('grad_accum')} (tokens/step={tok_per_step})")
        print(f"completed: {completed} | val steps: {min(val_curve)} .. {max(val_curve)} | final val CE: {val_curve[max(val_curve)]:.6f}")
        tok_s_str = f"{mean_tok_s:,.0f} tok/s" if mean_tok_s is not None else "n/a"
        print(f"active wall time (summed segments): {active_sec/3600.0:.2f} h | mean throughput: {tok_s_str}")
        if log_info["exists"]:
            peak_str = f"{log_info['max_peak_gib']:.2f} GiB" if log_info["max_peak_gib"] is not None else "n/a"
            params_ok = log_info["params"] == [EXPECTED_PARAMS] if log_info["params"] else None
            print(f"train.log: params={log_info['params']} (exact 146,496,016? {params_ok}) | peak VRAM={peak_str} | error lines={len(log_info['error_lines'])}")
            for err in log_info["error_lines"][:5]:
                print(f"  [!] {err}")
        else:
            print("train.log: not found")

    if not curves:
        print("No valid runs with validation curves found.", file=sys.stderr)
        return 1

    names = list(curves)
    control_name = args.control
    if control_name is not None and control_name not in curves:
        raise ValueError(f"--control {control_name!r} not found among loaded runs: {names}")
    if control_name is None:
        for n in names:
            if str(summaries[n]["ffn_type"]).startswith("relu2"):
                control_name = n
                break

    print("\n--- Validation CE Comparison (negative delta = candidate better than control) ---")
    print(f"Control reference: {control_name or '(none selected)'} | Historical 3B CE (context only): {HISTORICAL_3B_CE:.6f}")
    milestone_steps = sorted(
        s for s in set().union(*(set(c) for c in curves.values()))
        if s % 2000 == 0 or s in (MIX_START_STEP, STAGE1_STEP, TOTAL_STEP) or s == max(set().union(*(set(c) for c in curves.values())))
    )
    header = "step   | tokens(B) | " + " | ".join(f"{n:>18s}" for n in names)
    print(header)
    print("-" * len(header))
    for s in milestone_steps:
        vals = [f"{curves[n][s]:18.6f}" if s in curves[n] else f"{'—':>18s}" for n in names]
        print(f"{s:6d} | {s * TOK_PER_STEP / 1e9:9.3f} | " + " | ".join(vals))

    if control_name is not None:
        print(f"\n--- Final-Step Delta vs Control ({control_name}) ---")
        ctrl_step = summaries[control_name]["last_val_step"]
        ctrl_ce = summaries[control_name]["last_val_ce"]
        for n in names:
            if n == control_name:
                continue
            cand_step = summaries[n]["last_val_step"]
            cand_ce = summaries[n]["last_val_ce"]
            if cand_step == ctrl_step:
                delta = cand_ce - ctrl_ce
                verdict = (
                    "SUPPORTED (<= -0.01)" if delta <= -0.01
                    else "FALSIFIED (>= +0.01)" if delta >= 0.01
                    else "INCONCLUSIVE (within +-0.01)"
                )
                print(f"{n}: step={cand_step} | CE={cand_ce:.6f} | delta={delta:+.6f} nats | {verdict}")
            else:
                print(f"{n}: step={cand_step} (control at step={ctrl_step}; not equal-token yet)")

    # Write CSV
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_steps = sorted(set().union(*(set(c) for c in curves.values())))
    csv_path = args.out_dir / f"{args.prefix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "tokens"] + names)
        for s in all_steps:
            writer.writerow([s, s * TOK_PER_STEP] + [curves[n].get(s, "") for n in names])

    # Plot 1: Full validation CE curve + cooldown zoom
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), layout="constrained")
    for ax, zoom in zip(axes, (False, True)):
        for n in names:
            pts = [(s, l) for s, l in sorted(curves[n].items()) if not zoom or s >= STAGE1_STEP]
            if not pts:
                continue
            label = f"{n} ({summaries[n]['ffn_type']}, d_ff={summaries[n]['d_ff']})"
            ax.plot([s * TOK_PER_STEP / 1e9 for s, _ in pts], [l for _, l in pts],
                    marker=".", linewidth=1.2, markersize=3, label=label)
        if not zoom:
            ax.axvline(MIX_START_STEP * TOK_PER_STEP / 1e9, color="tab:orange", linestyle=":", alpha=0.75, label="Data mix (1.5B)")
        ax.axvline(STAGE1_STEP * TOK_PER_STEP / 1e9, color="gray", linestyle="--", alpha=0.75, label="Cooldown / full softmax (2.1B)")
        ax.axhline(HISTORICAL_3B_CE, color="black", linestyle="-.", alpha=0.5, label=f"Historical 3B ref ({HISTORICAL_3B_CE:.4f})")
        ax.set(
            xlabel="Predicted tokens (billions)",
            ylabel="Full-vocabulary L2 validation CE (nats)",
            title="Full 3B Validation Curve" if not zoom else "Cooldown Zoom (2.1B - 3.0B)",
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    ce_plot_path = args.out_dir / f"{args.prefix}.png"
    fig.savefig(ce_plot_path, dpi=150)
    plt.close(fig)

    # Plot 2: Throughput (tok/s) and gradient norm diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), layout="constrained")
    for n in names:
        rows = train_series[n]
        if not rows:
            continue
        toks = [r["tokens"] / 1e9 for r in rows]
        label = f"{n} ({summaries[n]['ffn_type']})"
        if any("tokens_per_second" in r for r in rows):
            axes[0].plot(toks, [r.get("tokens_per_second", float("nan")) for r in rows], linewidth=0.9, label=label)
        if any("grad_norm" in r for r in rows):
            axes[1].plot(toks, [r.get("grad_norm", float("nan")) for r in rows], linewidth=0.9, label=label)
    for ax, ylabel, title in (
        (axes[0], "Tokens / second", "Training Throughput"),
        (axes[1], "Gradient L2 norm", "Gradient Norm"),
    ):
        ax.axvline(MIX_START_STEP * TOK_PER_STEP / 1e9, color="tab:orange", linestyle=":", alpha=0.7)
        ax.axvline(STAGE1_STEP * TOK_PER_STEP / 1e9, color="gray", linestyle="--", alpha=0.7)
        ax.set(xlabel="Predicted tokens (billions)", ylabel=ylabel, title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    diag_plot_path = args.out_dir / f"{args.prefix}_diagnostics.png"
    fig.savefig(diag_plot_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved:\n  - {csv_path}\n  - {ce_plot_path}\n  - {diag_plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
