"""Verify and compare Track A Experiment 2 runs (Global NoPE control vs Global Partial/Full RoPE).

Adapted from evaluate/confronta_swiglu.py to follow docs/PROTOCOL.md, NEW_EXPERIMENTS.md, and TODO.md:
- Validates metrics.jsonl metadata (global_rope_fraction, global_nope, local_window, ffn_type,
  d_ff, seed, tokens/step, micro-batch x grad-accum, resume count, completion).
- Scans train.log for numerical/fatal errors, exact parameter count (146,496,016), and peak VRAM.
- Compares full-vocabulary validation CE curves and final-step delta = CE(candidate) - CE(control).
- If `position_bucket_ce.json` exists in run folders, prints a per-position bucket delta table
  (0-255, 256-511, 512-1023, 1024-2047, 256-2047_agg).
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
    parser.add_argument("--runs", nargs="+", default=None, help="Run directories to compare")
    parser.add_argument("--control", default=None, help="Run name of the matched NoPE (0.0) control")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--prefix", default="confronta_partial_rope")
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
    buckets_by_run: dict[str, dict] = {}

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
            print(f"WARNING {name}: tokens_per_step={tok_per_step} != expected {TOK_PER_STEP}", file=sys.stderr)

        val_curve = {int(r["step"]): float(r["loss"]) for r in rows if r.get("event") == "validation"}
        if not val_curve:
            print(f"Skipping {name} ({path}): no validation events yet")
            continue

        train_rows = [r for r in rows if r.get("event") == "train"]
        completed = any(r.get("event") == "complete" for r in rows)
        log_info = inspect_train_log(path)
        global_rope_frac = float(model_cfg.get(
            "global_rope_fraction",
            run_args.get("global_rope_fraction", 0.0 if model_cfg.get("global_nope", True) else 1.0),
        ))
        head_dim = int(model_cfg.get("head_dim", 64))
        rotary_dim = int(round(head_dim * global_rope_frac))
        local_window = model_cfg.get("local_window", run_args.get("local_window", 256))
        ffn_type = model_cfg.get("ffn_type", run_args.get("ffn_type", "relu2"))
        seed = run_args.get("seed")
        active_sec = estimate_active_seconds(rows)
        mean_tok_s = (
            sum(float(r["tokens_per_second"]) for r in train_rows if "tokens_per_second" in r) / len(train_rows)
            if train_rows else None
        )

        bucket_file = path / "position_bucket_ce.json"
        if bucket_file.exists():
            buckets_by_run[name] = json.loads(bucket_file.read_text(encoding="utf-8"))

        curves[name] = val_curve
        train_series[name] = train_rows
        summaries[name] = {
            "path": path,
            "global_rope_fraction": global_rope_frac,
            "rotary_dim": rotary_dim,
            "head_dim": head_dim,
            "local_window": local_window,
            "ffn_type": ffn_type,
            "seed": seed,
            "starts": len(starts),
            "completed": completed,
            "last_val_step": max(val_curve),
            "last_val_ce": val_curve[max(val_curve)],
            "active_hours": active_sec / 3600.0,
            "mean_tok_s": mean_tok_s,
            "log_info": log_info,
        }

        print(f"\n=== {name} ({path}) ===")
        print(
            f"global_rope_fraction: {global_rope_frac:.2f} ({rotary_dim}/{head_dim} rotated) "
            f"| local_window: {local_window} | ffn_type: {ffn_type} | seed: {seed}"
        )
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

    if not curves:
        print("No valid runs with validation curves found.", file=sys.stderr)
        return 1

    names = list(curves)
    control_name = args.control
    if control_name is not None and control_name not in curves:
        raise ValueError(f"--control {control_name!r} not found among loaded runs: {names}")
    if control_name is None:
        for n in names:
            if summaries[n]["global_rope_fraction"] == 0.0:
                control_name = n
                break

    print("\n--- Validation CE Comparison (negative delta = candidate better than control) ---")
    print(f"Control reference: {control_name or '(none selected)'} | Historical 3B CE (context only): {HISTORICAL_3B_CE:.6f}")
    milestone_steps = sorted(
        s for s in set().union(*(set(c) for c in curves.values()))
        if s % 2000 == 0 or s in (MIX_START_STEP, STAGE1_STEP, TOTAL_STEP) or s == max(set().union(*(set(c) for c in curves.values())))
    )
    header = "step   | tokens(B) | " + " | ".join(f"{n:>20s}" for n in names)
    print(header)
    print("-" * len(header))
    for s in milestone_steps:
        vals = [f"{curves[n][s]:20.6f}" if s in curves[n] else f"{'—':>20s}" for n in names]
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

    if buckets_by_run:
        print("\n--- Per-Position Validation CE Buckets (from position_bucket_ce.json) ---")
        bucket_keys = ["0-255", "256-511", "512-1023", "1024-2047", "256-2047_agg"]
        b_names = [n for n in names if n in buckets_by_run]
        print("bucket       | " + " | ".join(f"{n:>20s}" for n in b_names))
        for bk in bucket_keys:
            row_vals = []
            ctrl_val = (
                buckets_by_run[control_name]["buckets"][bk]["loss"]
                if control_name in buckets_by_run and bk in buckets_by_run[control_name]["buckets"]
                else None
            )
            for n in b_names:
                bdict = buckets_by_run[n]["buckets"]
                if bk not in bdict:
                    row_vals.append(f"{'—':>20s}")
                else:
                    val = bdict[bk]["loss"]
                    if ctrl_val is not None and n != control_name:
                        row_vals.append(f"{val:.4f} ({val - ctrl_val:+.4f})")
                    else:
                        row_vals.append(f"{val:20.6f}")
            print(f"{bk:12s} | " + " | ".join(f"{v:>20s}" for v in row_vals))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_steps = sorted(set().union(*(set(c) for c in curves.values())))
    csv_path = args.out_dir / f"{args.prefix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "tokens"] + names)
        for s in all_steps:
            writer.writerow([s, s * TOK_PER_STEP] + [curves[n].get(s, "") for n in names])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), layout="constrained")
    for ax, zoom in zip(axes, (False, True)):
        for n in names:
            pts = [(s, l) for s, l in sorted(curves[n].items()) if not zoom or s >= STAGE1_STEP]
            if not pts:
                continue
            s_info = summaries[n]
            label = f"{n} (global_rope={s_info['global_rope_fraction']:.0%}, {s_info['rotary_dim']}/{s_info['head_dim']})"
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

    print(f"\nSaved:\n  - {csv_path}\n  - {ce_plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
