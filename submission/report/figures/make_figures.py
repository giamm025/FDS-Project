"""Generate publication-grade vector figures for the CVPR-style report."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "figures" / "validation_ce.csv"
OUT_DIR = Path(__file__).resolve().parent

TARGET_CE = 3.0081611946225166
COOLDOWN_B = 2.099937280  # update 12,817 * 163,840 tokens

# Colorblind-safe Okabe-Ito-inspired palette + distinct linestyles for grayscale print
ARMS = [
    (
        "horizon_lr_adamw_x4",
        "AdamW 4x / Muon 1x (sel., 2.989)",
        "#0072B2",
        "-",
        1.45,
        5,
    ),
    (
        "horizon_lr_x4",
        "AdamW 4x / Muon 4x (2.995)",
        "#D55E00",
        "-.",
        1.15,
        4,
    ),
    (
        "ablation_a1_muon_2x",
        "AdamW 1x / Muon 2x (3.003)",
        "#CC79A7",
        (0, (4, 1.2, 1, 1.2, 1, 1.2)),
        1.10,
        3,
    ),
    (
        "horizon_lr_control",
        "AdamW 1x / Muon 1x (ctrl., 3.008)",
        "#222222",
        "--",
        1.15,
        3,
    ),
    (
        "horizon_lr_muon_x4",
        "AdamW 1x / Muon 4x (repl., 3.019)",
        "#009E73",
        ":",
        1.25,
        2,
    ),
]


def load_validation_data():
    series = {}
    with DATA_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            run = row["run"]
            tokens_b = int(row["checkpoint_targets"]) / 1e9
            ce = float(row["full_vocabulary_ce"])
            series.setdefault(run, []).append((tokens_b, ce))
    return series


def build_validation_ce():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    series = load_validation_data()

    fig, ax = plt.subplots(figsize=(3.25, 2.28), dpi=300)

    for run_id, label, color, ls, lw, zorder in ARMS:
        pts = series[run_id]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(
            xs,
            ys,
            label=label,
            color=color,
            linestyle=ls,
            linewidth=lw,
            zorder=zorder,
        )

    # Historical 3B target CE
    ax.axhline(
        TARGET_CE,
        color="#555555",
        linestyle=(0, (3, 2)),
        linewidth=0.75,
        zorder=1,
        label="Target CE (3.008)",
    )

    # Cooldown onset (~2.10B tokens, update 12,817)
    ax.axvline(
        COOLDOWN_B,
        color="#777777",
        linestyle="--",
        linewidth=0.7,
        zorder=1,
    )
    ax.text(
        COOLDOWN_B + 0.04,
        3.31,
        "Cooldown\n(2.10B)",
        fontsize=6.2,
        color="#444444",
        ha="left",
        va="bottom",
    )

    ax.set_xlim(0.0, 3.05)
    ax.set_ylim(2.94, 5.55)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_yticks([3.0, 3.5, 4.0, 4.5, 5.0, 5.5])
    ax.set_xlabel("Consumed training tokens (billions)", labelpad=2.5)
    ax.set_ylabel("Validation CE (nats)", labelpad=2.5)
    ax.grid(True, linestyle="-", linewidth=0.35, alpha=0.28)
    ax.set_axisbelow(True)

    # Cooldown zoom inset in empty upper-right region
    axins = inset_axes(
        ax,
        width="54%",
        height="48%",
        loc="upper right",
        bbox_to_anchor=(0.0, 0.06, 0.985, 0.92),
        bbox_transform=ax.transAxes,
        borderpad=0.25,
    )
    axins.set_facecolor("white")
    for run_id, _label, color, ls, lw, zorder in ARMS:
        pts = series[run_id]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        axins.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            linewidth=lw * 0.95,
            zorder=zorder,
        )
        # Endpoint marker
        axins.scatter(
            [xs[-1]],
            [ys[-1]],
            color=color,
            s=7 if run_id == "horizon_lr_adamw_x4" else 4,
            zorder=zorder + 1,
        )

    axins.axhline(
        TARGET_CE,
        color="#555555",
        linestyle=(0, (3, 2)),
        linewidth=0.65,
        zorder=1,
    )
    axins.axvline(
        COOLDOWN_B,
        color="#777777",
        linestyle="--",
        linewidth=0.6,
        zorder=1,
    )
    axins.set_xlim(2.08, 3.03)
    axins.set_ylim(2.980, 3.255)
    axins.set_xticks([2.2, 2.6, 3.0])
    axins.set_yticks([3.00, 3.08, 3.16, 3.24])
    axins.tick_params(labelsize=6.0, length=2.0, pad=1.5)
    axins.grid(True, linestyle="-", linewidth=0.3, alpha=0.25)
    axins.set_axisbelow(True)
    for spine in axins.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.55)
        spine.set_color("#555555")
    axins.set_title("Cooldown (2.10B–3.00B)", fontsize=6.5, pad=2.0, color="#222222")

    mark_inset(ax, axins, loc1=3, loc2=4, fc="none", ec="#888888", lw=0.5, ls=":")

    # Legend above the plot
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=2,
        frameon=False,
        columnspacing=0.65,
        handlelength=1.4,
        handletextpad=0.35,
        labelspacing=0.22,
    )

    fig.subplots_adjust(left=0.145, right=0.982, bottom=0.175, top=0.755)

    out_pdf = OUT_DIR / "validation_ce.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    build_validation_ce()
