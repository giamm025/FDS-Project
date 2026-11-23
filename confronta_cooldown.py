import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {
    "controllo (lineare)": "runs/pilot_5070ti",
    "coseno": "runs/cooldown_cosine",
    "radice quadrata": "runs/cooldown_sqrt",
}
STAGE1, TOTAL, TOK_PER_STEP = 12817, 18310, 163840
EXPECTED = {"lineare": (0.75, 0.50, 0.25), "cosine": (0.854, 0.50, 0.146), "sqrt": (0.50, 0.293, 0.134)}

def load(path):
    rows = []
    for line in (Path(path) / "metrics.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows

curves = {}
for name, path in RUNS.items():
    rows = load(path)
    starts = [r for r in rows if r["event"] == "start"]
    args = starts[-1]["args"]
    # se il run è stato ripreso, uno step può comparire due volte: teniamo l'ultima
    curves[name] = {r["step"]: r["loss"] for r in rows if r["event"] == "validation"}
    print(f"\n=== {name} ({path}) ===")
    print("eventi 'start':", len(starts), "(>1 = run ripreso)")
    print("ripreso da:", starts[-1].get("resume"), "| partito dallo step:", starts[-1]["step"])
    print("decay_shape:", args.get("decay_shape", "(assente = lineare originale)"))
    print("micro-batch x accumulo:", args["micro_batch"], "x", args["grad_accum"])
    print("completato:", any(r["event"] == "complete" for r in rows))
    print("prima/ultima validazione allo step:", min(curves[name]), "/", max(curves[name]))
    train = [r for r in rows if r["event"] == "train" and r["step"] >= STAGE1]
    if train:
        peak = args["lr"]
        out = []
        for f in (0.25, 0.5, 0.75):
            target = STAGE1 + f * (TOTAL - STAGE1)
            r = min(train, key=lambda x: abs(x["step"] - target))
            out.append(round(r["lr"] / peak, 3))
        print("LR/picco a 25%, 50%, 75% del cooldown:", out)
print("\nAttesi: lineare 0.75/0.5/0.25 | coseno 0.854/0.5/0.146 | sqrt 0.5/0.293/0.134")

# Tabella di confronto (differenza negativa = candidato migliore)
names = list(RUNS)
ctrl = curves[names[0]]
steps = sorted(s for s in ctrl if s >= STAGE1 and (s % 1000 == 0 or s == TOTAL))
print("\nstep   | " + " | ".join(names) + " | Δ coseno | Δ sqrt")
for s in steps:
    vals = [curves[n].get(s) for n in names]
    if None in vals:
        continue
    print(f"{s:6d} | " + " | ".join(f"{v:.4f}" for v in vals) +
          f" | {vals[1]-vals[0]:+.4f} | {vals[2]-vals[0]:+.4f}")

# CSV completo + grafico
all_steps = sorted(set().union(*[set(c) for c in curves.values()]))
with open("runs/confronto_cooldown.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "tokens"] + names)
    for s in all_steps:
        w.writerow([s, s * TOK_PER_STEP] + [curves[n].get(s, "") for n in names])

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
for ax, zoom in zip(axes, (False, True)):
    for n in names:
        pts = [(s, l) for s, l in sorted(curves[n].items()) if not zoom or s >= STAGE1]
        ax.plot([s * TOK_PER_STEP / 1e9 for s, _ in pts], [l for _, l in pts], marker=".", linewidth=1, label=n)
    ax.axvline(STAGE1 * TOK_PER_STEP / 1e9, color="gray", linestyle="--", alpha=.6)
    ax.set(xlabel="Token (miliardi)", ylabel="CE di validazione (nats)",
           title="Curva completa" if not zoom else "Zoom sul cooldown")
    ax.grid(alpha=.25)
    ax.legend()
fig.savefig("runs/confronto_cooldown.png", dpi=150)
print("\nSalvati runs/confronto_cooldown.csv e runs/confronto_cooldown.png")