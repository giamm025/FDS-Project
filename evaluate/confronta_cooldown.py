import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
RUNS = {path.parent.name: path.parent for path in sorted(RUNS_DIR.glob("*/metrics.jsonl"))}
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
    if not starts:
        print(f"Salto {path}: manca l'evento start")
        continue
    args = starts[-1]["args"]
    # se il run è stato ripreso, uno step può comparire due volte: teniamo l'ultima
    curves[name] = {r["step"]: r["loss"] for r in rows if r["event"] == "validation"}
    if not curves[name]:
        print(f"Salto {path}: nessuna validazione")
        del curves[name]
        continue
    if starts[-1]["schedule"]["tokens_per_step"] != TOK_PER_STEP:
        raise ValueError(f"{path}: tokens per step incompatibili con il confronto")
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
names = list(curves)
if not names:
    raise SystemExit(f"Nessuna curva di validazione trovata in {RUNS_DIR}")
steps = sorted(s for s in set().union(*(set(c) for c in curves.values()))
               if s >= STAGE1 and (s % 1000 == 0 or s == TOTAL))
print("\nstep   | " + " | ".join(names))
for s in steps:
    vals = [f"{curves[n][s]:.4f}" if s in curves[n] else "—" for n in names]
    print(f"{s:6d} | " + " | ".join(vals))

# CSV completo + grafico
all_steps = sorted(set().union(*[set(c) for c in curves.values()]))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
with (OUTPUT_DIR / "confronto_cooldown.csv").open("w", newline="") as f:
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
fig.savefig(OUTPUT_DIR / "confronto_cooldown.png", dpi=150)
print(f"\nSalvati {OUTPUT_DIR / 'confronto_cooldown.csv'} e {OUTPUT_DIR / 'confronto_cooldown.png'}")
