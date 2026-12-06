# Manual TODO & Provenance Report — `Daniele-Zu` (`zu-dani2004`)

Audited on **2026-12-06** across the local workspace (`runs/`, `data/`, `evaluate/output/`) and Modal account `zu-dani2004` (`miniple-storage` via WSL `/home/zudan/.venvs/fds-modal/bin/modal`).

---

## 1. Inventory of runs found locally vs. on your Modal account

### A. Found locally in `runs/` (before Modal pull)
| Artifact / Run | Local storage state | Key verified facts | Still missing for this run |
|---|---|---|---|
| `pilot_5070ti` | Extracted dir + `pilot_5070ti.zip` | Seed `1337`, `18,310` steps (`2,999,910,400` tokens), `11.03939` h, `4.48 GiB`, `76,532.79` tok/s, `fp=4fe74466...`, `final_l3_mix.pt` SHA256 `ae168018...`, `stage1_end.pt` SHA256 `5961ca46cd02d737828325726d71c95c80438cb75211e3f06c140b9b063511a0`, frozen CE `3.008884519338608`, 4-task benchmarks complete. | No `env.txt` (GPU UUID/driver/PyTorch/CUDA missing), no outer CLI string, no `metadata.json` file SHA256 for local `4fe74466...` corpus, no peak reserved VRAM. |
| `cooldown_cosine` | Extracted dir + `cooldown_cosine.7z` | Seed `1337`, `12,817 → 18,310` (`899,973,120` new + `2,099,937,280` inherited), `3.33377` h, `4.47 GiB`, `76,562.81` tok/s, `fp=4fe74466...`, SHA256 `0ce99a24...`, frozen CE `3.013065218925476`, 4-task benchmarks complete. | `runs/cooldown_roots/stage1_end.pt` SHA256 & root lineage, `env.txt`, outer CLI string, peak reserved VRAM. |
| `cooldown_sqrt` | Extracted dir + `cooldown_sqrt.7z` | 2 starts (`start[0]` failed before any logged update; `start[1]` completed `12,817 → 18,310`), `≥ 3.40790` h, `4.46 GiB`, `77,003.78` tok/s, `fp=4fe74466...`, SHA256 `3b28169e...`, frozen CE `3.0076755806803703`, 4-task benchmarks complete. | First-launch exit reason & wall duration, `runs/cooldown_roots/stage1_end.pt` SHA256 & root lineage, `env.txt`, outer CLI string, peak reserved VRAM. |
| `track_a_swiglu_d2048` | Extracted dir + `track_a_swiglu_d2048.7z` | `env.txt` confirms `NVIDIA L4`, `torch 2.8.0+cu128`, `cuda 12.8`, `flash_attn 2.8.3.post1`. Seed `1337`, `18,310` steps (`2,999,910,400` tokens), `21.66157` h, `19.26 GiB`, `35,605.66` tok/s, `fp=2d5d8beb...`, SHA256 `a3ec2ac8...`, frozen CE `3.0135404616594315`, 4-task benchmarks complete. | GPU UUID, outer Modal CLI string / commit diff, Modal billed USD, peak reserved VRAM, `.bin` shard SHA256s. *(Data `metadata.json` SHA256 `72b2c7cd...` now recovered from Modal!)* |
| `track_a_control` | Archive only (`runs/track_a_control.7z`, 5.12 GB) | Contains `final_l3_mix.pt`, `metrics.jsonl`, `train.log`, etc. (`8a079d4` audit: `11.80186` h, `4.49 GiB`, `67,441.70` tok/s, SHA256 `0794d5fc...`, frozen CE `3.0099547803401947`). | **No `env.txt` inside `.7z`** (GPU model/UUID missing), outer CLI string, `metadata.json` file SHA256 for `4fe74466...`, peak reserved VRAM. |
| `track_a_full_softmax` | Archive only (`runs/track_a_full_softmax.7z`, 5.12 GB) | Contains `final_l3_mix.pt`, `metrics.jsonl`, `train.log`, etc. (`8a079d4` audit: `13.17781` h, `4.47 GiB`, `67,474.79` tok/s, SHA256 `0ee36389...`, frozen CE `3.0122066661715508`). | **No `env.txt` inside `.7z`** (GPU model/UUID missing), outer CLI string, `metadata.json` file SHA256 for `4fe74466...`, peak reserved VRAM, tiny fused-Liger gradient check. |
| Supporting local files | `confronto_cooldown.{csv,png}`, `gpu_bench_cost_summary.json` | Cooldown validation curve CSV/PNG and 5-GPU cost projection table present locally. | — |

### B. Found on your Modal account (`zu-dani2004` / `miniple-storage`) and recovered
Lightweight logs (`env.txt`, `metrics.jsonl`, `train.log`) and data manifests (`metadata.json`, `prepare.log`) were pulled into local gitignored `runs/` and `data/`:

| Modal artifact / Run | Recovered facts | Updated in | Still missing / on Modal |
|---|---|---|---|
| `runs/pilot_swiglu` | `NVIDIA L4` (`torch 2.8.0+cu128`, `cuda 12.8`, `flash_attn 2.8.3.post1`), seed `1337`, `step=0→200` (`32,768,000` tokens), `0` resumes, `fp=ab06ee45...`, `0.44089` trainer GPU-h (`1587.216` s), peak `19.26 GiB`, `41,337.01` S1 / `37,158.30` S2 tok/s, max `grad_norm=0.7805` (0 clips > 1.0), trainer frozen CE `5.715727001428604`, `final_l3_mix.pt` SHA256 `940faf962434185cb4edef5c018c7db2a51d83d53cfa4946a3b9f5cc0e871a57`. | `PROPOSAL_SWIGLU.md`, `PROPOSAL.md`, `TODO_REPORT.md` | Standalone `evaluate_loss.py` JSON not run (unneeded for falsified 200-step pilot), GPU UUID. |
| `runs/gpu_bench_l4` | `NVIDIA L4`, seed `1337`, `200` steps (`32.8M`), `0` resumes, `0.41959` trainer GPU-h (`1510.539` s), `19.25 GiB`, `37,922.13` final tok/s, trainer CE `5.653126388788223`. | `PROPOSAL.md`, `TODO_REPORT.md` | `.pt` SHA256s, GPU UUIDs, actual Modal billed USD (vs `est_cost_usd`). |
| `runs/gpu_bench_a10` | `NVIDIA A10`, seed `1337`, `200` steps (`32.8M`), `0` resumes, `0.28339` trainer GPU-h (`1020.188` s), `19.25 GiB`, `58,839.97` final tok/s, trainer CE `5.65328922867775`. | `PROPOSAL.md`, `TODO_REPORT.md` | Same as above. |
| `runs/gpu_bench_l40s` | `NVIDIA L40S`, seed `1337`, `200` steps (`32.8M`), `0` resumes, `0.27114` trainer GPU-h (`976.103` s), `19.25 GiB`, `151,331.15` final tok/s, trainer CE `5.652790457010269`. | `PROPOSAL.md`, `TODO_REPORT.md` | Same as above. |
| `runs/gpu_bench_a100_40gb` | `NVIDIA A100-SXM4-40GB`, seed `1337`, `200` steps (`32.8M`), `0` resumes, `0.26672` trainer GPU-h (`960.207` s), `19.25 GiB`, `188,144.55` final tok/s, trainer CE `5.652316227555275`. | `PROPOSAL.md`, `TODO_REPORT.md` | Same as above. |
| `runs/gpu_bench_h100` | `NVIDIA H100 80GB HBM3`, seed `1337`, `200` steps (`32.8M`), `0` resumes, `0.16336` trainer GPU-h (`588.102` s), `19.30 GiB`, `419,974.01` final tok/s, trainer CE `5.652482241392136`. | `PROPOSAL.md`, `TODO_REPORT.md` | Same as above. |
| `data/ultrafineweb_3b/metadata.json` | File SHA256 **`72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`**, `data_fingerprint` **`2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`**, verified `val_l2.bin` SHA256 `cd9b0e5c...`, `seed=1337`, package versions recorded. | `PROPOSAL.md`, `TODO_REPORT.md` | Packed `.bin` shard SHA256s (`stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, `decay_l3_style.bin`) & CPU prep billing cost. |
| `data/pilot_32m/metadata.json` | File SHA256 **`c8f581d997e837f51cfe88c8f1efb79cdd8c0e630d7614b68669652b1f9cd197`**, `data_fingerprint` **`ab06ee4589f5f8bd151f5ecf83150a901eb2e764cce49d22c48c90927321ff8a`**, verified `val_l2.bin` SHA256 `cd9b0e5c...`. | `PROPOSAL.md`, `TODO_REPORT.md` | Packed `.bin` shard SHA256s for `pilot_32m`. |

### C. Runs NOT on `zu-dani2004`'s Modal account (owned by teammates)
None of the following exist in local `runs/` or on `zu-dani2004`'s `miniple-storage` volume — teammates must pull them from their own Modal accounts / local machines:
- `ablation_a1_muon_2x`, `ablation_a2_ple_scale_ple_dim`, `pilot_200_a3_mha_kv8`, `ablation_a3_mha_kv8`, `pilot_200_a4_ple_pre_norm`, `ablation_a4_ple_pre_norm`
- `horizon_lr_control`, `horizon_lr_x4`, `horizon_lr_muon_x4`, `horizon_lr_adamw_x4`
- `pilot_ple_scale_none`, `pilot_ple_scale_d_model`, `track_a_ple_scale_none`, `track_a_ple_scale_d_model`
- `pilot_partial_rope50`, `track_a_partial_rope50`
- `runs/cooldown_roots/stage1_end.pt`

---

## 2. Fields still missing that require manual recovery / checks (for your runs)

1. **Modal billing verified (`zu-dani2004`, Nov 1–30, 2026):** Total usage **`$28.00142`** (`$24.67` deployed + `$3.33` ephemeral; `$0.00` out-of-pocket after `$28.00` Starter credits; `$0.00 / $42.50` used in Dec 2026). Exact daily CSV via `modal billing report --start 2026-11-01 --end 2026-12-01 --csv`:
   - `2026-11-25`: `$4.79601` (`miniple-experiments`: `$0.53388` + `$0.02292` + `$0.00175` + `$4.22860`; `miniple-exp1-swiglu`: `$0.00887`) — data prep, `pilot_swiglu`, and start of `track_a_swiglu_d2048`.
   - `2026-11-26`: `$20.44407` (`miniple-experiments`) — remainder of `track_a_swiglu_d2048` on L4.
   - `2026-11-28`: `$2.76133` (`miniple-experiments`) — the 5 `gpu_bench_*` pilots.
   - Resource breakdown from dashboard: L4 `$18.10`, CPU `$4.58`, Memory `$3.08`, H100 `$0.87`, A100 40GB `$0.52`, L40S `$0.51`, A10G `$0.34`.
   *(Note: Modal per-app billing aggregates daily totals; per-run exact container wall-clock seconds outside trainer `start`–`complete` timestamps are unavailable for deleted ephemeral/deployed apps.)*
2. **Local machine hardware & `metadata.json` for `4fe74466...`:** If `pilot_5070ti`, `cooldown_cosine`, `cooldown_sqrt`, `track_a_control`, or `track_a_full_softmax` were run on your own (or a teammate's) WSL/Linux machine, record the GPU model, `nvidia-smi --query-gpu=name,uuid,driver_version --format=csv`, PyTorch/CUDA/FlashAttention versions, and `sha256sum data/ultrafineweb_3b/metadata.json` from that machine. Also check if `runs/cooldown_roots/stage1_end.pt` still exists on that machine and whether it matches `runs/pilot_5070ti/stage1_end.pt` (`5961ca46cd02d737828325726d71c95c80438cb75211e3f06c140b9b063511a0`).
3. **Packed `.bin` shard SHA256s on Modal `/vol/data/`:** `metadata.json` records token counts (`files` dict) but not `.bin` SHA256s. Run a quick Modal/CPU hash command if required for full data-provenance submission.
4. **Optional `pilot_swiglu` standalone `evaluate_loss.py`:** `pilot_swiglu/final_l3_mix.pt` is now downloaded and hashed (`940faf962434185cb4edef5c018c7db2a51d83d53cfa4946a3b9f5cc0e871a57`); standalone `evaluate_loss.py` is optional since `track_a_swiglu_d2048` already completed the full 3B SwiGLU evaluation.
5. **Git merge with `origin/main` (`420c734`) — RESOLVED:** Cleanly merged `origin/main` with `af26f11` + local recoveries, restoring `d5d5b0d`'s clean 16-run `evaluate/output/comparison.csv` & `comparison.png` (removing `420c734`'s accidental conflict markers) and combining teammates' H100 `ablation_a1..a4` / `horizon_lr_adamw_x4` logs with your Modal recoveries.

---

## 3. Exact commands you can run manually

1. **Hash Modal `.bin` shards (and optionally `pilot_swiglu/final_l3_mix.pt`) using a tiny CPU Modal shell or local extraction:**
   ```bash
   # In WSL, if you want to pull and hash pilot_swiglu/final_l3_mix.pt:
   /home/zudan/.venvs/fds-modal/bin/modal volume get miniple-storage runs/pilot_swiglu/final_l3_mix.pt runs/pilot_swiglu/
   sha256sum runs/pilot_swiglu/final_l3_mix.pt
   ```

2. **Recover `comparison.csv` cleanly when merging `origin/main` (`e3c7bbf`) with your local `main`:**
   ```bash
   # After fetching/merging, restore af26f11's 12-column CSV and merge e3c7bbf's 4 ablation columns:
   python -c '
   import csv
   def read_map(src):
       rows = list(csv.DictReader(src.splitlines()))
       return {int(r["step"]): r for r in rows}, list(rows[0].keys())
   import subprocess
   base_txt = subprocess.check_output(["git", "show", "af26f11:evaluate/output/comparison.csv"], text=True)
   new_txt = subprocess.check_output(["git", "show", "e3c7bbf:evaluate/output/comparison.csv"], text=True)
   b_map, b_cols = read_map(base_txt)
   n_map, n_cols = read_map(new_txt)
   extra = [c for c in n_cols if c not in b_cols]
   cols = b_cols + extra
   with open("evaluate/output/comparison.csv", "w", newline="", encoding="utf-8") as f:
       w = csv.DictWriter(f, fieldnames=cols)
       w.writeheader()
       for step in sorted(set(b_map) | set(n_map)):
           row = {"step": step, "tokens": (b_map.get(step) or n_map[step])["tokens"]}
           for c in b_cols[2:]: row[c] = b_map.get(step, {}).get(c, "")
           for c in extra: row[c] = n_map.get(step, {}).get(c, "")
           w.writerow(row)
   print("Merged columns:", cols)
   '
   ```

3. **Coordinate with teammates (share the agent prompt from the previous turn)** so they pull `metrics.jsonl`, `train.log`, `env.txt`, and final `.pt` checkpoints for `ablation_a1..a4` and `horizon_lr_*` from their Modal accounts, re-score `horizon_lr_control` at `--batch-size 20`, run Linux/CUDA `check_starter.py` + `unittest` at HEAD, and finalize `templates/REPORT.md` + `templates/result.json`.
