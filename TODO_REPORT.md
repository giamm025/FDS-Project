# Track A TODO report

Audited post-merge (`local 9cbab95` + `origin/main 420c734`, with clean 16-run `comparison.csv`/`comparison.png` from `d5d5b0d`, 2026-12-06). The [master proposal](proposals/PROPOSAL.md) and the nine family proposals under `proposals/` contain all recoverable evidence across **22 measured runs** (17 full 3B runs + 5 bounded pilots) and 5 GPU cost-benchmark runs.

**Provisional leading candidates for `modifica principale`** (exploratory single-seed H100 screening on the public `128 × 2,048` frozen validation split):
1. **`ablation_a3_mha_kv8`** (**#1 overall CE**, Full MHA `--n-kv-heads 8`, `155,343,376` params = `+6.04%` inside ±10% band): frozen CE **2.9841707572340965** (PPL `19.770101223678694`), **−0.023968** nats vs `horizon_lr_control` (`3.0081390477716923`), `Avg4 = 44.687%`, H100 `2.07546` GPU-h, `21.00 GiB`, `0` replays, `seed=1337`. [MHA proposal](proposals/PROPOSAL_MHA_KV8.md)
2. **`horizon_lr_adamw_x4`** (**#1 exact iso-parameter CE**, 4× AdamW `2.4e-3` / 1× Muon `8e-4`, `146,496,016` params): frozen CE **2.9891551434993744** (PPL `19.868889038470265`), **−0.018984** nats vs `horizon_lr_control`, `Avg4 = 44.043%`, H100 `2.08744` GPU-h, `19.29 GiB`, `0` replays, `seed=1337`, backed by the full 2×2+A1 LR factorial. [AdamW proposal](proposals/PROPOSAL_ADAM.md)

The team must formally lock in **one** `modifica principale`, retrieve the 2 missing 200-step pilot raw logs (`pilot_200_a3_mha_kv8`, `pilot_200_a4_ple_pre_norm`), reconcile `--batch-size 20` evaluation parity on `horizon_lr_control`, decide whether any non-H100 runs (Modal L4 / local 5070 Ti) must be re-run on H100 for hardware homogeneity, and confirm instructor RTX 3090 disposition.

---

## 1. Missing or incomplete `PROPOSAL*.md` fields (per file and per run)

Across **all recorded runs**, the following cross-cutting provenance fields remain missing locally: literal outer shell/Modal invocation string, exact deployed Git commit + dirty patch / Modal image ID, packed shard `.bin` SHA256s (while Modal `data/ultrafineweb_3b/metadata.json` SHA256 `72b2c7cd...` and `data/pilot_32m/metadata.json` SHA256 `c8f581d9...` are now verified), document/near-duplicate leakage check between train/val/benchmarks, GPU UUID and course allocation approval, peak **reserved** VRAM, teammates' Modal billing CSVs (`Daniele-Zu` Nov 2026 billing of `$28.00142` is recovered), and CPU/RAM/storage/compiler-cache policy.

| Proposal | Runs covered | Missing fields and open evidence |
|---|---|---|
| [Master](proposals/PROPOSAL.md) | All 10 families, 22 runs + 5 `gpu_bench_*` | Final team lock-in of one `modifica principale`; RTX 3090 course approval or confirmation; local `data/ultrafineweb_3b/metadata.json` & packed `.bin` shard SHA256s; leakage check; teammates' Modal billing; instructor held-out split; decision on re-running non-H100 (Modal L4 / 5070 Ti) experiments on H100. Local window 512 (`29504a1`) has config/tests only and no run evidence. |
| [Full MHA (`n_kv_heads=8`)](proposals/PROPOSAL_MHA_KV8.md) | `pilot_200_a3_mha_kv8`, `ablation_a3_mha_kv8` | `ablation_a3_mha_kv8` H100 logs/0-replay/GPU-h (`2.07546` h, `21.00 GiB`, `389,704.99` final tok/s, `seed=1337`) & checkpoint SHA256 verified by teammate, while raw `runs/ablation_a3_mha_kv8/` is not in this machine's local `runs/` (raw files live on teammate Modal/machine). **`pilot_200_a3_mha_kv8` raw `metrics.jsonl`/`train.log`/`env.txt` are still Missing**. Optional iso-parameter `d_ff=3456` / `n_kv_heads=4` ablations remain unrun. |
| [AdamW 4× peak](proposals/PROPOSAL_ADAM.md) | `horizon_lr_adamw_x4` (+ `horizon_lr_*` comparators) | Full `evaluate/output/` JSONs, all 74 points in `comparison.csv`, and H100 logs/0-replay/GPU-h (`2.08744` h, `19.29 GiB`, `430,376.85` final tok/s, `seed=1337`, SHA256 `c223849c...`) verified by teammate; raw `runs/horizon_lr_adamw_x4/` is not on this machine. `horizon_lr_control` validation used `bs=1` vs `bs=20` here. |
| [Horizon LR & Muon](proposals/PROPOSAL_HORIZON_LR.md) | `horizon_lr_{control,x4,muon_x4,adamw_x4}`, `ablation_a1_muon_2x` | `ablation_a1_muon_2x` H100 logs (`1.97818` h, `19.29 GiB`, `434,767.50` final / `486,224.26` S1 tok/s, `seed=1337`, `0` replays, `s12750=3.213817`) verified by teammate; raw `runs/` dirs for all 5 runs remain on teammates' Modal/machines (not on this machine). `horizon_lr_muon_x4` lacks old resume `latest.pt` SHA256, interruption cause, and exact unlogged tail (`≥ 119,603,200` replayed). |
| [PLE Pre-Norm](proposals/PROPOSAL_PLE_PRE_NORM.md) | `pilot_200_a4_ple_pre_norm`, `ablation_a4_ple_pre_norm` | `ablation_a4_ple_pre_norm` H100 logs (`2.01614` h, `19.30 GiB`, `418,375.08` final / `470,090.98` S1 tok/s, `seed=1337`, `0` replays, `s12750=3.176318`) verified by teammate; **`pilot_200_a4_ple_pre_norm` raw logs (incl. step-0 CE) and the exact per-layer `ple_gate_rms_by_layer` / `ple_out_proj_rms_by_layer` numerical tables from A4 remain Missing**. |
| [PLE static scale](proposals/PROPOSAL_PLE_STATIC_SCALE.md) | `pilot_ple_scale_{none,d_model}`, `track_a_ple_scale_{none,d_model}`, `ablation_a2_ple_scale_ple_dim` | `ablation_a2_ple_scale_ple_dim` H100 logs (`2.18410` h, `19.29 GiB`, `425,758.73` final / `474,288.56` S1 tok/s, `seed=1337`, `0` replays, `s12750=3.180801`) verified by teammate; raw `runs/` dirs are not on this machine. Pilots lack standalone CE JSONs; `track_a_ple_scale_d_model` lacks old resume `latest.pt` SHAs and exact replay tails (`≥ 268,697,600` replayed); trained static/context RMS on `.pt` weights unmeasured. |
| [Partial RoPE](proposals/PROPOSAL_PARTIAL_ROPE.md) | `pilot_partial_rope50`, `track_a_partial_rope50` | Both ran on **Modal `NVIDIA L4`** (`track_a_partial_rope50` `env.txt` verified via `d5d5b0d`), **not H100**. Raw `runs/` dirs are not on this machine (8a079d4 + `d5d5b0d` stats retained). Pilot lacks standalone CE JSON; matched L4 NoPE control (`pilot_rope_nope_l4`, `track_a_control_l4`) or H100 repeat (`track_a_rope50_h100`) and `track_a_rope100` remain unrun. |
| [Full softmax](proposals/PROPOSAL_FULL_SOFTMAX.md) | `track_a_control`, `track_a_full_softmax` | Local `.7z` archives (`runs/track_a_control.7z`, `runs/track_a_full_softmax.7z`) contain `metrics.jsonl`, `train.log`, and `.pt`, **but `env.txt` / GPU model / UUID are absent** (local non-H100 `~4.47–4.49 GiB` `--grad-checkpointing` runs) and extracted dirs are not present. Tiny fused-Liger gradient-equivalence check remains pending. |
| [Cooldown shape](proposals/PROPOSAL-cosine-sqrt.md) | `pilot_5070ti`, `cooldown_cosine`, `cooldown_sqrt` | Local non-H100 runs (reported RTX 5070 Ti 16 GB WSL2; dirs + archives + `confronto_cooldown.{csv,png}` present locally). **`runs/cooldown_roots/stage1_end.pt` (and its SHA256 / root run identity) is Missing locally** (`pilot_5070ti/stage1_end.pt` SHA256 `5961ca46...` verified, identity vs root unconfirmed); `cooldown_sqrt` first-launch exit reason/cost missing; `cooldown_linear_replay` unrun. |
| [SwiGLU FFN](proposals/PROPOSAL_SWIGLU.md) | `pilot_swiglu`, `track_a_swiglu_d2048` | Both ran on **Modal `NVIDIA L4`** (**not H100**). `runs/track_a_swiglu_d2048/` and `runs/pilot_swiglu/{metrics.jsonl,train.log,env.txt,final_l3_mix.pt}` (`0.44089` h, `19.26 GiB`, `5.7157` trainer CE, SHA256 `940faf96...`) are recovered locally. **`pilot_swiglu` standalone `evaluate_loss.py` CE JSON is unrun**; matched `track_a_control_l4` (or H100 `track_a_swiglu_d2048` repeat if H100 parity is required) is unrun; `track_a_reglu2_d2048` is deferred. |

---

## 2. Unfinished or missing runs and artifacts

- **Missing raw logs for 2 post-`8a079d4` pilots (`pilot_200_a3_mha_kv8`, `pilot_200_a4_ple_pre_norm`)**: evaluation JSONs are in `evaluate/output/`, while raw `metrics.jsonl`, `train.log`, and `env.txt` (incl. `pilot_200_a4` step-0 CE) were not recovered in `origin/main` or locally.
- **Teammate Modal full-run dirs (`horizon_lr_adamw_x4`, `ablation_a1..a4`, plus 9 pre-`8a079d4` runs)**: H100 run logs, seeds, 0-replay counts, GPU-hours, VRAM, throughput, and checkpoint SHA256s are now verified in `origin/main` (`d5d5b0d` + `420c734`), though the large `.pt` checkpoints and raw `metrics.jsonl` files reside on teammates' Modal volumes/machines rather than gitignored local `runs/`.
- **Non-H100 hardware runs (important if strict single-GPU-setup comparability is required)**:
  - **Modal `NVIDIA L4` (not H100)**: `track_a_swiglu_d2048`, `pilot_swiglu`, `track_a_partial_rope50`, `pilot_partial_rope50`, plus `gpu_bench_l4`.
  - **Local non-H100 (reported RTX 5070 Ti / local archives, `fp=4fe74466...`)**: `pilot_5070ti`, `cooldown_cosine`, `cooldown_sqrt`, `track_a_control`, `track_a_full_softmax`.
  - **Other `gpu_bench_*` pilots**: `gpu_bench_a10` (`NVIDIA A10`), `gpu_bench_l40s` (`NVIDIA L40S`), `gpu_bench_a100_40gb` (`NVIDIA A100-SXM4-40GB`).
- **Missing standalone/historical artifacts**: `runs/cooldown_roots/stage1_end.pt`, `pilot_swiglu` standalone `evaluate_loss.py` JSON (checkpoint `runs/pilot_swiglu/final_l3_mix.pt` IS local), standalone pilot CE JSONs for `pilot_partial_rope50` and `pilot_ple_scale_{none,d_model}`, and `ablation_a4_ple_pre_norm` per-layer RMS numerical table. See [MANUAL_TODO_Daniele-Zu.md](MANUAL_TODO_Daniele-Zu.md) for the exact per-account breakdown of local and `zu-dani2004` Modal artifacts.
- **Comparison CSV/Plot status**: `evaluate/output/comparison.csv` (18 columns = `step`, `tokens`, + 16 runs; 74 rows) and `evaluate/output/comparison.png` now include `horizon_lr_adamw_x4` and `ablation_a1..a4` (resolved cleanly from `d5d5b0d`). Raw `metrics.jsonl` for `ablation_a1..a4` & `horizon_lr_adamw_x4` are still needed only if generating split training-loss curves (`P=10,240/14,336/32,768`).
- **Evaluator batch-size mismatch**: `horizon_lr_control_validation.json` and `horizon_lr_control_position.json` were scored at `--batch-size 1`, whereas `horizon_lr_adamw_x4` and `ablation_a1..a4` were scored at `--batch-size 20`.
- **Unrun / deferred follow-up runs**:
  - H100 repeats of non-H100 families if cross-family comparison on identical hardware is required (e.g., `track_a_swiglu_d2048` and/or `track_a_partial_rope50` on H100, or matched `track_a_control_l4` on L4).
  - Optional A3 mechanism controls: `ablation_a3_iso_dff3456` (`d_ff=3456, n_kv_heads=2`, exact `155,343,376` iso-params) and `ablation_a3_gqa_kv4` (`n_kv_heads=4`).
  - Clean zero-replay repeats if citing `track_a_ple_scale_d_model` or `horizon_lr_muon_x4` as exact-exposure claims.
  - Course RTX 3090 matched confirmation pair (if instructor does not accept Modal H100 evidence).
- **Pending Linux/CUDA unit-test verification at merged HEAD**: On this Windows host, `verify_artifacts.py --checkpoints none` PASSED, while `check_starter.py` and full `unittest` (`tests/test_n_kv_heads.py`, `tests/test_ple_pre_norm.py`, etc.) failed on Windows/WSL environment gaps (missing `torch`/`numpy` in system/WSL venvs and Windows symlink privileges). Run full preflight in the Linux/CUDA `.venv`.

---

## 3. Missing mandatory deliverables for the Main Modification (`modifica principale`)

Because two candidates lead on different criteria (`ablation_a3_mha_kv8` overall vs `horizon_lr_adamw_x4` iso-parameter), the status of both is tracked below until the team selects one:

| Mandatory item | `ablation_a3_mha_kv8` (#1 overall, `155.3M`) | `horizon_lr_adamw_x4` (#1 iso-param, `146.5M`) |
|---|---|---|
| Exact `2,999,910,400`-token checkpoint + SHA256 | Eval JSON verifies `step=18310`, `2,999,910,400`, SHA256 `fba59f92...` (verified by teammate on Modal/machine; `.pt` not on this machine). | Eval JSON verifies `step=18310`, `2,999,910,400`, SHA256 `c223849c...` (verified by teammate on Modal/machine; `.pt` not on this machine). |
| Load, evaluation & demo command | Eval commands documented; **fixed-prompt `scripts/generate.py` demonstration & failure case not yet run/recorded**. | Eval commands documented; **fixed-prompt `scripts/generate.py` demonstration & failure case not yet run/recorded**. |
| Verified full-vocab frozen CE | [Validation JSON](evaluate/output/ablation_a3_mha_kv8_validation.json) (**2.9841707572340965**, `bs=20`, BF16/Flash/Liger). **Re-run `horizon_lr_control` at `bs=20` for parity**. | [Validation JSON](evaluate/output/horizon_lr_adamw_x4_validation.json) (**2.9891551434993744**, `bs=20`, BF16/Flash/Liger). **Re-run `horizon_lr_control` at `bs=20` for parity**. |
| Complete zero-shot 4-task suite | [Benchmarks JSON](evaluate/output/ablation_a3_mha_kv8_benchmarks.json) (`limit=null`, `trunc=0`, `Avg4=44.687%`). Ready to tabulate with raw/norm + stderr. | [Benchmarks JSON](evaluate/output/horizon_lr_adamw_x4_benchmarks.json) (`limit=null`, `trunc=0`, `Avg4=44.043%`). Ready to tabulate with raw/norm + stderr. |
| Training curves (frozen CE + split train objectives) | All 74 validation points now in [comparison.csv](evaluate/output/comparison.csv) & [comparison.png](evaluate/output/comparison.png); raw `metrics.jsonl` needed only for split train curves (`P=10,240/14,336/32,768`). | All 74 validation points in `comparison.csv`/`comparison.png`; raw `metrics.jsonl` needed only for split training-loss curves by softmax candidate count. |
| Full parameter & cost report | Params `155,343,376` (`96,583,680` Muon / `58,759,696` AdamW, `0` aux, `117,595,792` active); H100 `2.07546` GPU-h, `21.00 GiB` alloc, `389,704.99` final / `442,907.95` S1 tok/s, `0` replays. Peak **reserved** VRAM & teammate Modal USD missing. | Params `146,496,016` (`87,736,320` Muon / `58,759,696` AdamW, `0` aux, `108,748,432` active); H100 `2.08744` GPU-h, `19.29 GiB` alloc, `430,376.85` final tok/s, `0` replays. Peak **reserved** VRAM & teammate Modal USD missing. |
| Specific correctness check | [tests/test_n_kv_heads.py](tests/test_n_kv_heads.py) exists in repo; **needs clean Linux/CUDA run output at `8d656ee`** + `pilot_200_a3_mha_kv8` `metrics.jsonl`. | [tests/test_peak_lr.py](tests/test_peak_lr.py) & [tests/test_modal_peak_lr.py](tests/test_modal_peak_lr.py) exist; **needs clean Linux/CUDA run output at `8d656ee`**. |
| Matched control comparison | `horizon_lr_control` shares H100/corpus fingerprint; **missing raw logs/env/manifest hashes & `bs=20` eval parity**. RTX 3090 disposition pending. | `horizon_lr_control` shares H100/corpus fingerprint; **missing raw logs/env/manifest hashes & `bs=20` eval parity**. RTX 3090 disposition pending. |
| Meaningful ablation | Has `n_kv_heads=2` vs `8` + position-bucket analysis; **optional iso-parameter `d_ff=3456` (or `n_kv_heads=4`) ablation not yet run** if reviewers question `+6.04%` params. | Complete 2×2+A1 LR ablation (`control`, `adamw_x4`, `x4`, `muon_x4` [replayed], `a1_muon_2x`). |
| Untouched held-out test / limitations | Public split only (`128×2048`), single seed `1337`; instructor held-out set pending. | Public split only (`128×2048`), single seed `1337`; instructor held-out set pending. |

---

## 4. Missing items for the Final Track A Report

Mapping against [templates/REPORT.md](templates/REPORT.md), [docs/DELIVERABLES.md](docs/DELIVERABLES.md), and the 12-section comparative-summary structure:

| # | Report section | Available evidence | Remaining work to close |
|---:|---|---|---|
| 1 | Title, team & Track A question | Authors, IDs, and Track A formulation in [PROPOSAL.md](proposals/PROPOSAL.md). | Finalize project title and submission metadata. |
| 2 | Claim, hypothesis & selection | Hypotheses and exploratory screening criteria documented across all 10 proposals. | Lock in **one** `modifica principale` (`ablation_a3_mha_kv8` vs `horizon_lr_adamw_x4`) and state formal selection rationale. |
| 3 | Baseline & matched controls | Historical 3B (`3.008161`) and matched controls (`horizon_lr_control`, `track_a_control`, `track_a_ple_scale_none`) documented. | Pull raw `horizon_lr_control` artifacts if missing, re-eval at `bs=20`, and record course RTX 3090 disposition. |
| 4 | Method & one principal change | Full technical explanations in `Experiments.md`, `PROPOSAL_MHA_KV8.md`, `PROPOSAL_ADAM.md`. | Export clean `git diff` / patch for the selected method and document exact hyperparameters. |
| 5 | Data provenance & exposure | Frozen hashes verified; Modal `metadata.json` SHA256s (`72b2c7cd...`, `c8f581d9...`) & 0-replay confirmations (`horizon_lr_adamw_x4`, `ablation_a1..a4`) recovered. | Export packed `.bin` shard SHA256s, local `data/ultrafineweb_3b/metadata.json` SHA256 (`4fe74466...`), and exact/near-duplicate leakage check. |
| 6 | Parameters & correctness | Exact total/trainable/deployed/active/Muon/AdamW counts verified in code/tests. | Run `check_starter.py` and full `unittest` in Linux/CUDA env at merged HEAD and attach passing test output. |
| 7 | Reproduction & environment | Modal & `train.sh` commands + H100/L4 `env.txt` documented. | Add outer launch strings, exact load/inference commands, and `templates/result.json`. |
| 8 | Pilot, ablation & negative results | Negative/inconclusive families (`full_softmax`, `swiglu_d2048`, `cooldown_cosine`, `muon_x4`, `a1_muon_2x`) & A1–A4 logs + `pilot_swiglu` checkpoint (`940faf96...`) documented. | Pull raw logs for `pilot_200_a3_mha_kv8` & `pilot_200_a4_ple_pre_norm`; run `evaluate_loss.py` on `runs/pilot_swiglu/final_l3_mix.pt`. |
| 9 | Quantitative results & comparative table | All 17 full-budget CE + position buckets + unlimited 4-task JSONs + H100 metrics present. | Fill comparative summary table joining row role, seed, hardware, params, checkpoint targets, actual exposures, frozen CE (`bs=20`), ΔCE, GPU-h, peak alloc/res VRAM, throughput, and 4 benchmarks (+ historical 3B row). |
| 10 | Curves & diagnostics | `comparison.csv` / `comparison.png` now cover all 16 full-budget runs (`18` cols × `74` rows); `confronto_cooldown.csv` & `confronto_swiglu.csv` present. | Pull `metrics.jsonl` if split training objectives (`P=10,240/14,336/32,768`) are plotted, and extract `ablation_a4` per-layer `ple_gate_rms_by_layer` / `ple_out_proj_rms_by_layer` table. |
| 11 | Interpretation, limits & total cost | Single-seed (`1337`), public split, replay caveats, hardware differences, **`108.67991` GPU-h** lower bound, and `zu-dani2004` Nov Modal billing (`$28.00142`) documented. | Add teammates' Modal billing USD (`--csv`), discuss effect size vs `0.00176`-nat control spread and benchmark stderr, and resolve non-H100 parity (L4/5070 Ti). |
| 12 | Artifact index, references & demo | Checkpoints/JSONs indexed; `templates/REPORT.md` & `templates/result.json` exist. | Upload final checkpoint to course storage with verified SHA256; run & record reproducible fixed-prompt `generate.py` output + failure case; complete `templates/REPORT.md` & `templates/result.json`. |

---

## 5. Actionable next steps

1. **Pull the 2 missing 200-step pilot logs (`pilot_200_a3_mha_kv8`, `pilot_200_a4_ple_pre_norm`), `ablation_a4` per-layer RMS table, and final checkpoint(s) for the chosen `modifica principale` + control:**
   ```bash
   for run in pilot_200_a3_mha_kv8 pilot_200_a4_ple_pre_norm ablation_a4_ple_pre_norm; do
     mkdir -p "runs/$run"
     modal volume get miniple-storage "runs/$run/metrics.jsonl" "runs/$run/"
     modal volume get miniple-storage "runs/$run/train.log" "runs/$run/"
     modal volume get miniple-storage "runs/$run/env.txt" "runs/$run/"
   done
   # Pull final checkpoint(s) for the chosen main modification + matched control:
   modal volume get miniple-storage runs/ablation_a3_mha_kv8/final_l3_mix.pt runs/ablation_a3_mha_kv8/
   modal volume get miniple-storage runs/horizon_lr_adamw_x4/final_l3_mix.pt runs/horizon_lr_adamw_x4/
   modal volume get miniple-storage runs/horizon_lr_control/final_l3_mix.pt runs/horizon_lr_control/
   ```

2. **(Optional if H100 parity is required for non-H100 runs) Re-run Modal L4 / local 5070 Ti runs on H100 (`modal run --detach modal/train.py ...`) and score local `pilot_swiglu`:**
   ```bash
   # Score already-downloaded pilot_swiglu checkpoint:
   python scripts/evaluate_loss.py --checkpoint runs/pilot_swiglu/final_l3_mix.pt \
     --data-dir baselines/validation --device cuda --dtype bf16 --batch-size 20 \
     --out evaluate/output/pilot_swiglu_validation.json
   ```

3. **Verify Modal/local packed `.bin` shard SHA256s, re-score `horizon_lr_control` at `--batch-size 20`, and run fixed-prompt generation demo:**
   ```bash
   python train.py --data-dir /vol/data/ultrafineweb_3b --validate-data-only
   sha256sum /vol/data/ultrafineweb_3b/metadata.json /vol/data/ultrafineweb_3b/*.bin
   mkdir -p evaluate/recheck
   python scripts/evaluate_loss.py --checkpoint runs/horizon_lr_control/final_l3_mix.pt \
     --data-dir baselines/validation --device cuda --dtype bf16 --batch-size 20 \
     --out evaluate/recheck/horizon_lr_control_bs20_validation.json
   python evaluate/position_bucket_ce.py --checkpoint runs/horizon_lr_control/final_l3_mix.pt \
     --data-dir baselines/validation --device cuda --dtype bf16 --batch-size 20 \
     --out evaluate/recheck/horizon_lr_control_bs20_position.json
   python scripts/generate.py --checkpoint runs/<CHOSEN_MAIN_RUN>/final_l3_mix.pt \
     --data-dir baselines/validation --prompt "The reason for the experiment was" \
     --temperature 0 --max-new-tokens 64 --seed 1337
   ```

4. **Run full Linux/CUDA CPU preflight & unit tests at merged HEAD:**
   ```bash
   git rev-parse HEAD
   python3 scripts/check_starter.py
   python3 scripts/verify_artifacts.py --checkpoints none
   python -m unittest discover -s tests -v
   ```

5. **Confirm hardware disposition & finalize submission deliverables:**
   - Decide between `ablation_a3_mha_kv8` (`2.984171`, `+6.04%` params) and `horizon_lr_adamw_x4` (`2.989155`, exact `146.5M` iso-params) as the single `modifica principale` (and run `ablation_a3_iso_dff3456` or RTX 3090 confirmation only if required by instructor/budget).
   - Collect teammates' Modal billing CSVs, complete `templates/REPORT.md` and `templates/result.json`, attach verified checkpoint SHA256s, and package raw logs/evaluations.
