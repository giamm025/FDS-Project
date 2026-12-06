# Track A TODO report

Audited at repository HEAD `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe` (2026-12-06). The [master proposal](proposals/PROPOSAL.md) and the nine family proposals under `proposals/` contain all recoverable evidence across **22 measured runs** (17 full 3B runs + 5 bounded pilots) and 5 GPU cost-benchmark runs.

**Provisional leading candidates for `modifica principale`** (exploratory single-seed H100 screening on the public `128 × 2,048` frozen validation split):
1. **`ablation_a3_mha_kv8`** (**#1 overall CE**, Full MHA `--n-kv-heads 8`, `155,343,376` params = `+6.04%` inside ±10% band): frozen CE **2.9841707572340965** (PPL `19.770101223678694`), **−0.023968** nats vs `horizon_lr_control` (`3.0081390477716923`), `Avg4 = 44.687%`. [MHA proposal](proposals/PROPOSAL_MHA_KV8.md)
2. **`horizon_lr_adamw_x4`** (**#1 exact iso-parameter CE**, 4× AdamW `2.4e-3` / 1× Muon `8e-4`, `146,496,016` params): frozen CE **2.9891551434993744** (PPL `19.868889038470265`), **−0.018984** nats vs `horizon_lr_control`, `Avg4 = 44.043%`, backed by the full 2×2+A1 LR factorial. [AdamW proposal](proposals/PROPOSAL_ADAM.md)

The team must formally lock in **one** `modifica principale`, pull the raw Modal run logs/checkpoints for the 7 post-`8a079d4` runs, reconcile `--batch-size 20` evaluation parity on `horizon_lr_control`, and obtain instructor hardware approval (or confirm on the allocated RTX 3090).

---

## 1. Missing or incomplete `PROPOSAL*.md` fields (per file and per run)

Across **all recorded runs**, the following cross-cutting provenance fields remain missing locally: literal outer shell/Modal invocation string, exact deployed Git commit + dirty patch / Modal image ID, prepared `metadata.json` file SHA256 and packed shard SHA256s, document/near-duplicate leakage check between train/val/benchmarks, GPU UUID and course allocation approval, peak **reserved** VRAM, process-level / billed GPU-hours (including setup, eval, and offline prep), and CPU/RAM/storage/compiler-cache policy.

| Proposal | Runs covered | Missing fields and open evidence |
|---|---|---|
| [Master](proposals/PROPOSAL.md) | All 10 families, 23 runs + 5 `gpu_bench_*` | Final team lock-in of one `modifica principale`; RTX 3090 course approval or confirmation; local `data/ultrafineweb_3b/metadata.json` SHA256 (`4fe74466...`) & packed `.bin` shard SHA256s (Modal `metadata.json` SHA256s `72b2c7cd...` and `c8f581d9...` now recovered); leakage check; full billed compute; instructor held-out split. Local window 512 (`29504a1`) has config/tests only and no run evidence. |
| [Full MHA (`n_kv_heads=8`)](proposals/PROPOSAL_MHA_KV8.md) | `pilot_200_a3_mha_kv8`, `ablation_a3_mha_kv8` | Both `evaluate/output/` validation/position JSONs (and full benchmarks for A3) are present, but **raw `runs/pilot_200_a3_mha_kv8/` and `runs/ablation_a3_mha_kv8/` directories are Missing locally**: missing `metrics.jsonl`, `train.log`, `env.txt`, `.pt` files, confirmed `seed`, `data_fingerprint`, zero-replay confirmation, GPU model/UUID, GPU-hours, peak allocated/reserved VRAM, and throughput. Optional iso-parameter `d_ff=3456` / `n_kv_heads=4` ablations remain unrun. |
| [AdamW 4× peak](proposals/PROPOSAL_ADAM.md) | `horizon_lr_adamw_x4` (+ `horizon_lr_*` comparators) | Full `evaluate/output/` validation/position/benchmark JSONs and all 74 points in `comparison.csv` exist, but **raw `runs/horizon_lr_adamw_x4/` is Missing locally**: missing `metrics.jsonl`, `train.log`, `env.txt`, `.pt`, confirmed `seed`, `data_fingerprint`, zero-replay confirmation, GPU model/UUID, GPU-hours, peak allocated/reserved VRAM, and throughput. `horizon_lr_control` validation used `bs=1` vs `bs=20` here. |
| [Horizon LR & Muon](proposals/PROPOSAL_HORIZON_LR.md) | `horizon_lr_{control,x4,muon_x4,adamw_x4}`, `ablation_a1_muon_2x` | First three runs have `8a079d4`-audited log stats, but **raw `runs/` dirs for all 5 runs are Missing locally**. `ablation_a1_muon_2x` has full `evaluate/output/` JSONs (`bs=20`), missing `metrics.jsonl`/`env.txt`/GPU-hours/VRAM/throughput/seed/replay check. `horizon_lr_muon_x4` lacks old resume `latest.pt` SHA256, interruption cause, and exact unlogged tail (`≥ 119,603,200` replayed). |
| [PLE Pre-Norm](proposals/PROPOSAL_PLE_PRE_NORM.md) | `pilot_200_a4_ple_pre_norm`, `ablation_a4_ple_pre_norm` | Both `evaluate/output/` validation/position JSONs (and full benchmarks for A4) exist, but **raw `runs/pilot_200_a4_ple_pre_norm/` and `runs/ablation_a4_ple_pre_norm/` are Missing locally**: missing `metrics.jsonl` (including step-0 CE and per-layer `ple_gate_rms_by_layer` / `ple_out_proj_rms_by_layer` diagnostics), `train.log`, `env.txt`, `.pt`, confirmed `seed`, `data_fingerprint`, zero-replay confirmation, GPU-hours, peak VRAM, and throughput. |
| [PLE static scale](proposals/PROPOSAL_PLE_STATIC_SCALE.md) | `pilot_ple_scale_{none,d_model}`, `track_a_ple_scale_{none,d_model}`, `ablation_a2_ple_scale_ple_dim` | **All 5 raw `runs/` dirs are Missing locally**. `ablation_a2_ple_scale_ple_dim` has `evaluate/output/` JSONs (`bs=20`), missing `metrics.jsonl` (`s12750` trajectory, 0-replay check), `env.txt`, GPU-hours, VRAM, throughput, and seed confirmation. Pilots lack standalone CE JSONs; `track_a_ple_scale_d_model` lacks old resume `latest.pt` SHAs and exact replay tails (`≥ 268,697,600` replayed); trained static/context RMS on `.pt` weights unmeasured. |
| [Partial RoPE](proposals/PROPOSAL_PARTIAL_ROPE.md) | `pilot_partial_rope50`, `track_a_partial_rope50` | **Raw `runs/` dirs are Missing locally** (8a079d4-audited stats retained). Pilot lacks standalone CE JSON; matched L4 NoPE control (`pilot_rope_nope_l4`, `track_a_control_l4`) and `track_a_rope100` remain unrun. |
| [Full softmax](proposals/PROPOSAL_FULL_SOFTMAX.md) | `track_a_control`, `track_a_full_softmax` | Local `.7z` archives (`runs/track_a_control.7z`, `runs/track_a_full_softmax.7z`) contain `metrics.jsonl`, `train.log`, and `.pt`, **but `env.txt` / GPU model / UUID are absent** and extracted dirs are not present. Tiny fused-Liger gradient-equivalence check remains pending. |
| [Cooldown shape](proposals/PROPOSAL-cosine-sqrt.md) | `pilot_5070ti`, `cooldown_cosine`, `cooldown_sqrt` | Extracted dirs, archives, `runs/confronto_cooldown.csv`, and `runs/confronto_cooldown.png` are present locally; **`runs/cooldown_roots/stage1_end.pt` (and its SHA256 / root run identity) is Missing locally** (`pilot_5070ti/stage1_end.pt` SHA256 `5961ca46...` is verified, identity vs root unconfirmed); `cooldown_sqrt` first-launch exit reason/cost missing; `cooldown_linear_replay` unrun. |
| [SwiGLU FFN](proposals/PROPOSAL_SWIGLU.md) | `pilot_swiglu`, `track_a_swiglu_d2048` | `runs/track_a_swiglu_d2048/` (`env.txt` confirms `NVIDIA L4`, `torch 2.8.0+cu128`, `flash_attn 2.8.3.post1`), `runs/pilot_5070ti/`, and `runs/pilot_swiglu/{metrics.jsonl,train.log,env.txt}` (recovered from Modal `miniple-storage`: `0.44089` h, `19.26 GiB`, `5.7157` trainer CE) are present locally. **`pilot_swiglu` checkpoint SHA256 & standalone scorer JSON remain on Modal**; matched `track_a_control_l4` is unrun; `track_a_reglu2_d2048` is deferred. |

---

## 2. Unfinished or missing runs and artifacts

- **Missing local raw Modal run directories (16 Modal runs total)**:
  - **7 post-`8a079d4` runs** (`horizon_lr_adamw_x4`, `ablation_a1_muon_2x`, `ablation_a2_ple_scale_ple_dim`, `pilot_200_a3_mha_kv8`, `ablation_a3_mha_kv8`, `pilot_200_a4_ple_pre_norm`, `ablation_a4_ple_pre_norm`): evaluation JSONs are in `evaluate/output/`, while `runs/<name>/{metrics.jsonl,train.log,env.txt,final_l3_mix.pt}` remain on Modal `/vol/runs/`.
  - **9 pre-`8a079d4` Modal runs** (`pilot_partial_rope50`, `track_a_partial_rope50`, `pilot_ple_scale_none`, `pilot_ple_scale_d_model`, `track_a_ple_scale_none`, `track_a_ple_scale_d_model`, `horizon_lr_control`, `horizon_lr_x4`, `horizon_lr_muon_x4`): `8a079d4`-audited stats are preserved, but raw files are absent in this checkout.
  - **2 locally archived runs** (`track_a_control.7z`, `track_a_full_softmax.7z`): stored as `.7z` in `runs/`, not extracted (neither archive contains `env.txt`).
  - **5 GPU benchmark pilots** (`gpu_bench_{l4,a10,l40s,a100_40gb,h100}`) & **`pilot_swiglu`**: logs/env recovered locally from Modal `miniple-storage` (checkpoints remain on Modal).
- **Missing standalone/historical artifacts**: `runs/cooldown_roots/stage1_end.pt`, `pilot_swiglu` checkpoint SHA256 / standalone CE JSON, standalone pilot CE JSONs for `pilot_partial_rope50` and `pilot_ple_scale_{none,d_model}`. See [MANUAL_TODO_Daniele-Zu.md](MANUAL_TODO_Daniele-Zu.md) for the exact per-account breakdown of local and `zu-dani2004` Modal artifacts.
- **Unupdated derived curve artifacts**: `evaluate/output/comparison.csv` and `evaluate/output/comparison.png` do **not** yet include `ablation_a1_muon_2x`, `ablation_a2_ple_scale_ple_dim`, `ablation_a3_mha_kv8`, or `ablation_a4_ple_pre_norm` (requires pulling their `metrics.jsonl` and regenerating plots).
- **Evaluator batch-size mismatch**: `horizon_lr_control_validation.json` and `horizon_lr_control_position.json` were scored at `--batch-size 1`, whereas `horizon_lr_adamw_x4` and `ablation_a1..a4` were scored at `--batch-size 20`.
- **Unrun / deferred follow-up runs**:
  - Optional A3 mechanism controls: `ablation_a3_iso_dff3456` (`d_ff=3456, n_kv_heads=2`, exact `155,343,376` iso-params) and `ablation_a3_gqa_kv4` (`n_kv_heads=4`).
  - Clean zero-replay repeats if citing `track_a_ple_scale_d_model` or `horizon_lr_muon_x4` as exact-exposure claims.
  - Matched L4 control `track_a_control_l4` (if reopening SwiGLU or Partial RoPE), `cooldown_linear_replay` (blocked on missing root checkpoint).
  - Course RTX 3090 matched confirmation pair (if instructor does not accept Modal H100 evidence).
- **Pending Linux/CUDA unit-test verification at HEAD `8d656ee`**: On this Windows host, `verify_artifacts.py --checkpoints none` PASSED, while `check_starter.py` and full `unittest` (`tests/test_n_kv_heads.py`, `tests/test_ple_pre_norm.py`, etc.) failed on Windows/WSL environment gaps (missing `torch`/`numpy` in system/WSL venvs and Windows symlink privileges). Run full preflight in the Linux/CUDA `.venv`.

---

## 3. Missing mandatory deliverables for the Main Modification (`modifica principale`)

Because two candidates lead on different criteria (`ablation_a3_mha_kv8` overall vs `horizon_lr_adamw_x4` iso-parameter), the status of both is tracked below until the team selects one:

| Mandatory item | `ablation_a3_mha_kv8` (#1 overall, `155.3M`) | `horizon_lr_adamw_x4` (#1 iso-param, `146.5M`) |
|---|---|---|
| Exact `2,999,910,400`-token checkpoint + SHA256 | Eval JSON verifies `step=18310`, `2,999,910,400`, SHA256 `fba59f92...`. **Checkpoint `.pt` Missing locally** (pull from Modal & re-verify SHA256). | Eval JSON verifies `step=18310`, `2,999,910,400`, SHA256 `c223849c...`. **Checkpoint `.pt` Missing locally** (pull from Modal & re-verify SHA256). |
| Load, evaluation & demo command | Eval commands documented; **fixed-prompt `scripts/generate.py` demonstration & failure case not yet run/recorded**. | Eval commands documented; **fixed-prompt `scripts/generate.py` demonstration & failure case not yet run/recorded**. |
| Verified full-vocab frozen CE | [Validation JSON](evaluate/output/ablation_a3_mha_kv8_validation.json) (**2.9841707572340965**, `bs=20`, BF16/Flash/Liger). **Re-run `horizon_lr_control` at `bs=20` for parity**. | [Validation JSON](evaluate/output/horizon_lr_adamw_x4_validation.json) (**2.9891551434993744**, `bs=20`, BF16/Flash/Liger). **Re-run `horizon_lr_control` at `bs=20` for parity**. |
| Complete zero-shot 4-task suite | [Benchmarks JSON](evaluate/output/ablation_a3_mha_kv8_benchmarks.json) (`limit=null`, `trunc=0`, `Avg4=44.687%`). Ready to tabulate with raw/norm + stderr. | [Benchmarks JSON](evaluate/output/horizon_lr_adamw_x4_benchmarks.json) (`limit=null`, `trunc=0`, `Avg4=44.043%`). Ready to tabulate with raw/norm + stderr. |
| Training curves (frozen CE + split train objectives) | **`metrics.jsonl` Missing locally**; not yet in `comparison.csv`/`comparison.png`. | All 74 val points in `comparison.csv`, but **`metrics.jsonl` Missing locally** (needed for split training-loss curves by softmax candidate count `P=10,240`/`14,336`/`32,768`). |
| Full parameter & cost report | Params `155,343,376` (`96,583,680` Muon / `58,759,696` AdamW, `0` aux, `117,595,792` active). **Measured GPU-h, peak allocated/reserved VRAM, throughput, 0-replay confirmation, and billed cost Missing locally**. | Params `146,496,016` (`87,736,320` Muon / `58,759,696` AdamW, `0` aux, `108,748,432` active). **Measured GPU-h, peak allocated/reserved VRAM, throughput, 0-replay confirmation, and billed cost Missing locally**. |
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
| 5 | Data provenance & exposure | Frozen hashes verified; source pins documented. | Export prepared `metadata.json` SHA256, packed `.bin` hashes, exact/near-duplicate leakage check, and confirm 0 replays from `metrics.jsonl` for post-`8a079d4` runs. |
| 6 | Parameters & correctness | Exact total/trainable/deployed/active/Muon/AdamW counts verified in code/tests. | Run `check_starter.py` and full `unittest` in Linux/CUDA env at `8d656ee` and attach passing test output. |
| 7 | Reproduction & environment | Modal & `train.sh` commands documented. | Pull `env.txt` & outer launch records; add exact load/inference commands and `templates/result.json`. |
| 8 | Pilot, ablation & negative results | All negative/inconclusive families (`full_softmax`, `swiglu_d2048`, `cooldown_cosine`, `muon_x4`, `a1_muon_2x`) & A1–A4 pilots documented. | Pull raw logs for `pilot_200_a3_mha_kv8`, `pilot_200_a4_ple_pre_norm`, `ablation_a1..a4`, and `pilot_swiglu` (if recoverable). |
| 9 | Quantitative results & comparative table | All 17 full-budget CE + position buckets + unlimited 4-task JSONs present. | Fill comparative summary table joining row role, seed, hardware, params, checkpoint targets, actual exposures, frozen CE (`bs=20`), ΔCE, GPU-h, peak alloc/res VRAM, throughput, and 4 benchmarks (+ historical 3B row). |
| 10 | Curves & diagnostics | `comparison.csv` covers 12 runs; `confronto_cooldown.csv` & `confronto_swiglu.csv` present. | Pull `metrics.jsonl` for `ablation_a1..a4` & `horizon_lr_adamw_x4`, plot matched CE vs tokens + split training objectives (`P=10,240/14,336/32,768`), and summarize `ablation_a4` gate/out_proj RMS. |
| 11 | Interpretation, limits & total cost | Single-seed (`1337`), public split, replay caveats, and hardware differences noted. | Sum all attempted GPU-hours (including `gpu_bench_*`, pilots, retries, eval, prep) and billed USD; discuss effect size vs `0.00176`-nat control spread and benchmark stderr. |
| 12 | Artifact index, references & demo | Checkpoints/JSONs indexed; `templates/REPORT.md` & `templates/result.json` exist. | Upload final checkpoint to course storage with verified SHA256; run & record reproducible fixed-prompt `generate.py` output + failure case; complete `templates/REPORT.md` & `templates/result.json`. |

---

## 5. Actionable next steps

1. **Pull missing raw Modal run artifacts (`metrics.jsonl`, `train.log`, `env.txt`, `final_l3_mix.pt`) and check `pilot_swiglu` / `gpu_bench_*`:**
   ```bash
   modal volume ls miniple-storage runs
   for run in horizon_lr_adamw_x4 ablation_a1_muon_2x ablation_a2_ple_scale_ple_dim \
              pilot_200_a3_mha_kv8 ablation_a3_mha_kv8 pilot_200_a4_ple_pre_norm ablation_a4_ple_pre_norm \
              horizon_lr_control horizon_lr_x4 horizon_lr_muon_x4; do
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

2. **Verify zero-replay exposure, GPU-hours, VRAM, throughput, and `metadata.json` hashes from retrieved logs & Modal corpus:**
   ```bash
   # On Modal or wherever /vol/data/ultrafineweb_3b lives:
   python train.py --data-dir /vol/data/ultrafineweb_3b --validate-data-only
   sha256sum /vol/data/ultrafineweb_3b/metadata.json /vol/data/ultrafineweb_3b/tokenizer.json \
     /vol/data/ultrafineweb_3b/val_l2.bin /vol/data/ultrafineweb_3b/stage1_l2.bin \
     /vol/data/ultrafineweb_3b/decay_l2.bin /vol/data/ultrafineweb_3b/decay_l3_qa.bin \
     /vol/data/ultrafineweb_3b/decay_l3_style.bin
   ```

3. **Re-score `horizon_lr_control` at `--batch-size 20` (for strict eval parity) and run fixed-prompt generation demo:**
   ```bash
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

4. **Run full Linux/CUDA CPU preflight & unit tests at `8d656ee` and regenerate `comparison.csv` / `comparison.png`:**
   ```bash
   git rev-parse HEAD
   python3 scripts/check_starter.py
   python3 scripts/verify_artifacts.py --checkpoints none
   python -m unittest discover -s tests -v
   python evaluate/comparison.py
   python loss_plots.py runs/horizon_lr_control runs/horizon_lr_adamw_x4 runs/ablation_a3_mha_kv8
   ```

5. **Confirm hardware disposition & finalize submission deliverables:**
   - Decide between `ablation_a3_mha_kv8` (`2.984171`, `+6.04%` params) and `horizon_lr_adamw_x4` (`2.989155`, exact `146.5M` iso-params) as the single `modifica principale` (and run `ablation_a3_iso_dff3456` or RTX 3090 confirmation only if required by instructor/budget).
   - Complete `templates/REPORT.md` and `templates/result.json`, attach verified checkpoint SHA256s, and package raw logs/evaluations.
