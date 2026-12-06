# Track A experiment proposal — Full Multi-Head Attention (`n_kv_heads=8`)

- **Team / authors** — [Track A team](PROPOSAL.md#team-and-common-protocol).
- **Primary track** — A, scratch pretraining. Single-factor architectural ablation (`ablation_a3_mha_kv8`).
- **Research question** — Does removing the 4:1 GQA bottleneck (`n_kv_heads=2` → `8`, full MHA) across all 18 layers lower frozen full-vocabulary CE at exactly 2,999,910,400 next-token targets while staying inside the ±10% parameter band?
- **Hypothesis and mechanism** — Baseline MiniPLE ([model.py](../model.py)) uses 4:1 GQA (`n_heads=8`, `n_kv_heads=2`, `head_dim=64`), restricting every position's key/value width to `128` (`0.20 × d_model`). On the 6 global layers attending over 2,048 tokens, 4 query heads share each 64-dim K/V pair. Setting `--n-kv-heads 8` gives every query head an independent K/V head (`kv_width=512`), expands `qkv_proj` from `[768, 640]` to `[1536, 640]`, and merges Q/K/V slices in [muon.py](../muon.py) into one `54 × [512, 640]` Newton-Schulz bucket (reducing Muon buckets from 8 to 7). The trade-off is `+8,847,360` parameters (`+6.04%`, strictly within the `131,846,415–161,145,617` band) and higher K/V activation memory.
- **Metric and falsification** — Full-vocabulary next-token CE on the frozen `128 × 2,048` validation set via `scripts/evaluate_loss.py` at 2,999,910,400 training targets. Candidate-minus-control ΔCE ≤ −0.010 nats relative to `horizon_lr_control` (`3.0081390477716923`), paired with position-bucket gains across `512–1023` and `1024–2047` (`256–2047_agg` gain ≥ 0.010 nats), supports the hypothesis. ΔCE > −0.010 or failure to improve `512–2047` buckets counts against the `+6.04%` parameter addition.
- **Control and treatment** — `horizon_lr_control` uses `--n-kv-heads 2` (`146,496,016` params). `ablation_a3_mha_kv8` changes `--n-kv-heads` to `8` (`155,343,376` params) while keeping scratch init, seed `1337`, AdamW `6e-4`, Muon `8e-4`, `d_model=640`, `d_ff=3072`, `local_window=256`, `global_rope_fraction=0.0`, `ple_static_scale=none`, `ple_pre_norm=False`, PR360 before cooldown, linear WSD, BF16, and Modal H100 class fixed. Because `ablation_a3_mha_kv8` adds `+6.04%` parameters, an optional iso-parameter FFN control (`d_ff=3456, n_kv_heads=2`, exact same `155,343,376` params) or intermediate `n_kv_heads=4` (`149,445,136` params) isolates head diversity from total capacity.
- **Parameters / expected VRAM** — **155,343,376** total, trainable, and deployed parameters (`+8,847,360` = `+6.04%`, `5,802,241` below the `161,145,617` Track A cap): **96,583,680** in Muon (`qkv_proj` across 18 layers adds `+8,847,360`) and **58,759,696** in AdamW (`q_norm`/`k_norm` remain shared `nn.RMSNorm(64)`). Zero auxiliary heads. Under the dense + 1 static PLE row active convention, active-per-token parameters are **117,595,792**. Estimated H100 peak allocated VRAM was `~21.1–21.4 GiB` (`+1.6–2.1 GiB` over `19.29 GiB`). Measured peak allocated/reserved VRAM and throughput for `pilot_200_a3_mha_kv8` and `ablation_a3_mha_kv8` are **Missing locally** (raw `metrics.jsonl` / `train.log` / `env.txt` remain on Modal).
- **Start / data / budget** — Random initialization, planned seed `1337`, zero inherited weights/tokens. Pilot uses `/vol/data/pilot_32m` (`32,768,000` targets = 200 updates); full run uses `/vol/data/ultrafineweb_3b` (`2,999,910,400` targets = 18,310 updates, 250-update eval grid). Actual `seed`, `data_fingerprint`, prepared `metadata.json` SHA256, and zero-replay confirmation from `metrics.jsonl` are **Missing locally (eval JSONs only)**.
- **GPU allocation and cost** — Modal H100 80GB intended/launched per [implementation instructions](../EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md) (estimated `~$0.69` for 200-step pilot; `~1.95h` / `~$8.10` for 3B + eval). Actual GPU model/UUID, approved course allocation, measured trainer GPU-hours, billed hours, and preprocessing/eval job costs are **Missing locally**.
- **Pilot, correctness and ablation** — Mandatory 200-step engineering pilot `pilot_200_a3_mha_kv8` completed and produced standalone frozen CE (`5.673532426357269`) and position-bucket JSON. CPU unit tests [test_n_kv_heads.py](../tests/test_n_kv_heads.py) cover `{1,2,4,8}` config validation, exact parameter (`155,343,376`) and Muon bucket (`7`) counts, causal invariance, gradient flow on `qkv_proj` and `sink_logits`, checkpoint round-trip, `--n-kv-heads` CLI/resume mismatch guard, and `modal_run.py` wiring. **Note**: Linux/CUDA test execution at HEAD `8d656ee` is pending verification on the Windows host (which lacks `torch` in system Python and hit symlink/path issues). Optional iso-parameter (`d_ff=3456`) and `n_kv_heads=4` ablations remain **Planned / Not yet run**.
- **Stopping and saving** — Stop at 200 updates (`pilot_200_a3_mha_kv8`) or 18,310 updates (`ablation_a3_mha_kv8`) and save `final_l3_mix.pt`. Preserve all interrupted/failed attempts and log any replay if resumed.
- **Final evaluation and held-out plan** — Standalone frozen CE (`--batch-size 20`, CUDA BF16, FlashAttention, Liger), position-bucket CE, and unlimited four-task zero-shot benchmarks (`limit=null`, `truncated_requests=0`) are archived in `evaluate/output/` for `ablation_a3_mha_kv8`, alongside frozen CE and position buckets for `pilot_200_a3_mha_kv8`. Note that `horizon_lr_control` archived validation/position JSONs used `--batch-size 1` (`modal_run.py` historical vs current default `20`); re-run `horizon_lr_control` at `--batch-size 20` or `ablation_a3_mha_kv8` at `--batch-size 1` for strict batch-size parity. Instructor-held-out test evaluation is pending.
- **Primary code revisions** — Plumbing, `tests/test_n_kv_heads.py`, and evaluation JSONs landed in Git `8d656ee229aae53c47d4ac9f38c2513b16fbf9fe` (on top of `0fc3d5c853ba014359bdf8b0076578e9327edd3b`). Exact deployed training commit/dirty diff and Modal image ID are **Missing locally**.
- **Risks and decision** — `ablation_a3_mha_kv8` achieved frozen CE **2.9841707572340965** (PPL **19.770101223678694**), **−0.023968** nats below `horizon_lr_control` (`3.0081390477716923`) and **−0.004984** nats below `horizon_lr_adamw_x4` (`2.9891551434993744`), with gains across every position bucket (`0–255`: −0.035472, `256–511`: −0.031709, `512–1023`: −0.024845, `1024–2047`: −0.018719, `256–2047_agg`: −0.022325) and the highest `Avg4` zero-shot score (**44.687%** vs `44.485%` control). Status: `miglioramento · preliminary` (currently #1 overall CE in exploratory screening). Pending before final Track A lock-in: pull `runs/ablation_a3_mha_kv8/` and `runs/pilot_200_a3_mha_kv8/` (`metrics.jsonl`, `env.txt`, `train.log`, `final_l3_mix.pt`) to verify zero replays, exact seed/fingerprint, GPU-hours, VRAM, and throughput; run `--batch-size 20` parity on `horizon_lr_control`; and confirm whether the `+6.04%` parameter increase is preferred over the iso-parameter `horizon_lr_adamw_x4` (`2.989155`) or whether an iso-parameter `d_ff=3456` control is needed.

## Training and evaluation commands

Exact historic outer launch stdout/shell logs are **Missing locally**. The commands below match [modal_run.py](../modal_run.py) and [EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md](../EXPERIMENTS_IMPLEMENTATION_INSTRUCTIONS.md) at revision `8d656ee`:

```bash
# Modal H100 (intended/documented workflow)
modal run modal_run.py --action prepare --pilot
modal run --detach modal_run.py --action train --gpu H100 --pilot \
  --run-name pilot_200_a3_mha_kv8 --n-kv-heads 8 --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 \
  --run-name pilot_200_a3_mha_kv8 --no-run-benchmarks

modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --gpu H100 \
  --run-name ablation_a3_mha_kv8 --n-kv-heads 8 --seed 1337
modal run --detach modal_run.py --action eval --gpu H100 \
  --run-name ablation_a3_mha_kv8

# Equivalent local RTX 3090 / Linux worker invocation (if confirming on course GPU; add --grad-checkpointing if VRAM-bound)
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
GPU_ID="${GPU_ID:?Set assigned GPU}" OUT_DIR=runs/confirm_a3_mha_kv8 \
  bash scripts/train.sh --n-kv-heads 8 --seed 1337
```

## Experiment ledger

Raw `runs/pilot_200_a3_mha_kv8/` and `runs/ablation_a3_mha_kv8/` files (`metrics.jsonl`, `train.log`, `env.txt`, `.pt`) and `runs/horizon_lr_control/` are **Missing locally** (retained on Modal `/vol/runs/`). All CE, PPL, position-bucket, benchmark, and SHA256 values below for A3 are extracted directly from `../evaluate/output/*.json`. `horizon_lr_control` log fields (`1.91754` GPU-h, `19.29 GiB`, `423242.00` tok/s, seed `1337`, 0 replays) were recorded in the `8a079d4` audit.

| Run | Change | Seed | Checkpoint targets | Actual exposures | GPU / logged GPU-hours | Peak GiB / final targets/s | Frozen CE (eval bs) | Status and next decision |
|---|---|---:|---:|---|---|---|---:|---|
| `horizon_lr_control` | Baseline GQA `n_kv_heads=2`, `146,496,016` params | 1337 | 2,999,910,400 | 2,999,910,400 | H100 80GB HBM3 / 1.91754 | 19.29 / 423242.00 | [3.0081390477716923](../evaluate/output/horizon_lr_control_validation.json) (`bs=1`) | `risultato inconclusivo · control`. Re-score at `bs=20` for strict parity. |
| `pilot_200_a3_mha_kv8` | Full MHA `--n-kv-heads 8`, 200-step pilot (`155,343,376` params) | Missing locally (planned 1337) | 32,768,000 | Missing locally (eval step=200) | Missing locally | Missing locally | [5.673532426357269](../evaluate/output/pilot_200_a3_mha_kv8_validation.json) (`bs=20`) | `risultato inconclusivo · engineering pilot`. Pull raw `metrics.jsonl` / `env.txt` from Modal. |
| `ablation_a3_mha_kv8` | Full MHA `--n-kv-heads 8`, full 3B (`155,343,376` params) | Missing locally (planned 1337) | 2,999,910,400 | Missing locally (eval step=18310) | Missing locally | Missing locally | [2.9841707572340965](../evaluate/output/ablation_a3_mha_kv8_validation.json) (`bs=20`) | `miglioramento · preliminary`. Pull Modal logs/ckpt; verify 0 replays & RTX 3090 disposition. |

| Run | Recorded corpus path | Initialization / interruption / resume | Final checkpoint SHA256 | Position buckets & Zero-shot evidence |
|---|---|---|---|---|
| `horizon_lr_control` | `/vol/data/ultrafineweb_3b` | Scratch, zero inherited, no logged resume. | `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1` | [Position](../evaluate/output/horizon_lr_control_position.json) · [Four tasks](../evaluate/output/horizon_lr_control_benchmarks.json) |
| `pilot_200_a3_mha_kv8` | Missing locally (`/vol/data/pilot_32m` planned) | Missing locally (eval `step=200`, `32,768,000` tokens) | `102aba193fc467775bb3eef6eabd229184528a7b611b172b9ebb3b3588b37e8b` | [Position](../evaluate/output/pilot_200_a3_mha_kv8_position.json) · Benchmarks skipped (`--no-run-benchmarks`) |
| `ablation_a3_mha_kv8` | Missing locally (`/vol/data/ultrafineweb_3b` planned) | Missing locally (eval `step=18310`, `2,999,910,400` tokens) | `fba59f92b2b7253afd2bcf75457b4c601aba77eef56b52713e62800279fc7563` | [Position](../evaluate/output/ablation_a3_mha_kv8_position.json) · [Four tasks](../evaluate/output/ablation_a3_mha_kv8_benchmarks.json) |

### Position-bucket CE & Zero-shot summary (`ablation_a3_mha_kv8` vs `horizon_lr_control`)

- **Position buckets (`262,144` targets)**: `0–255`: **3.183988** (Δ `−0.035472`), `256–511`: **2.984811** (Δ `−0.031709`), `512–1023`: **2.954483** (Δ `−0.024845`), `1024–2047`: **2.948900** (Δ `−0.018719`), `256–2047_agg`: **2.955625** (Δ `−0.022325`).
- **Zero-shot (no limit, `truncated_requests=0`)**: HellaSwag `acc_norm=33.489% ± 0.47%` (`acc=30.014%`), PIQA `acc=64.091% ± 1.12%` (`acc_norm=63.493%`), ARC-Easy `acc=54.545% ± 1.02%` (`acc_norm=48.064%`), ARC-Challenge `acc_norm=26.621% ± 1.29%` (`acc=23.294%`), `Avg4=44.687%` (vs `44.485%` control).

### Planned or deferred ablations

| Run | Configuration | Planned seed | Planned targets | Status and next decision |
|---|---|---:|---|---|
| `ablation_a3_iso_dff3456` | `n_kv_heads=2, d_ff=3456` (`155,343,376` exact iso-params) | 1337 | 2,999,910,400 | Planned / Not yet run. Run if needed to isolate K/V diversity from `+6.04%` capacity. |
| `ablation_a3_gqa_kv4` | `n_kv_heads=4` (`149,445,136` params, 2:1 GQA) | 1337 | 2,999,910,400 | Planned / Not yet run. Optional intermediate KV-head dose ablation. |
