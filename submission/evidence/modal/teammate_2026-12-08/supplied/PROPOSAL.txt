# MiniPLE Track A master proposal and experiment index

**Full MHA has the lowest frozen validation CE in the downloaded screen** at **2.984171**, a **0.023968-nat** gain over the batch-20 Horizon control. It uses **155,343,376** parameters, up **6.04%** and within the course band. **4× AdamW with baseline Muon has the lowest CE at exactly 146,496,016 parameters** at **2.989155**, a **0.018984-nat** gain over the same control. Both completed the exact 3B budget with no logged replay on one H100. The team still needs to select one main modification and confirm that the instructor accepts the H100 evidence. [MHA proposal](PROPOSAL_MHA_KV8.md) · [AdamW proposal](PROPOSAL_ADAM.md) · [Remaining work](../MISSING_DATA.md)

## Team and common protocol

- **Team / authors** — Daniele Zu (2114393), Lorenzo Mercuri (2145783), Filippo Pierbattisti (2114213), Francesco Giammaria (2108040).
- **Primary track** — A, equal-token quality from random initialization. The historical 3B CE of **3.0081611946225166** used different training slices and serves as reference context.
- **Research question** — Does a single architecture, optimizer, loss or schedule change improve frozen next-token CE at **2,999,910,400** training targets?
- **Primary metric** — Full-vocabulary ordinary next-token CE in nats on the first **128 × 2,048** frozen targets. Candidate-minus-control ΔCE ≤ −0.010 nats with stable training is the practical improvement criterion. One seed and reuse of the public development set make winner selection exploratory.
- **Controls** — The downloaded experiments log the same prepared-corpus fingerprint, vocabulary 32,768, context 2,048, seed 1337, CUDA BF16, FlashAttention and Liger. Control selection is by family. `baseline` is the H100 PR360/NoPE control for the recent RoPE, full-softmax and cooldown experiments. `horizon_lr_control` is the separate H100 control for the LR and A3/A4 comparisons. The unscaled `ple_scale_none` is the PLE dose control. The controls have distinct checkpoint bytes.
- **Parameter inventory** — The standard architecture has **146,496,016** total, trainable and deployed parameters (87,736,320 Muon and 58,759,696 AdamW). The full-MHA arm has **155,343,376** (96,583,680 Muon and 58,759,696 AdamW), within **131,846,415–161,145,617**. Each uses zero auxiliary heads. Counting dense parameters and one static PLE row per target gives **108,748,432** and **117,595,792** active scalars, respectively. Tied embedding/head storage counts once.
- **Budget and evaluation grid** — 20 sequences × 4 microbatches × 2,048 targets = 163,840/update. Warm up 62 updates, enter cooldown after 12,817 updates and finish at 18,310. Default peaks are 0.0006 AdamW and 0.0008 Muon. PR360 switches to full vocabulary for cooldown. The validation grid uses 250 updates (40,960,000 targets) plus final.
- **Correctness and hardware** — The starter check, bundled reference verification and all **82 unit tests** passed at the code revision `cf07bb1`. The current 16 runs used one NVIDIA H100 80GB HBM3 each. Environment logs report PyTorch 2.8.0+cu128, CUDA 12.8 and FlashAttention 2.8.3.post1. Treat the observed trainer time and allocated peaks as descriptive H100 measurements. Course RTX 3090 disposition, peak reserved VRAM and all-attempt cost remain open. [Track A](../docs/TRACKS.md#a-lower-loss-at-the-same-token-budget) · [Protocol](../docs/PROTOCOL.md) · [Deliverables](../docs/DELIVERABLES.md)

## Data provenance

All 16 downloaded runs log `/vol/data/ultrafineweb_3b` with fingerprint `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`. On 2026-12-08 the full-corpus `metadata.json` and preparation logs were retrieved from both `filo-pierbatti3` and `pierbattisti-2114213`: the metadata bytes and fingerprint match. The recovered metadata pins English Ultra-FineWeb L2 to `openbmb/Ultra-FineWeb@02c85641e3d19a854be2e09139c25adaa9518063` (split `en`) and English Ultra-FineWeb-L3 QA and Multi-Style Synthetic to `openbmb/Ultra-FineWeb-L3@bc3b1ba986fcaef6871b9790a413b16267c2de0f` (split `train`). A read-only CPU audit of the selected account's live volume verified all four training shard hashes, tokenizer, validation and declared file sizes against the earlier recovery. Metadata and logs are stored under `runs/_recovery/horizon_provenance_20261208/<profile>/volume_files/data`. Dedicated filtering, document-split and exact/near-duplicate audit manifests were not found in the searched root/data/runs inventories; cache contents were not audited. The intended full curriculum begins with L2 only, switches at `1,499,955,200` targets to `75/12.5/12.5%` L2/QA/style, then at `2,099,937,280` targets to `50/25/25%`. [Preparation source](../prepare_data.py)

| Corpus and use | Recorded `data_fingerprint` | Prepared `metadata.json` file SHA256 |
|---|---|---|
| `data/ultrafineweb_3b`, local prepared copy | `4fe744660bcb81e8f1f73cfd9bb08df1dd7bcd91b21e72e599bd6847177ffc30` | `d7b59a11f3b6755bdf9fb6cd882a4614de0060583c35f30ee5528c7959a68107` (local copy) |
| `/vol/data/ultrafineweb_3b`, Modal full runs | `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3` | `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a` (prior recovery from Modal `miniple-storage`) |
| `/vol/data/pilot_32m`, observed 200-step pilots | `ab06ee4589f5f8bd15f5ecf83150a901eb2e764cce49d22c48c90927321ff8a` | `c8f581d997e837f51cfe88c8f1efb79cdd8c0e630d7614b68669652b1f9cd197` (recovered from Modal `miniple-storage`) |
| `/vol/data/horizon_lr_1500`, four measured Horizon pilots | `0adf6e6a0e8716fab8a53c9afb8223aaaf94a6a80803cd501e3df60b13917f1b` (logged and metadata recomputed) | `c6dbe422320b14fadb39766dd8af56072e0aa5806b2a2f61993da34d86de4240` (retrieved 2026-12-08) |

The [frozen reference](../baselines/validation/manifest.json) was verified directly (`PASS` via `scripts/verify_artifacts.py --checkpoints none`):

| Bundled asset | SHA256 |
|---|---|
| `baselines/validation/metadata.json` | `5d1f25d2b20cf5a19b46e688ab3bee26ada94eefbba0dd62b30aa330a7c41aae` |
| `baselines/validation/tokenizer.json` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| `baselines/validation/val_l2.bin` | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |

The previous local audit matched these packed training shard hashes across the local and downloaded Modal copies. The 2026-12-08 read-only audit independently matched them on the live `pierbattisti-2114213` volume. The original `filo-pierbatti3` workspace refused compute because it is paused; its full live shard rehash was not completed via the slower local storage stream. Its current metadata matches, and its six original Horizon training logs match the local copies byte for byte. These observations support provenance but do not prove historical shard immutability: the fingerprint hashes metadata, not shard contents. The document-level leakage audit remains open.

| Packed shard | SHA256 from local copies and live selected Modal volume |
|---|---|
| `stage1_l2.bin` | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| `decay_l2.bin` | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
| `decay_l3_qa.bin` | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
| `decay_l3_style.bin` | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |

The earlier A3 and A4 200-step pilot records report corpus fingerprint `ab06ee4589f5f8bd151f5ecf83150a901eb2e764cce49d22c48c90927321ff8a`. The `pilot_32m` files retrieved from the original profile passed the CPU dataset check. The SHA256s below are from the prior download.

| Pilot shard | SHA256 |
|---|---|
| `stage1_l2.bin` | `1e620136626d02d875eebcafada7ef775e703af86395cd2a539937102e25bd61` |
| `decay_l2.bin` | `e52bba4188de59dba46b01a48803a2b15a27a4dc3a75e389a83690889f18c646` |
| `decay_l3_qa.bin` | `18a7faf4afc656cc11374fa69b747136cb3846413550426699a7cc6a4e93d1d1` |
| `decay_l3_style.bin` | `c9c623d03e25810dd8026400c9321de44d27b4a81d919f644254929e2af226c4` |

## Families, controls and decisions

| Family | Control | Downloaded result and decision |
|---|---|---|
| [Full MHA](PROPOSAL_MHA_KV8.md) | `horizon_lr_control` | `ablation_a3_mha_kv8` CE **2.984171**, Δ **−0.023968**, Avg4 **44.687%**. Leading overall CE, with +6.04% parameters. |
| [AdamW-only peak](PROPOSAL_ADAM.md) | `horizon_lr_control` | `horizon_lr_adamw_x4` CE **2.989155**, Δ **−0.018984**, Avg4 **44.043%**. Leading exact-parameter CE. |
| [Horizon LR and Muon](PROPOSAL_HORIZON_LR.md) | `horizon_lr_control` | Joint 4× **2.994691**, Δ **−0.013448**, highest Avg4 (**44.851%**). Muon 2× **3.002951**, Δ **−0.005188**. Replayed Muon 4× **3.019188**, Δ **+0.011049**. |
| [PLE pre-norm](PROPOSAL_PLE_PRE_NORM.md) | `horizon_lr_control` | **2.998089**, Δ **−0.010050**, Avg4 **43.826%**. Clears the practical threshold narrowly. |
| [Static PLE scale](PROPOSAL_PLE_STATIC_SCALE.md) | `ple_scale_none` | √64 **2.999326**, Δ **−0.010184** at exact exposure. Replayed √640 **2.995970**, Δ **−0.013540** with extra exposure. |
| [Partial global RoPE](PROPOSAL_PARTIAL_ROPE.md) | `baseline` | H100 **3.000302**, Δ **−0.007555**, late-position Δ **−0.007828**. Exploratory. |
| [Cooldown shape](PROPOSAL-cosine-sqrt.md) | `baseline` | H100 branches from the same logged stem path. Square-root **3.006476**, Δ **−0.001381**. Cosine **3.012315**, Δ **+0.004458**. Both inconclusive. |
| [Full softmax](PROPOSAL_FULL_SOFTMAX.md) | `baseline` | H100 **3.005385**, Δ **−0.002472**. The earlier activation-checkpointed pair moved in the other direction. Both changes are inconclusive. |
| [Iso-parameter SwiGLU](PROPOSAL_SWIGLU.md) | `baseline`, `horizon_lr_control`, `ple_scale_none` | H100 **3.011842**, Δ **+0.003985** vs `baseline`, with similar small deteriorations against both other controls. Retain ReLU². |
| Local attention window | Window 256 | Window 512 configuration was added in `29504a1`; no run evidence was found. Drop from the active plan. |

## Experiment ledger

All downloaded final checkpoints represent **2,999,910,400 targets** at step **18,310**. The branches add **899,973,120** targets each after inheriting **2,099,937,280** targets from the logged baseline stem. The replayed rows show lower bounds for trained exposures and time. The 16 downloaded logs sum to **at least 30.58435 trainer GPU-hours** across observed segments, counting the common H100 stem once. This subtotal covers the downloaded trajectories and observed interrupted segments. The earlier ledger's **109.47430 GPU-hour** lower bound covered a different inventory, with overlapping runs. Reconcile by unique attempt before reporting a project total. The four historical Horizon pilots add **1.34149** observed trainer GPU-hours to their own ledger. [Cost recovery](../MISSING_DATA.md#evidence-to-retrieve)

| Run and configuration | Final CE (batch) | Perplexity | Observed new targets | Trainer GPU-h | Peak allocated GiB | Final targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [baseline](../runs/baseline/metrics.jsonl) · ReLU² / NoPE / PR360 / linear control | [3.007856965](../runs/baseline/validation_check.json) (20) | 20.243970 | 2,999,910,400 | 2.01642 | 19.30 | 422,537 |
| [horizon_lr_control](../runs/horizon_lr_control/metrics.jsonl) · selected checkpoint, AdamW 1× / Muon 1× | [3.008138970](../runs/horizon_lr_control/validation_check.json) (20) | 20.249680 | 2,999,910,400; no logged replay | 1.91754 | 19.29 | 423,242 |
| [ablation_a3_mha_kv8](../runs/ablation_a3_mha_kv8/metrics.jsonl) · Full MHA, 8 KV heads | [2.984170757](../runs/ablation_a3_mha_kv8/validation_check.json) (20) | 19.770101 | 2,999,910,400 | 2.07546 | 21.00 | 389,705 |
| [horizon_lr_adamw_x4](../runs/horizon_lr_adamw_x4/metrics.jsonl) · AdamW 4× / Muon 1× | [2.989155143](../runs/horizon_lr_adamw_x4/validation_check.json) (20) | 19.868889 | 2,999,910,400 | 2.08744 | 19.29 | 430,377 |
| [horizon_lr_x4](../runs/horizon_lr_x4/metrics.jsonl) · AdamW 4× / Muon 4× | [2.994690834](../runs/horizon_lr_x4/validation_check.json) (1) | 19.979182 | 2,999,910,400 | 1.89717 | 19.29 | 429,349 |
| [ple_scale_d_model](../runs/ple_scale_d_model/metrics.jsonl) · Static PLE ×√640 | [2.995970488](../runs/ple_scale_d_model/validation_check.json) (20) | 20.004765 | ≥3,268,608,000 | ≥2.27124 | 19.29 | 429,859 |
| [ablation_a4_ple_pre_norm](../runs/ablation_a4_ple_pre_norm/metrics.jsonl) · PLE pre-norm | [2.998088904](../runs/ablation_a4_ple_pre_norm/validation_check.json) (20) | 20.047188 | 2,999,910,400 | 2.01614 | 19.30 | 418,375 |
| [ablation_a2_ple_scale_ple_dim](../runs/ablation_a2_ple_scale_ple_dim/metrics.jsonl) · Static PLE ×8 | [2.999326475](../runs/ablation_a2_ple_scale_ple_dim/validation_check.json) (20) | 20.072013 | 2,999,910,400 | 2.18410 | 19.29 | 425,759 |
| [partial_rope50](../runs/partial_rope50/metrics.jsonl) · 50% global RoPE | [3.000301622](../runs/partial_rope50/validation_check.json) (20) | 20.091596 | 2,999,910,400 | 2.12244 | 19.30 | 425,731 |
| [ablation_a1_muon_2x](../runs/ablation_a1_muon_2x/metrics.jsonl) · AdamW 1× / Muon 2× | [3.002951153](../runs/ablation_a1_muon_2x/validation_check.json) (20) | 20.144900 | 2,999,910,400 | 1.97818 | 19.29 | 434,768 |
| [full_softmax](../runs/full_softmax/metrics.jsonl) · Full softmax throughout | [3.005384572](../runs/full_softmax/validation_check.json) (20) | 20.193981 | 2,999,910,400 | 2.08300 | 19.29 | 429,976 |
| [cooldown_sqrt](../runs/cooldown_sqrt/metrics.jsonl) · Square-root cooldown | [3.006476246](../runs/cooldown_sqrt/validation_check.json) (20) | 20.216038 | 899,973,120 | 0.64917 | 19.29 | 435,336 |
| [ple_scale_none](../runs/ple_scale_none/metrics.jsonl) · Static PLE ×1 control | [3.009510323](../runs/ple_scale_none/validation_check.json) (20) | 20.277468 | 2,999,910,400 | 2.41558 | 19.29 | 418,651 |
| [swiglu_d2048](../runs/swiglu_d2048/metrics.jsonl) · SwiGLU, width 2,048 | [3.011842333](../runs/swiglu_d2048/validation_check.json) (20) | 20.324811 | 2,999,910,400 | 2.15570 | 19.31 | 397,548 |
| [cooldown_cosine](../runs/cooldown_cosine/metrics.jsonl) · Cosine cooldown | [3.012314565](../runs/cooldown_cosine/validation_check.json) (20) | 20.334411 | 899,973,120 | 0.66176 | 19.29 | 423,204 |
| [horizon_lr_muon_x4](../runs/horizon_lr_muon_x4/metrics.jsonl) · AdamW 1× / Muon 4× | [3.019187573](../runs/horizon_lr_muon_x4/validation_check.json) (1) | 20.474651 | ≥3,119,513,600 | ≥2.05302 | 19.29 | 423,612 |

### Validation curves

The [CSV](../evaluate/output/comparison.csv) contains **16 runs across 74 scheduled step rows**. The [plot](../evaluate/output/comparison.png) shows full curves and a cooldown zoom. Trainer validation values agree with the CSV at every populated cell. The dashed line marks step **12,817** at **2.09993728 billion** tokens. The plotted x-axis measures checkpoint progress. For resumed logs, the CSV retains the last validation at each repeated step, so use the raw attempt logs for exposure and cost. The cooldown branches each contribute **23** points starting at step **13,000**. Neither branch has its own pre-cooldown observations.

| Run | Points | 13,000 | 16,000 | 18,000 | 18,250 | 18,310 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 74 | 3.156509 | 3.067666 | 3.012208 | 3.008138 | 3.007857 |
| `horizon_lr_control` | 74 | 3.158484 | 3.067741 | 3.012498 | 3.008251 | 3.008139 |
| `ablation_a3_mha_kv8` | 74 | 3.132821 | 3.044013 | 2.988559 | 2.984403 | 2.984171 |
| `horizon_lr_adamw_x4` | 74 | 3.137253 | 3.048051 | 2.993247 | 2.989366 | 2.989155 |
| `horizon_lr_x4` | 74 | 3.204918 | 3.090178 | 3.002459 | 2.995047 | 2.994691 |
| `ple_scale_d_model` | 74 | 3.142234 | 3.053879 | 2.999802 | 2.996241 | 2.995970 |
| `ablation_a4_ple_pre_norm` | 74 | 3.144392 | 3.055684 | 3.002087 | 2.998283 | 2.998089 |
| `ablation_a2_ple_scale_ple_dim` | 74 | 3.145412 | 3.057695 | 3.003438 | 2.999571 | 2.999326 |
| `partial_rope50` | 74 | 3.148858 | 3.060619 | 3.004763 | 3.000552 | 3.000302 |
| `ablation_a1_muon_2x` | 74 | 3.178444 | 3.078052 | 3.008503 | 3.003164 | 3.002951 |
| `full_softmax` | 74 | 3.157952 | 3.065894 | 3.009615 | 3.005535 | 3.005385 |
| `cooldown_sqrt` | 23 | 3.142939 | 3.042346 | 3.008610 | 3.006551 | 3.006476 |
| `ple_scale_none` | 74 | 3.157749 | 3.068414 | 3.013843 | 3.009661 | 3.009510 |
| `swiglu_d2048` | 74 | 3.160555 | 3.071008 | 3.015682 | 3.012095 | 3.011842 |
| `cooldown_cosine` | 23 | 3.159042 | 3.065084 | 3.012955 | 3.012389 | 3.012315 |
| `horizon_lr_muon_x4` | 74 | 3.236121 | 3.117296 | 3.027479 | 3.019554 | 3.019188 |

### Modal GPU benchmark / cost pilots

A prior audit recorded `gpu_bench_cost_summary.json` and the Modal `runs/gpu_bench_*/{metrics.jsonl,train.log,env.txt}` (all 5 are 200-step / `32,768,000`-token baseline pilots, `seed=1337`, `0` resumes, `data_fingerprint=ab06ee4589f5f8bd151f5ecf83150a901eb2e764cce49d22c48c90927321ff8a`; `est_3b_hours` and `est_3b_cost_usd` are projections, not measured 3B totals):

| Run name | GPU (`env.txt`) | Trainer GPU-h | Pilot wall (s) | Pilot est. cost (USD) | Peak GiB | Final tok/s | Trainer CE (step 200) | Projected 3B hours / USD | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gpu_bench_l4` | NVIDIA L4 | 0.41959 | 1628.1 | 0.400 | 19.25 | 37,922.13 | 5.653126388788223 | 20.37 h / \$18.01 | `ok` (systems pilot) |
| `gpu_bench_a10` | NVIDIA A10 | 0.28339 | 1045.9 | 0.344 | 19.25 | 58,839.97 | 5.65328922867775 | 13.11 h / \$15.52 | `ok` (systems pilot) |
| `gpu_bench_l40s` | NVIDIA L40S | 0.27114 | 1219.8 | 0.689 | 19.25 | 151,331.15 | 5.652790457010269 | 5.16 h / \$10.49 | `ok` (systems pilot) |
| `gpu_bench_a100_40gb` | NVIDIA A100-SXM4-40GB | 0.26672 | 988.5 | 0.600 | 19.25 | 188,144.55 | 5.652316227555275 | 4.17 h / \$9.10 | `ok` (systems pilot) |
| `gpu_bench_h100` | NVIDIA H100 80GB HBM3 | 0.16336 | 612.7 | 0.687 | 19.30 | 419,974.01 | 5.652482241392136 | 1.88 h / \$7.57 | `ok` (systems pilot) |

## Zero-shot comparison

Scores are percentages. `Avg4` is the unweighted mean of the four protocol headline metrics. The linked local files preserve both raw and normalized accuracy, task revisions, example counts and standard errors. Benchmarks are zero-shot and unlimited with zero truncated requests. The historical 3B reference has **44.641%** Avg4. [Historical suite](../baselines/3b/evaluation.json)

| Run | HellaSwag `acc_norm` | PIQA `acc` | ARC-Easy `acc` | ARC-Challenge `acc_norm` | Avg4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [baseline](../runs/baseline/evaluation.json) | 33.091 | 64.581 | 52.988 | 26.109 | 44.192 |
| [horizon_lr_control](../runs/horizon_lr_control/evaluation.json) · 2026-12-08 | 33.091 | 64.200 | 54.545 | 26.365 | 44.550 |
| [ablation_a3_mha_kv8](../runs/ablation_a3_mha_kv8/evaluation.json) | 33.489 | 64.091 | 54.545 | 26.621 | 44.687 |
| [horizon_lr_adamw_x4](../runs/horizon_lr_adamw_x4/evaluation.json) | 33.380 | 64.037 | 52.988 | 25.768 | 44.043 |
| [horizon_lr_x4](../runs/horizon_lr_x4/evaluation.json) | 33.280 | 64.581 | 55.177 | 26.365 | 44.851 |
| [ple_scale_d_model](../runs/ple_scale_d_model/evaluation.json) | 33.469 | 63.711 | 53.872 | 25.853 | 44.226 |
| [ablation_a4_ple_pre_norm](../runs/ablation_a4_ple_pre_norm/evaluation.json) | 33.509 | 63.003 | 53.451 | 25.341 | 43.826 |
| [ablation_a2_ple_scale_ple_dim](../runs/ablation_a2_ple_scale_ple_dim/evaluation.json) | 33.161 | 64.581 | 53.577 | 25.597 | 44.229 |
| [partial_rope50](../runs/partial_rope50/evaluation.json) | 33.041 | 63.493 | 52.441 | 25.853 | 43.707 |
| [ablation_a1_muon_2x](../runs/ablation_a1_muon_2x/evaluation.json) | 32.713 | 63.656 | 54.798 | 24.573 | 43.935 |
| [full_softmax](../runs/full_softmax/evaluation.json) | 33.001 | 63.874 | 53.493 | 25.427 | 43.949 |
| [cooldown_sqrt](../runs/cooldown_sqrt/evaluation.json) | 32.962 | 64.472 | 52.988 | 26.451 | 44.218 |
| [ple_scale_none](../runs/ple_scale_none/evaluation.json) | 33.240 | 63.928 | 54.377 | 26.109 | 44.414 |
| [swiglu_d2048](../runs/swiglu_d2048/evaluation.json) | 32.762 | 64.363 | 53.451 | 25.512 | 44.022 |
| [cooldown_cosine](../runs/cooldown_cosine/evaluation.json) | 32.693 | 63.983 | 53.072 | 26.536 | 44.071 |
| [horizon_lr_muon_x4](../runs/horizon_lr_muon_x4/evaluation.json) | 33.031 | 63.439 | 54.040 | 26.451 | 44.240 |

## Final artifacts and reproduction

### Checkpoint and run index

The SHA256 of each downloaded `final_l3_mix.pt` matches its frozen validation and position-bucket reports. The benchmark JSONs identify the same checkpoint paths and update numbers. The local names below identify the CSV columns and artifact directories.

| Local run | Run directory in evaluator | Final checkpoint SHA256 |
| --- | --- | --- |
| [baseline](../runs/baseline/env.txt) | `/vol/runs/track_a_control_h100` | `52d3d14cfed8684114f3de392d9b0c0a594befa73232dab52cefd375592275a0` |
| [horizon_lr_control](../runs/horizon_lr_control/env.txt) | `modal_runs/horizon_lr_control` | `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1` |
| [ablation_a3_mha_kv8](../runs/ablation_a3_mha_kv8/env.txt) | `/vol/runs/ablation_a3_mha_kv8` | `fba59f92b2b7253afd2bcf75457b4c601aba77eef56b52713e62800279fc7563` |
| [horizon_lr_adamw_x4](../runs/horizon_lr_adamw_x4/env.txt) | `/vol/runs/horizon_lr_adamw_x4` | `c223849c0d1862b7b9d4e6b0ba1e15b64e1a4482c8c1ba0d9141497bed6ab793` |
| [horizon_lr_x4](../runs/horizon_lr_x4/env.txt) | `modal_runs/horizon_lr_x4` | `5e2323910cbc83694f291af96f5ab4cefe6995f0ff7d6ba7be67860167ab42e4` |
| [ple_scale_d_model](../runs/ple_scale_d_model/env.txt) | `/vol/runs/track_a_ple_scale_d_model` | `e35290cb00ab0bc3bf92813091ebd143d74a0f7ad424a880777c92c82c9369a5` |
| [ablation_a4_ple_pre_norm](../runs/ablation_a4_ple_pre_norm/env.txt) | `/vol/runs/ablation_a4_ple_pre_norm` | `60e00ccc0c44de0cb8778d39d8ca55631fc008dcfe3bd0b081435bbde0c78572` |
| [ablation_a2_ple_scale_ple_dim](../runs/ablation_a2_ple_scale_ple_dim/env.txt) | `/vol/runs/ablation_a2_ple_scale_ple_dim` | `cd78cd950536356e6bd4b0a770f175416d4b7be9fca7a36ea968ea0db8200db9` |
| [partial_rope50](../runs/partial_rope50/env.txt) | `/vol/runs/track_a_partial_rope50_h100_retry1` | `25e4361ba25e450cee7ac0e3515f45b1a7048261f726e4e5364c904dfbd9186d` |
| [ablation_a1_muon_2x](../runs/ablation_a1_muon_2x/env.txt) | `/vol/runs/ablation_a1_muon_2x` | `79aaaf4d0718242bedf0da5ae792ff3ca650e45a0afdcddacad02ef432eda73d` |
| [full_softmax](../runs/full_softmax/env.txt) | `/vol/runs/track_a_full_softmax_h100` | `999010fbbb51f3b3cfe4c9b38ac16fcff4a8fbbf562d2fdcb16faa257d68030a` |
| [cooldown_sqrt](../runs/cooldown_sqrt/env.txt) | `/vol/runs/track_a_control_h100_sqrt` | `dfd6d72929cb107944daee99b9e30efb4f179b85332c95de5c1069e0b7b53e4a` |
| [ple_scale_none](../runs/ple_scale_none/env.txt) | `/vol/runs/track_a_ple_scale_none` | `f5c36abad36cb0d80077621b4fa1f757c19b524b2ed8833aafcdbffb07ed18e2` |
| [swiglu_d2048](../runs/swiglu_d2048/env.txt) | `/vol/runs/track_a_swiglu_d2048_h100` | `d5734dd146cdd93209e0c4a8e01dd09e7a80dd4b93f0fe27041be4dbf5d34574` |
| [cooldown_cosine](../runs/cooldown_cosine/env.txt) | `/vol/runs/track_a_control_h100_cosine` | `c74a1c348410ef38115a51b91ef3d738f2ad73089b993944daae840bcb4c4732` |
| [horizon_lr_muon_x4](../runs/horizon_lr_muon_x4/env.txt) | `modal_runs/horizon_lr_muon_x4` | `466a99af7024cfa1e74ec83493ff7c2f4a62f656d64704f74471973bee33ed74` |

### Standalone Horizon control recheck

The current Horizon control downloaded from `pierbattisti-2114213` on 2026-12-08 has **3.008138969540596** CE at batch 20, agreeing with the archived batch-20 recheck. Its checkpoint SHA256 was independently verified as `743bb1e8f373120185ec2c61ab60e7eb501ee18ef1e14231f181fb9b01c153b1`. The earlier batch-1 report recorded **3.0081390477716923**. The current batch-20 position diagnostic reports **2.977950388** CE at positions 256–2047. The result uses the same checkpoint SHA256, frozen asset hashes, CUDA BF16, FlashAttention and Liger loss for the CE scorer. The new full benchmark Avg4 is **44.550469%**, versus the previously recorded **44.485%**; these are separate evaluation observations of the indexed checkpoint. [Recovered job evidence and remaining training-lineage gap](PROPOSAL_HORIZON_LR.md#selected-control-provenance--recovery-on-2026-12-08).

```bash
git show cf07bb1^:evaluate/recheck/horizon_lr_control_bs20_validation.json
git show cf07bb1^:evaluate/recheck/horizon_lr_control_bs20_position.json
```

The earlier batch-1 standalone and the batch-20 recheck differ by approximately **0.000000078** nats. The tables now use the current local batch-20 report. Headline CE differences are unchanged at the reported precision.

### Reproduce a selected result

Run the following on an allocated Linux evaluator with the logged CUDA/BF16 environment. Use the clean training patch and command recovered for the selected run in the final submission. Choose its identifier for `run` and pair it with `horizon_lr_control`.

```bash
run=ablation_a3_mha_kv8  # use horizon_lr_adamw_x4 for the alternative
checkpoint="runs/$run/final_l3_mix.pt"
mkdir -p evaluate/recheck
sha256sum "$checkpoint"
python scripts/evaluate_loss.py --checkpoint "$checkpoint" --data-dir baselines/validation \
  --device cuda --dtype bf16 --batch-size 20 --out "evaluate/recheck/${run}_validation.json"
python evaluate/position_bucket_ce.py --checkpoint "$checkpoint" --data-dir baselines/validation \
  --device cuda --dtype bf16 --batch-size 20 --out "evaluate/recheck/${run}_position.json"
python scripts/evaluate.py --checkpoint "$checkpoint" --data-dir baselines/validation \
  --batch-size 8 --out "evaluate/recheck/${run}_benchmarks.json"
python scripts/generate.py --checkpoint "$checkpoint" --data-dir baselines/validation \
  --prompt 'The reason for the experiment was' --temperature 0 --max-new-tokens 64 --seed 1337
```

The nine family proposals retain historical experiments, including L4 results, older local runs, bounded pilots and known failures. The superseded plans and missing evidence for those experiments are in [MISSING_DATA.md](../MISSING_DATA.md). The earlier [team audit](../TODO_REPORT.md) provides historical context.
