## Modal follow-up with 4× AdamW and baseline Muon

The matched full-budget control finished at 3.008139 CE, Muon-only 4× at 3.019188, and joint 4× at 2.994691. Raising the AdamW peak helped at the higher Muon peak. This arm tests whether the benefit persists at the baseline Muon peak. [Measured curves](../evaluate/output/comparison.csv)

| Candidate run | AdamW / Muon peak | Seed | Planned targets | GPU-hours used | Result |
|---|---|---:|---:|---:|---|
| `pilot_1500_horizon_lr_adamw_x4` | 0.0024 / 0.0008 | 1337 | 245,760,000 | 0 | Planned |
| `horizon_lr_adamw_x4` | 0.0024 / 0.0008 | 1337 | 2,999,910,400 | 0 | Planned |

Run from the repository root in the configured Modal environment. The launcher defaults to one H100, matching the recorded Horizon control. Complete each command before starting the next. CPU preparation verifies or creates the shared pilot corpus. Run the control command only if a matched 1,500-step control on those bytes is still needed.

```bash
modal run modal_run.py --action prepare --horizon-lr-pilot
modal run --detach modal_run.py --action train --horizon-lr-pilot --run-name horizon_lr_pilot_control
modal run --detach modal_run.py --action train --horizon-lr-pilot --adamw-x4
```

Compare frozen CE at update 1,500 after cooldown. Advance a stable candidate that beats the matched pilot control. For the full run, reuse the control's prepared corpus on `miniple-storage` (recorded data fingerprint `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`). The 0.010-nat improvement criterion gives a target of 2.998139 against the control, or 2.984691 against the joint 4× run. Use the unrounded differences for the decision.

```bash
modal run modal_run.py --action prepare
modal run --detach modal_run.py --action train --adamw-x4
modal run --detach modal_run.py --action eval --adamw-x4
```

The full evaluation writes frozen validation CE, position-bucket CE and the four benchmarks under `/vol/runs/horizon_lr_adamw_x4/`. To continue an interrupted training run from its saved checkpoint, repeat its train command with `--resume latest`. Record the trainer and launch diff against `0f215f6b4d4cd22d2bf6f23e5b13ac58e9d94de1`, final checkpoint SHA256, observed GPU-hours and any replayed updates with the result.