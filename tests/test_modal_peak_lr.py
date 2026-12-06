"""Exercise the Modal launch commands locally without credentials, a GPU, or data."""

import importlib.util
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


LAUNCHER = Path(__file__).resolve().parents[1] / "modal_run.py"


def modal_stub():
    sdk = MagicMock()
    app = sdk.App.return_value
    app.registered_functions = {}

    def local_function(fn):
        fn.remote = fn
        app.registered_functions[fn.__name__] = fn
        return fn

    app.function.return_value = local_function
    app.local_entrypoint.return_value = lambda fn: fn
    return sdk


def value(argv, flag):
    return argv[argv.index(flag) + 1]


class ModalPeakLearningRateTests(unittest.TestCase):
    def test_matched_pilot_commands_through_modal_entrypoint(self):
        spec = importlib.util.spec_from_file_location("modal_peak_lr_test_launcher", LAUNCHER)
        launcher = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modal=modal_stub()):
            spec.loader.exec_module(launcher)

        with (tempfile.TemporaryDirectory() as mount,
              patch.object(launcher, "VOL_MOUNT", mount),
              patch.object(launcher, "_run_and_tee") as execute,
              patch.object(launcher.subprocess, "check_output", return_value="mock hardware")):
            for options, subdir, stage, decay in (
                ({}, "ultrafineweb_3b", 2_100_000_000, 900_000_000),
                ({"pilot": True}, "pilot_32m", 24_576_000, 8_192_000),
            ):
                launcher.main(action="prepare", **options)
                prepare = execute.call_args_list[0].args[0]
                self.assertEqual(Path(value(prepare, "--out-dir")).name, subdir)
                self.assertEqual(int(value(prepare, "--stage1-tokens")), stage)
                self.assertEqual(int(value(prepare, "--decay-tokens")), decay)
                execute.reset_mock()

            launcher.main(action="prepare", horizon_lr_pilot=True)
            prepare, validate = [call.args[0] for call in execute.call_args_list]
            self.assertIn("prepare_data.py", prepare)
            data_dir = Path(value(prepare, "--out-dir"))
            self.assertNotIn(data_dir.name, ("pilot_32m", "ultrafineweb_3b"))
            self.assertIn("--validate-data-only", validate)
            self.assertEqual(value(validate, "--data-dir"), str(data_dir))
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "metadata.json").touch()

            launcher.main(action="train", run_name="control", horizon_lr_pilot=True)
            control = execute.call_args.args[0]
            for flag, tokens in (("--stage1-tokens", 163_840_000), ("--decay-tokens", 81_920_000),
                                 ("--mix-start-tokens", 116_981_760)):
                self.assertEqual(int(value(prepare, flag)), tokens)
                self.assertEqual(int(value(control, flag)), tokens)
            self.assertEqual(value(control, "--data-dir"), str(data_dir))
            self.assertEqual(int(value(control, "--warmup-tokens")), 10_000_000)
            self.assertEqual(Path(value(control, "--out-dir")), Path(mount) / "runs" / "control")
            self.assertEqual(float(value(control, "--lr")), 6e-4)
            self.assertEqual(float(value(control, "--muon-lr")), 8e-4)
            for run, peaks in (("joint", {"lr": 1.5e-3, "muon_lr": 2e-3}),
                               ("muon_only", {"muon_lr": 2e-3})):
                with self.subTest(run=run):
                    launcher.main(action="train", run_name=run, horizon_lr_pilot=True, **peaks)
                    scaled = execute.call_args.args[0]
                    expected = control.copy()
                    expected[expected.index("--out-dir") + 1] = str(Path(mount) / "runs" / run)
                    for name, rate in peaks.items():
                        flag = "--" + name.replace("_", "-")
                        self.assertEqual(float(value(scaled, flag)), rate)
                        expected[expected.index(flag) + 1] = value(scaled, flag)
                    self.assertEqual(scaled, expected)

    def test_adamw_x4_changes_only_adamw_peak_and_run_directory(self):
        sdk = modal_stub()
        for flags, run in (
            ([], "horizon_lr_adamw_x4"),
            (["--horizon-lr-pilot"], "pilot_1500_horizon_lr_adamw_x4"),
            (["--pilot"], "pilot_200_horizon_lr_adamw_x4"),
        ):
            with self.subTest(flags=flags), patch.dict(sys.modules, modal=sdk):
                def dispatch(*args):
                    with patch.object(sys, "argv", [str(LAUNCHER), *flags, *args]):
                        runpy.run_path(str(LAUNCHER), run_name="__main__")
                    return sdk.Function.from_name.return_value.spawn.call_args.kwargs

                control = dispatch("--action", "train")
                candidate = dispatch("--action", "train", "--adamw-x4")
                self.assertEqual(candidate, {**control, "lr": 2.4e-3, "run_name": run})
                self.assertEqual(candidate["muon_lr"], 8e-4)
                self.assertEqual(dispatch("--action", "eval", "--adamw-x4")["run_name"], run)
                custom = dispatch("--adamw-x4", "--run-name", "retry", "--resume", "latest")
                self.assertEqual((custom["run_name"], custom["resume"]), ("retry", "latest"))
                for flag, rate in (("--lr", "0.0006"), ("--muon-lr", "0.0032")):
                    with self.assertRaisesRegex(ValueError, "--adamw-x4 requires"):
                        dispatch("--adamw-x4", flag, rate)

    def test_standalone_cli_forwards_pilot_and_peaks(self):
        for action in ("prepare", "train"):
            sdk = modal_stub()
            argv = [str(LAUNCHER), "--action", action, "--horizon-lr-pilot"]
            if action == "train":
                argv += ["--lr", "1.5e-3", "--muon-lr", "2e-3"]
            with self.subTest(action=action), patch.dict(sys.modules, modal=sdk), patch.object(sys, "argv", argv):
                runpy.run_path(str(LAUNCHER), run_name="__main__")
                self.assertEqual(sdk.Function.from_name.call_args.args[-1],
                                 "train_on_l4" if action == "train" else "prepare_data_cpu")
                deployed = sdk.Function.from_name.return_value
                deployed.spawn.assert_called_once()
                kwargs = deployed.spawn.call_args.kwargs
                self.assertIs(kwargs["horizon_lr_pilot"], True)
                if action == "train":
                    self.assertEqual((kwargs["lr"], kwargs["muon_lr"]), (1.5e-3, 2e-3))

    def test_gpu_benchmark_summary_and_cli_wiring(self):
        import json

        spec = importlib.util.spec_from_file_location("modal_gpu_bench_test_launcher", LAUNCHER)
        launcher = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modal=modal_stub()):
            spec.loader.exec_module(launcher)

        with tempfile.TemporaryDirectory() as tmp:
            metrics = Path(tmp) / "metrics.jsonl"
            records = []
            for step in range(10, 151, 10):
                tps = 100_000.0 if step not in {60, 110} else 90_000.0
                records.append({
                    "event": "train", "step": step, "tokens_per_second": tps,
                    "candidate_min": 10240, "candidate_max": 10240,
                })
            for step in range(160, 201, 10):
                tps = 80_000.0 if step != 160 else 50_000.0
                records.append({
                    "event": "train", "step": step, "tokens_per_second": tps,
                    "candidate_min": 32768, "candidate_max": 32768,
                })
            metrics.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            row = launcher._summarize_pilot_cost(metrics, "L40S", wall_seconds=450.0)
            self.assertEqual(row["gpu"], "L40S")
            self.assertEqual(row["stage1_tok_s"], 100_000.0)
            self.assertEqual(row["stage2_tok_s"], 80_000.0)
            self.assertGreater(row["est_3b_hours"], 8.0)
            self.assertGreater(row["est_3b_cost_usd"], 15.0)

        sdk = modal_stub()
        argv = [str(LAUNCHER), "--action", "bench-gpus", "--run-name", "gpu_bench", "--gpus", "L4,L40S,H100"]
        with patch.dict(sys.modules, modal=sdk), patch.object(sys, "argv", argv):
            runpy.run_path(str(LAUNCHER), run_name="__main__")
            self.assertEqual(sdk.Function.from_name.call_args.args[-1], "benchmark_gpus_seq")
            kwargs = sdk.Function.from_name.return_value.spawn.call_args.kwargs
            self.assertEqual(kwargs["run_prefix"], "gpu_bench")
            self.assertEqual(kwargs["gpus"], ["L4", "L40S", "H100"])

    def test_decay_shape_and_sampled_softmax_forwarding(self):
        spec = importlib.util.spec_from_file_location("modal_decay_softmax_test_launcher", LAUNCHER)
        launcher = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modal=modal_stub()):
            spec.loader.exec_module(launcher)

        with (tempfile.TemporaryDirectory() as mount,
              patch.object(launcher, "VOL_MOUNT", mount),
              patch.object(launcher, "_run_and_tee") as execute,
              patch.object(launcher.subprocess, "check_output", return_value="mock hardware")):
            data_dir = Path(mount) / "data" / "ultrafineweb_3b"
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "metadata.json").touch()

            launcher.main(action="train", run_name="default_run")
            default_cmd = execute.call_args.args[0]
            self.assertEqual(value(default_cmd, "--decay-shape"), "linear")
            self.assertEqual(value(default_cmd, "--sampled-softmax"), "pr360")

            for shape, softmax in (("cosine", "pr360"), ("sqrt", "pr360"), ("linear", "off")):
                execute.reset_mock()
                launcher.main(
                    action="train",
                    run_name=f"run_{shape}_{softmax}",
                    decay_shape=shape,
                    sampled_softmax=softmax,
                )
                cmd = execute.call_args.args[0]
                self.assertEqual(value(cmd, "--decay-shape"), shape)
                self.assertEqual(value(cmd, "--sampled-softmax"), softmax)

            with self.assertRaisesRegex(ValueError, "Invalid --decay-shape"):
                launcher.main(action="train", run_name="bad_shape", decay_shape="exponential")
            with self.assertRaisesRegex(ValueError, "Invalid --sampled-softmax"):
                launcher.main(action="train", run_name="bad_softmax", sampled_softmax="invalid")

        sdk = modal_stub()
        argv = [
            str(LAUNCHER),
            "--action", "train",
            "--run-name", "cli_test",
            "--decay-shape", "sqrt",
            "--sampled-softmax", "off",
        ]
        with patch.dict(sys.modules, modal=sdk), patch.object(sys, "argv", argv):
            runpy.run_path(str(LAUNCHER), run_name="__main__")
            kwargs = sdk.Function.from_name.return_value.spawn.call_args.kwargs
            self.assertEqual(kwargs["decay_shape"], "sqrt")
            self.assertEqual(kwargs["sampled_softmax"], "off")
