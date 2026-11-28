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
