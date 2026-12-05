"""CPU checks for PLE pre-normalization and its training diagnostics."""

from dataclasses import asdict
import importlib.util
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from test_modal_peak_lr import LAUNCHER, modal_stub
from train import MemmapTokenLoader, evaluate, parse_args, validate_resume_model_config


def tiny_config(pre_norm: bool) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=64, max_seq_len=24, n_layers=2, d_model=64, d_ff=128,
        n_heads=4, n_kv_heads=2, head_dim=16, local_window=8, attention_pattern="GL",
        ple_dim=8, attn_backend="sdpa", loss_backend="chunked", ple_pre_norm=pre_norm,
    )


class PLEPreNormTests(unittest.TestCase):
    def test_config_and_legacy_checkpoint(self):
        for invalid in (1, "true"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "ple_pre_norm"):
                MiniPLEConfig(ple_pre_norm=invalid).validate()

        model = MiniPLE(tiny_config(False))
        legacy = asdict(model.cfg)
        legacy.pop("ple_pre_norm")
        restored = MiniPLE(MiniPLEConfig.from_checkpoint(legacy))
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertFalse(restored.cfg.ple_pre_norm)
        injection = restored.blocks[0].ple
        x = torch.randn(1, 24, model.cfg.d_model)
        ple = torch.randn(1, 24, model.cfg.ple_dim)
        expected = injection.out_norm(injection.out_proj(
            F.gelu(injection.gate(x), approximate="tanh") * injection.ple_norm(ple)
        ))
        torch.testing.assert_close(injection(x, ple), expected, atol=0, rtol=0)

    def test_exact_parameter_count_and_optimizer_groups(self):
        model = MiniPLE(MiniPLEConfig(ple_pre_norm=True, attn_backend="sdpa", loss_backend="chunked"))
        optimizer = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        self.assertEqual(model.num_parameters(), 146_496_016)
        muon, adamw = optimizer.param_groups
        self.assertEqual(sum(p.numel() for p in muon["params"]), 87_736_320)
        self.assertEqual(sum(p.numel() for p in adamw["params"]), 58_759_696)
        self.assertEqual(adamw["weight_decay"], 0.0)
        norm_names = {f"blocks.{i}.ple.x_norm.weight" for i in range(model.cfg.n_layers)}
        self.assertLessEqual(norm_names, set(adamw["param_names"]))
        self.assertTrue(norm_names.isdisjoint(muon["param_names"]))
        for block in model.blocks:
            self.assertAlmostEqual(block.ple.out_proj.weight.detach().std().item(), 0.02, places=3)

    @torch.no_grad()
    def test_init_residual_noise_and_gate_scale(self):
        # Use the production widths, with paired initial weights for the two injections.
        from model import PLEInjection

        torch.manual_seed(1337)
        baseline = PLEInjection(MiniPLEConfig())
        baseline.apply(MiniPLE._init_weights)
        pre_norm = PLEInjection(MiniPLEConfig(ple_pre_norm=True))
        pre_norm.gate.load_state_dict(baseline.gate.state_dict())
        pre_norm.out_proj.load_state_dict(baseline.out_proj.state_dict())
        x = 2.45 * torch.randn(4, 32, 640)
        ple = torch.randn(4, 32, 64)
        self.assertGreater((baseline(x, ple).var() / pre_norm(x, ple).var()).item(), 100.0)
        gate = F.gelu(pre_norm.gate(pre_norm.x_norm(x)), approximate="tanh")
        scaled_gate = F.gelu(pre_norm.gate(pre_norm.x_norm(20 * x)), approximate="tanh")
        gate_rms = gate.square().mean().sqrt()
        self.assertGreater(gate_rms.item(), 0.1)
        self.assertLess(gate_rms.item(), 2.5)
        torch.testing.assert_close(gate_rms, scaled_gate.square().mean().sqrt())

    def test_causality_and_nonzero_step0_gradients(self):
        torch.manual_seed(1337)
        model = MiniPLE(tiny_config(True)).eval()
        tokens = torch.randint(0, model.cfg.vocab_size, (1, 25))
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        changed = inputs.clone()
        changed[:, 12:] = (changed[:, 12:] + 1) % model.cfg.vocab_size
        with torch.no_grad():
            logits = model(inputs, return_logits=True)["logits"]
            changed_logits = model(changed, return_logits=True)["logits"]
        torch.testing.assert_close(logits[:, :12], changed_logits[:, :12], atol=1e-6, rtol=0)
        self.assertFalse(torch.allclose(logits[:, 12:], changed_logits[:, 12:]))

        model.train()
        model(inputs, targets).backward()
        expected = {"ple_embedding.weight", "ple_context_proj.weight"}
        expected.update(f"blocks.{i}.ple.{name}.weight" for i in range(len(model.blocks))
                        for name in ("x_norm", "gate", "out_proj"))
        for name in sorted(expected):
            with self.subTest(parameter=name):
                grad = model.get_parameter(name).grad
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().max().item(), 0.0)

    def test_eager_validation_diagnostics_preserve_ce_and_state(self):
        torch.manual_seed(1337)
        model = MiniPLE(tiny_config(True))
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "val.bin"
            np.arange(64, dtype=np.uint16).tofile(path)
            loader = MemmapTokenLoader(path, batch_size=1, seq_len=24, device=device, seed=1337)
            loader.next_batch()
            loader_state = loader.state_dict()
            rng_state = torch.get_rng_state()
            expected = evaluate(model, loader, 2, device, torch.float32)
            diagnostics = {}
            observed = evaluate(model, loader, 2, device, torch.float32, ple_diagnostics=diagnostics)
        self.assertEqual(observed, expected)
        self.assertEqual(loader.state_dict(), loader_state)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
        self.assertTrue(model.training)
        self.assertEqual(len(diagnostics["ple_gate_rms_by_layer"]), len(model.blocks))
        self.assertTrue(all(0 < rms < 2.5 for rms in diagnostics["ple_gate_rms_by_layer"]))
        for block, rms in zip(model.blocks, diagnostics["ple_out_proj_rms_by_layer"], strict=True):
            self.assertAlmostEqual(rms, block.ple.out_proj.weight.detach().square().mean().sqrt().item())

    def test_cli_and_resume_guard(self):
        argv = ["train.py", "--data-dir", "unused"]
        for flag, enabled in (([], False), (["--ple-pre-norm"], True), (["--no-ple-pre-norm"], False)):
            with self.subTest(flag=flag), patch.object(sys, "argv", [*argv, *flag]):
                self.assertIs(parse_args().ple_pre_norm, enabled)
        with patch.object(sys, "argv", [*argv, "--eval-at-start"]):
            self.assertTrue(parse_args().eval_at_start)
        cfg = MiniPLEConfig(ple_pre_norm=True)
        args = dict(vocab_size=cfg.vocab_size, seq_len=cfg.max_seq_len, local_window=cfg.local_window,
                    ffn_type=cfg.ffn_type, d_ff=cfg.d_ff)
        validate_resume_model_config(cfg, **args, ple_pre_norm=True)
        validate_resume_model_config(MiniPLEConfig(), **args)
        with self.assertRaisesRegex(ValueError, "ple_pre_norm mismatch"):
            validate_resume_model_config(cfg, **args)
        with self.assertRaisesRegex(ValueError, "ple_pre_norm mismatch"):
            validate_resume_model_config(MiniPLEConfig(), **args, ple_pre_norm=True)

    def test_modal_train_wiring(self):
        spec = importlib.util.spec_from_file_location("modal_ple_pre_norm_test_launcher", LAUNCHER)
        launcher = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modal=modal_stub()):
            spec.loader.exec_module(launcher)

        with (tempfile.TemporaryDirectory() as mount,
              patch.object(launcher, "VOL_MOUNT", mount),
              patch.object(launcher, "_run_and_tee") as execute,
              patch.object(launcher.subprocess, "check_output", return_value="mock hardware")):
            for subdir in ("ultrafineweb_3b", "pilot_32m"):
                data_dir = Path(mount) / "data" / subdir
                data_dir.mkdir(parents=True)
                (data_dir / "metadata.json").touch()
            for pre_norm, pilot in ((False, False), (False, True), (True, False), (True, True)):
                with self.subTest(pre_norm=pre_norm, pilot=pilot):
                    launcher.main(action="train", run_name="test", ple_pre_norm=pre_norm, pilot=pilot)
                    cli = execute.call_args.args[0]
                    self.assertEqual("--ple-pre-norm" in cli, pre_norm)
                    self.assertEqual("--no-ple-pre-norm" in cli, not pre_norm)
                    self.assertEqual("--eval-at-start" in cli, pre_norm and pilot)

        sdk = modal_stub()
        with (patch.dict(sys.modules, modal=sdk),
              patch.object(sys, "argv", [str(LAUNCHER), "--action", "train", "--ple-pre-norm"])):
            runpy.run_path(str(LAUNCHER), run_name="__main__")
        self.assertTrue(sdk.Function.from_name.return_value.spawn.call_args.kwargs["ple_pre_norm"])
