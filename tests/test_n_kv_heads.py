"""CPU checks for GQA and full multi-head attention configurations."""

from dataclasses import asdict
import importlib.util
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
from test_modal_peak_lr import LAUNCHER, modal_stub, value
from train import parse_args, validate_resume_model_config


class KVHeadsTests(unittest.TestCase):
    def test_config_validation(self):
        for heads in (1, 2, 4, 8):
            with self.subTest(heads=heads):
                MiniPLEConfig(n_kv_heads=heads).validate()
        for heads in (0, -1, 3, 5, 16):
            with self.subTest(heads=heads), self.assertRaisesRegex(ValueError, "n_kv_heads"):
                MiniPLEConfig(n_kv_heads=heads).validate()

    def test_exact_parameter_count_and_muon_buckets(self):
        for heads, params, muon_params, buckets in (
            (2, 146_496_016, 87_736_320, 8),
            (8, 155_343_376, 96_583_680, 7),
        ):
            with self.subTest(heads=heads):
                model = MiniPLE(MiniPLEConfig(n_kv_heads=heads, attn_backend="sdpa", loss_backend="chunked"))
                optimizer = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
                self.assertEqual(model.num_parameters(), params)
                self.assertEqual(
                    {group["kind"]: sum(p.numel() for p in group["params"]) for group in optimizer.param_groups},
                    {"muon": muon_params, "adamw": 58_759_696},
                )
                self.assertEqual(len(optimizer._buckets), buckets)
                del optimizer, model

    def test_mha_causality_gradients_and_checkpoint_round_trip(self):
        torch.manual_seed(1337)
        cfg = MiniPLEConfig(
            vocab_size=64, max_seq_len=24, n_layers=2, d_model=64, d_ff=128,
            n_heads=4, n_kv_heads=4, head_dim=16, local_window=8, attention_pattern="GL",
            ple_dim=8, attn_backend="sdpa", loss_backend="chunked",
        )
        model = MiniPLE(cfg).eval()
        # Exercise the attention branches, whose output projections start at zero.
        for block in model.blocks:
            torch.nn.init.normal_(block.attn.out_proj.weight, std=0.05)
        tokens = torch.randint(0, cfg.vocab_size, (1, 25))
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        cutoff = 12
        changed = inputs.clone()
        changed[:, cutoff:] = (changed[:, cutoff:] + 1) % cfg.vocab_size

        restored = MiniPLE(MiniPLEConfig.from_checkpoint(asdict(cfg))).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(restored.cfg.n_kv_heads, 4)
        with torch.no_grad():
            logits = model(inputs, return_logits=True)["logits"]
            changed_logits = model(changed, return_logits=True)["logits"]
            restored_logits = restored(inputs, return_logits=True)["logits"]
        torch.testing.assert_close(logits[:, :cutoff], changed_logits[:, :cutoff], atol=1e-6, rtol=0)
        self.assertFalse(torch.allclose(logits[:, cutoff:], changed_logits[:, cutoff:]))
        torch.testing.assert_close(restored_logits, logits, atol=0, rtol=0)

        loss = model.train()(inputs, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for block in model.blocks:
            for parameter in (block.attn.qkv_proj.weight, block.attn.sink_logits):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_cli_and_resume_guard(self):
        argv = ["train.py", "--data-dir", "unused"]
        with patch.object(sys, "argv", argv):
            self.assertEqual(parse_args().n_kv_heads, 2)
        with patch.object(sys, "argv", [*argv, "--n-kv-heads", "8"]):
            self.assertEqual(parse_args().n_kv_heads, 8)

        baseline = asdict(MiniPLEConfig())
        baseline.pop("n_kv_heads")
        legacy = MiniPLEConfig.from_checkpoint(baseline)
        self.assertEqual(legacy.n_kv_heads, 2)
        args = dict(vocab_size=legacy.vocab_size, seq_len=legacy.max_seq_len, local_window=legacy.local_window,
                    ffn_type=legacy.ffn_type, d_ff=legacy.d_ff)
        validate_resume_model_config(legacy, **args)
        mha = MiniPLEConfig(n_kv_heads=8)
        validate_resume_model_config(mha, **args, n_kv_heads=8)
        with self.assertRaisesRegex(ValueError, "n_kv_heads mismatch"):
            validate_resume_model_config(mha, **args)
        with self.assertRaisesRegex(ValueError, "n_kv_heads mismatch"):
            validate_resume_model_config(legacy, **args, n_kv_heads=8)

    def test_modal_train_wiring(self):
        spec = importlib.util.spec_from_file_location("modal_kv_heads_test_launcher", LAUNCHER)
        launcher = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modal=modal_stub()):
            spec.loader.exec_module(launcher)

        with (tempfile.TemporaryDirectory() as mount,
              patch.object(launcher, "VOL_MOUNT", mount),
              patch.object(launcher, "_run_and_tee") as execute,
              patch.object(launcher.subprocess, "check_output", return_value="mock hardware")):
            data_dir = Path(mount) / "data" / "ultrafineweb_3b"
            data_dir.mkdir(parents=True)
            (data_dir / "metadata.json").touch()
            launcher.main(action="train", run_name="control")
            self.assertEqual(value(execute.call_args.args[0], "--n-kv-heads"), "2")
            launcher.main(action="train", run_name="mha", n_kv_heads=8)
            self.assertEqual(value(execute.call_args.args[0], "--n-kv-heads"), "8")
            execute.reset_mock()
            for heads in (0, -1, 3, 5, 16):
                with self.subTest(heads=heads), self.assertRaisesRegex(ValueError, "Invalid --n-kv-heads"):
                    launcher.main(action="train", run_name="invalid", n_kv_heads=heads)
            execute.assert_not_called()

        sdk = modal_stub()
        argv = [str(LAUNCHER), "--action", "train", "--n-kv-heads", "8"]
        with patch.dict(sys.modules, modal=sdk), patch.object(sys, "argv", argv):
            runpy.run_path(str(LAUNCHER), run_name="__main__")
        deployed = sdk.Function.from_name.return_value
        self.assertEqual(deployed.spawn.call_args.kwargs["n_kv_heads"], 8)
