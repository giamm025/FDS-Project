"""CPU correctness checks for Experiment 2: PLE static scaling in _build_ple."""

from __future__ import annotations

from dataclasses import asdict
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW
import train


def tiny_config(
    ple_static_scale: str = "none",
    d_model: int = 256,
    ple_dim: int = 32,
    n_layers: int = 4,
) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=64,
        max_seq_len=32,
        n_layers=n_layers,
        d_model=d_model,
        d_ff=512,
        n_heads=4,
        n_kv_heads=2,
        head_dim=64,
        local_window=8,
        attention_pattern="GL" * (n_layers // 2),
        ple_dim=ple_dim,
        ple_static_scale=ple_static_scale,
        attn_backend="sdpa",
        loss_backend="chunked",
    )


class PLEStaticScaleTests(unittest.TestCase):
    def test_config_validation(self) -> None:
        for mode in ("none", "d_model", "ple_dim"):
            with self.subTest(ple_static_scale=mode):
                cfg = MiniPLEConfig(ple_static_scale=mode)
                cfg.validate()
                self.assertEqual(cfg.ple_static_scale, mode)

        for bad in ("invalid", "sqrt_d_model", "", "NONE"):
            with self.subTest(bad=bad):
                cfg = MiniPLEConfig(ple_static_scale=bad)
                with self.assertRaisesRegex(ValueError, "ple_static_scale"):
                    cfg.validate()

    def test_legacy_checkpoint_compatibility(self) -> None:
        legacy_dict = asdict(MiniPLEConfig())
        legacy_dict.pop("ple_static_scale")
        restored = MiniPLEConfig.from_checkpoint(legacy_dict)
        self.assertEqual(restored.ple_static_scale, "none")

        for mode in ("none", "d_model", "ple_dim"):
            with self.subTest(ple_static_scale=mode):
                cfg_dict = asdict(MiniPLEConfig(ple_static_scale=mode))
                loaded = MiniPLEConfig.from_checkpoint(cfg_dict)
                self.assertEqual(loaded.ple_static_scale, mode)

    def test_exact_parameter_count_unchanged(self) -> None:
        base = MiniPLE(MiniPLEConfig(ple_static_scale="none", attn_backend="sdpa", loss_backend="chunked"))
        opt_base = MuonAdamW(base, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        base_group_counts = [sum(p.numel() for p in g["params"]) for g in opt_base.param_groups]

        for mode in ("none", "d_model", "ple_dim"):
            with self.subTest(ple_static_scale=mode):
                model = MiniPLE(
                    MiniPLEConfig(ple_static_scale=mode, attn_backend="sdpa", loss_backend="chunked")
                )
                self.assertEqual(model.num_parameters(), 146_496_016)
                opt = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
                self.assertEqual(
                    [sum(p.numel() for p in g["params"]) for g in opt.param_groups],
                    base_group_counts,
                )

    def test_init_variance_balance(self) -> None:
        d_model, ple_dim, n_layers = 256, 32, 4
        x = torch.randint(0, 64, (8, 32))
        ratios: dict[str, float] = {}

        for mode in ("none", "ple_dim", "d_model"):
            torch.manual_seed(42)
            cfg = tiny_config(ple_static_scale=mode, d_model=d_model, ple_dim=ple_dim, n_layers=n_layers)
            model = MiniPLE(cfg).eval()
            with torch.no_grad():
                token_emb = model.token_embedding(x)
                contextual = model.ple_context_proj(model.ple_context_norm(token_emb)).view(
                    x.shape[0], x.shape[1], cfg.n_layers, cfg.ple_dim
                )
                ple = model._build_ple(x, token_emb)
                # Recover static = ple * sqrt(2) - contextual
                static = ple * math.sqrt(2.0) - contextual
                ratio = (static.var(unbiased=False) / contextual.var(unbiased=False)).item()
                ratios[mode] = ratio

        self.assertAlmostEqual(ratios["none"], 1.0 / d_model, delta=0.002)
        self.assertAlmostEqual(ratios["ple_dim"], ple_dim / d_model, delta=0.03)
        self.assertAlmostEqual(ratios["d_model"], 1.0, delta=0.15)
        self.assertLess(ratios["none"], ratios["ple_dim"])
        self.assertLess(ratios["ple_dim"], ratios["d_model"])

    def test_bf16_precision_preservation(self) -> None:
        d_model, ple_dim, n_layers = 640, 64, 2
        x = torch.randint(0, 64, (4, 16))
        rel_errors: dict[str, float] = {}

        for mode in ("none", "d_model"):
            torch.manual_seed(7)
            cfg = tiny_config(ple_static_scale=mode, d_model=d_model, ple_dim=ple_dim, n_layers=n_layers)
            model = MiniPLE(cfg).eval()
            with torch.no_grad():
                token_emb_fp32 = model.token_embedding(x)
                token_emb_bf16 = token_emb_fp32.to(torch.bfloat16)

                # Reference FP32 difference under a small ple_embedding perturbation.
                ple_fp32_a = model._build_ple(x, token_emb_fp32)
                delta = torch.full_like(model.ple_embedding.weight, 0.005)
                model.ple_embedding.weight.add_(delta)
                ple_fp32_b = model._build_ple(x, token_emb_fp32)
                diff_fp32 = ple_fp32_b - ple_fp32_a

                # Restore weight, compute BF16 difference with BF16 contextual & static+contextual.
                model.ple_embedding.weight.sub_(delta)
                model_bf16 = model.to(torch.bfloat16)
                token_emb_bf16 = model_bf16.token_embedding(x)
                ple_bf16_a = model_bf16._build_ple(x, token_emb_bf16)
                model_bf16.ple_embedding.weight.add_(delta.to(torch.bfloat16))
                ple_bf16_b = model_bf16._build_ple(x, token_emb_bf16)
                diff_bf16 = (ple_bf16_b - ple_bf16_a).float()

                rel_err = ((diff_bf16 - diff_fp32).norm() / diff_fp32.norm()).item()
                rel_errors[mode] = rel_err

        self.assertLess(rel_errors["d_model"], 0.05)
        self.assertGreater(rel_errors["none"], rel_errors["d_model"] * 5.0)

    def test_none_mode_bit_exact_with_baseline_formula(self) -> None:
        torch.manual_seed(11)
        cfg = tiny_config(ple_static_scale="none")
        model = MiniPLE(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        with torch.no_grad():
            token_emb = model.token_embedding(x)
            b, t = x.shape
            expected = (
                model.ple_embedding(x).to(dtype=token_emb.dtype).view(b, t, cfg.n_layers, cfg.ple_dim)
                + model.ple_context_proj(model.ple_context_norm(token_emb)).view(b, t, cfg.n_layers, cfg.ple_dim)
            ) * (1.0 / math.sqrt(2.0))
            actual = model._build_ple(x, token_emb)
        self.assertTrue(torch.equal(actual, expected))

    def test_causality_and_gradients(self) -> None:
        for mode in ("none", "d_model", "ple_dim"):
            with self.subTest(ple_static_scale=mode):
                torch.manual_seed(13)
                cfg = tiny_config(ple_static_scale=mode)
                model = MiniPLE(cfg).eval()
                with torch.no_grad():
                    for block in model.blocks:
                        torch.nn.init.normal_(block.attn.out_proj.weight, std=0.05)
                        torch.nn.init.normal_(block.mlp.fc2.weight, std=0.05)

                seq_len, cutoff = 24, 12
                x1 = torch.randint(0, cfg.vocab_size, (1, seq_len))
                x2 = x1.clone()
                x2[:, cutoff + 1 :] = (x2[:, cutoff + 1 :] + 1) % cfg.vocab_size

                with torch.no_grad():
                    logits1 = model(x1, return_logits=True)["logits"]
                    logits2 = model(x2, return_logits=True)["logits"]

                self.assertTrue(
                    torch.allclose(logits1[:, : cutoff + 1], logits2[:, : cutoff + 1], atol=1e-6, rtol=0.0),
                    f"Changing future tokens altered past predictions for mode={mode}",
                )
                self.assertFalse(
                    torch.allclose(logits1[:, cutoff + 1 :], logits2[:, cutoff + 1 :], atol=1e-4),
                    f"Future logits did not change when future tokens changed for mode={mode}",
                )

                model.train()
                y = torch.randint(0, cfg.vocab_size, (1, seq_len))
                loss = model(x1, y)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for name, param in (
                    ("ple_embedding", model.ple_embedding.weight),
                    ("ple_context_proj", model.ple_context_proj.weight),
                    ("token_embedding", model.token_embedding.weight),
                ):
                    self.assertIsNotNone(param.grad, f"Missing grad on {name}")
                    self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad on {name}")
                    self.assertGreater(param.grad.abs().max().item(), 0.0, f"Zero grad on {name}")

    def test_cli_parsing_and_resume_compatibility(self) -> None:
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused"]):
            self.assertEqual(train.parse_args().ple_static_scale, "none")

        for mode in ("none", "d_model", "ple_dim"):
            with patch.object(sys, "argv", ["train.py", "--data-dir", "unused", "--ple-static-scale", mode]):
                self.assertEqual(train.parse_args().ple_static_scale, mode)

        # Matching mode succeeds
        for mode in ("none", "d_model", "ple_dim"):
            with self.subTest(mode=mode):
                cfg = MiniPLEConfig(ple_static_scale=mode)
                train.validate_resume_model_config(
                    cfg, vocab_size=32_768, seq_len=2048, local_window=256,
                    ffn_type="relu2", d_ff=3072, ple_static_scale=mode,
                )

        # Legacy checkpoint without ple_static_scale key matches "none"
        legacy_dict = asdict(MiniPLEConfig())
        legacy_dict.pop("ple_static_scale")
        legacy_cfg = MiniPLEConfig.from_checkpoint(legacy_dict)
        train.validate_resume_model_config(
            legacy_cfg, vocab_size=32_768, seq_len=2048, local_window=256,
            ffn_type="relu2", d_ff=3072, ple_static_scale="none",
        )

        # Mismatched mode raises ValueError
        base_cfg = MiniPLEConfig(ple_static_scale="none")
        with self.assertRaisesRegex(ValueError, "ple_static_scale"):
            train.validate_resume_model_config(
                base_cfg, vocab_size=32_768, seq_len=2048, local_window=256,
                ffn_type="relu2", d_ff=3072, ple_static_scale="d_model",
            )

    @unittest.skipUnless(os.name == "posix", "scripts/train.sh shell launch test requires POSIX bash")
    def test_train_sh_ple_static_scale_forwarding(self) -> None:
        with tempfile.TemporaryDirectory(prefix="miniple-ple-scale-sh-") as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            shutil.copy2(ROOT / "scripts/train.sh", root / "scripts/train.sh")
            bindir = root / ".venv/bin"
            bindir.mkdir(parents=True)
            (bindir / "python").write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            )
            (bindir / "nvidia-smi").write_text(
                '#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-MOCK; fi\n'
            )
            (bindir / "flock").write_text("#!/bin/bash\nexit 0\n")
            for f in bindir.iterdir():
                f.chmod(0o755)
            ref = root / "baselines/validation"
            ref.mkdir(parents=True)
            (ref / "val_l2.bin").touch()
            (ref / "tokenizer.json").touch()
            data = root / "data/ultrafineweb_3b"
            data.mkdir(parents=True)
            (data / "metadata.json").write_text("{}")

            log = root / "calls.jsonl"
            env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ["PATH"], CALL_LOG=str(log))
            for k in ("PYTHON", "OUT_DIR", "DATA_DIR", "PLE_STATIC_SCALE"):
                env.pop(k, None)

            subprocess.run(
                ["bash", str(root / "scripts/train.sh"), "--ple-static-scale", "d_model"],
                env=dict(env, OUT_DIR="runs/r1"), check=True, capture_output=True, text=True,
            )
            cmd1 = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(cmd1[cmd1.index("--ple-static-scale") + 1], "d_model")

            subprocess.run(
                ["bash", str(root / "scripts/train.sh")],
                env=dict(env, OUT_DIR="runs/r2"), check=True, capture_output=True, text=True,
            )
            cmd2 = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(cmd2[cmd2.index("--ple-static-scale") + 1], "none")

            bad = subprocess.run(
                ["bash", str(root / "scripts/train.sh"), "--ple-static-scale", "invalid"],
                env=dict(env, OUT_DIR="runs/r3"), capture_output=True, text=True,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn("Invalid --ple-static-scale", bad.stderr)

    def test_modal_run_ple_static_scale_wiring(self) -> None:
        launcher_path = ROOT / "modal_run.py"

        def modal_stub() -> MagicMock:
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

        spec = importlib.util.spec_from_file_location("modal_ple_static_scale_test", launcher_path)
        launcher = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modal=modal_stub()):
            spec.loader.exec_module(launcher)

        self.assertEqual(launcher.DEFAULT_GPU, "H100")

        with (tempfile.TemporaryDirectory() as mount,
              patch.object(launcher, "VOL_MOUNT", mount),
              patch.object(launcher, "_run_and_tee") as execute,
              patch.object(launcher.subprocess, "check_output", return_value="mock hardware")):
            for subdir in ("ultrafineweb_3b", "pilot_32m"):
                d = Path(mount) / "data" / subdir
                d.mkdir(parents=True, exist_ok=True)
                (d / "metadata.json").touch()

            for mode in ("none", "d_model", "ple_dim"):
                for pilot in (False, True):
                    with self.subTest(mode=mode, pilot=pilot):
                        execute.reset_mock()
                        launcher.main(
                            action="train",
                            run_name=f"run_{mode}_{pilot}",
                            ple_static_scale=mode,
                            pilot=pilot,
                        )
                        cmd = execute.call_args.args[0]
                        self.assertEqual(cmd[cmd.index("--ple-static-scale") + 1], mode)

            with self.assertRaisesRegex(ValueError, "Invalid --ple-static-scale"):
                launcher.main(action="train", run_name="bad", ple_static_scale="invalid")

        for argv_extra, expected_mode in (
            ([], "none"),
            (["--ple-static-scale", "d_model"], "d_model"),
            (["--ple-static-scale", "ple_dim"], "ple_dim"),
        ):
            with self.subTest(argv_extra=argv_extra):
                sdk = modal_stub()
                argv = [str(launcher_path), "--action", "train", *argv_extra]
                with patch.dict(sys.modules, modal=sdk), patch.object(sys, "argv", argv):
                    runpy.run_path(str(launcher_path), run_name="__main__")
                    deployed = sdk.Function.from_name.return_value
                    deployed.spawn.assert_called_once()
                    self.assertEqual(deployed.spawn.call_args.kwargs["ple_static_scale"], expected_mode)


if __name__ == "__main__":
    unittest.main()
