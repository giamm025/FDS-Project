"""CPU correctness checks for Experiment 1: Iso-Parameter SwiGLU FFN (and ReGLU^2 ablation)."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from model import MiniPLE, MiniPLEConfig, ReLU2MLP, SwiGLUMLP
from muon import MuonAdamW
import train


def tiny_config(ffn_type: str = "swiglu", d_ff: int = 32) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=64,
        max_seq_len=32,
        n_layers=2,
        d_model=16,
        d_ff=d_ff,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        local_window=8,
        attention_pattern="GL",
        ple_dim=4,
        ffn_type=ffn_type,
        attn_backend="sdpa",
        loss_backend="chunked",
    )


class SwiGLUTests(unittest.TestCase):
    def test_exact_iso_parameter_count_and_optimizer_split(self) -> None:
        baseline = MiniPLE(MiniPLEConfig(
            ffn_type="relu2", d_ff=3072, attn_backend="sdpa", loss_backend="chunked",
        ))
        swiglu = MiniPLE(MiniPLEConfig(
            ffn_type="swiglu", d_ff=2048, attn_backend="sdpa", loss_backend="chunked",
        ))
        reglu2 = MiniPLE(MiniPLEConfig(
            ffn_type="reglu2", d_ff=2048, attn_backend="sdpa", loss_backend="chunked",
        ))

        expected_total = 146_496_016
        self.assertEqual(baseline.num_parameters(), expected_total)
        self.assertEqual(swiglu.num_parameters(), expected_total)
        self.assertEqual(reglu2.num_parameters(), expected_total)

        # Verify exact FFN parameter count equality (18 * (640 + 3 * 640 * 2048) == 70,790,400).
        base_ffn = sum(p.numel() for b in baseline.blocks for p in b.mlp.parameters())
        swiglu_ffn = sum(p.numel() for b in swiglu.blocks for p in b.mlp.parameters())
        reglu2_ffn = sum(p.numel() for b in reglu2.blocks for p in b.mlp.parameters())
        self.assertEqual(base_ffn, 70_790_400)
        self.assertEqual(swiglu_ffn, base_ffn)
        self.assertEqual(reglu2_ffn, base_ffn)

        # Verify Muon vs AdamW parameter totals stay identical to baseline.
        opt_base = MuonAdamW(baseline, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        opt_swiglu = MuonAdamW(swiglu, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        for idx, kind in ((0, "muon"), (1, "adamw")):
            self.assertEqual(opt_base.param_groups[idx]["kind"], kind)
            self.assertEqual(opt_swiglu.param_groups[idx]["kind"], kind)
            base_n = sum(p.numel() for p in opt_base.param_groups[idx]["params"])
            swiglu_n = sum(p.numel() for p in opt_swiglu.param_groups[idx]["params"])
            self.assertEqual(swiglu_n, base_n, f"Mismatch in {kind} parameter count")

    def test_zero_init_residual_projection_and_module_types(self) -> None:
        torch.manual_seed(0)
        for ffn_type in ("swiglu", "reglu2"):
            with self.subTest(ffn_type=ffn_type):
                cfg = tiny_config(ffn_type=ffn_type, d_ff=32)
                model = MiniPLE(cfg).eval()
                x = torch.randn(2, 8, cfg.d_model)
                for block in model.blocks:
                    self.assertIsInstance(block.mlp, SwiGLUMLP)
                    self.assertTrue(torch.equal(block.mlp.w_down.weight, torch.zeros_like(block.mlp.w_down.weight)))
                    self.assertGreater(block.mlp.w_gate.weight.abs().max().item(), 0.0)
                    self.assertGreater(block.mlp.w_up.weight.abs().max().item(), 0.0)
                    with torch.no_grad():
                        out = block.mlp(x)
                    self.assertTrue(torch.equal(out, torch.zeros_like(out)))

        base = MiniPLE(tiny_config(ffn_type="relu2", d_ff=48)).eval()
        for block in base.blocks:
            self.assertIsInstance(block.mlp, ReLU2MLP)

    def test_forward_formula_swiglu_and_reglu2(self) -> None:
        torch.manual_seed(1)
        x = torch.randn(2, 6, 16)
        for ffn_type in ("swiglu", "reglu2"):
            with self.subTest(ffn_type=ffn_type):
                cfg = tiny_config(ffn_type=ffn_type, d_ff=32)
                mlp = SwiGLUMLP(cfg).eval()
                with torch.no_grad():
                    h = mlp.norm(x)
                    gate_in = mlp.w_gate(h)
                    gate = F.silu(gate_in) if ffn_type == "swiglu" else F.relu(gate_in).square()
                    expected = mlp.w_down(gate * mlp.w_up(h))
                    actual = mlp(x)
                self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_causality_with_swiglu(self) -> None:
        torch.manual_seed(2)
        cfg = tiny_config(ffn_type="swiglu", d_ff=32)
        model = MiniPLE(cfg).eval()
        with torch.no_grad():
            for block in model.blocks:
                torch.nn.init.normal_(block.attn.out_proj.weight, std=0.05)
                torch.nn.init.normal_(block.mlp.w_down.weight, std=0.05)

        seq_len, cutoff = 24, 12
        x1 = torch.randint(0, cfg.vocab_size, (1, seq_len))
        x2 = x1.clone()
        x2[:, cutoff + 1 :] = (x2[:, cutoff + 1 :] + 1) % cfg.vocab_size

        with torch.no_grad():
            logits1 = model(x1, return_logits=True)["logits"]
            logits2 = model(x2, return_logits=True)["logits"]

        self.assertTrue(
            torch.allclose(logits1[:, : cutoff + 1], logits2[:, : cutoff + 1], atol=1e-6, rtol=0.0),
            "Changing future tokens altered past predictions",
        )
        self.assertFalse(
            torch.allclose(logits1[:, cutoff + 1 :], logits2[:, cutoff + 1 :], atol=1e-4),
            "Future logits did not change when future tokens changed",
        )

    def test_gradients_muon_groups_and_accumulation_equivalence(self) -> None:
        torch.manual_seed(3)
        cfg = tiny_config(ffn_type="swiglu", d_ff=32)
        model = MiniPLE(cfg)
        opt = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))

        muon_names = set(opt.param_groups[0]["param_names"])
        adamw_names = set(opt.param_groups[1]["param_names"])
        for i in range(cfg.n_layers):
            self.assertIn(f"blocks.{i}.mlp.w_gate.weight", muon_names)
            self.assertIn(f"blocks.{i}.mlp.w_up.weight", muon_names)
            self.assertIn(f"blocks.{i}.mlp.w_down.weight", muon_names)
            self.assertIn(f"blocks.{i}.mlp.norm.weight", adamw_names)

        x = torch.randint(0, cfg.vocab_size, (4, 16))
        y = torch.randint(0, cfg.vocab_size, (4, 16))

        # Step 1 from zero-init: w_down receives non-zero finite gradients and moves off zero.
        opt.record_diagnostics = True
        loss1 = model(x, y)
        self.assertTrue(torch.isfinite(loss1))
        loss1.backward()
        for block in model.blocks:
            self.assertIsNotNone(block.mlp.w_down.weight.grad)
            self.assertTrue(torch.isfinite(block.mlp.w_down.weight.grad).all())
            self.assertGreater(block.mlp.w_down.weight.grad.abs().max().item(), 0.0)
        opt.step()
        diag = opt.diagnostics()
        self.assertGreater(diag["muon_update_rms"], 0.0)
        self.assertGreater(diag["muon_weight_rms"], 0.0)
        opt.zero_grad(set_to_none=True)

        # Step 2 (w_down is now non-zero): all SwiGLU parameters receive non-zero finite gradients.
        loss2 = model(x, y)
        self.assertTrue(torch.isfinite(loss2))
        loss2.backward()
        for block in model.blocks:
            for pname in ("w_gate", "w_up", "w_down", "norm"):
                grad = getattr(block.mlp, pname).weight.grad
                self.assertIsNotNone(grad, f"Missing grad on mlp.{pname}")
                self.assertTrue(torch.isfinite(grad).all(), f"Non-finite grad on mlp.{pname}")
                self.assertGreater(grad.abs().max().item(), 0.0, f"Zero grad on mlp.{pname}")

        # Gradient accumulation equivalence: 1 batch of 4 vs 2 microbatches of 2.
        full_grads = {name: p.grad.clone() for name, p in model.named_parameters()}
        opt.zero_grad(set_to_none=True)
        for start in (0, 2):
            loss_part = model(x[start : start + 2], y[start : start + 2]) / 2.0
            loss_part.backward()
        for name, p in model.named_parameters():
            self.assertTrue(
                torch.allclose(p.grad, full_grads[name], atol=1e-5, rtol=1e-4),
                f"Grad accumulation mismatch on {name}",
            )

    def test_checkpoint_roundtrip_legacy_compat_and_resume_equivalence(self) -> None:
        # Legacy checkpoint without ffn_type must default to relu2.
        legacy_dict = asdict(MiniPLEConfig())
        legacy_dict.pop("ffn_type")
        legacy_cfg = MiniPLEConfig.from_checkpoint(legacy_dict)
        self.assertEqual(legacy_cfg.ffn_type, "relu2")
        self.assertEqual(legacy_cfg.d_ff, 3072)

        # SwiGLU checkpoint round-trip and exact resume equivalence over 2 MuonAdamW steps.
        torch.manual_seed(4)
        cfg = tiny_config(ffn_type="swiglu", d_ff=32)
        m_uninterrupted = MiniPLE(cfg)
        opt_uninterrupted = MuonAdamW(
            m_uninterrupted, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95),
        )

        x1 = torch.randint(0, cfg.vocab_size, (2, 16))
        y1 = torch.randint(0, cfg.vocab_size, (2, 16))
        x2 = torch.randint(0, cfg.vocab_size, (2, 16))
        y2 = torch.randint(0, cfg.vocab_size, (2, 16))

        # Step 1
        m_uninterrupted(x1, y1).backward()
        opt_uninterrupted.step()
        opt_uninterrupted.zero_grad(set_to_none=True)

        # Snapshot after step 1 via real torch.save/load serialization (avoids live tensor aliasing).
        buf = io.BytesIO()
        torch.save(
            {
                "model_config": asdict(m_uninterrupted.cfg),
                "model": m_uninterrupted.state_dict(),
                "optimizer": opt_uninterrupted.state_dict(),
            },
            buf,
        )
        buf.seek(0)

        # Step 2 (uninterrupted)
        m_uninterrupted(x2, y2).backward()
        opt_uninterrupted.step()
        opt_uninterrupted.zero_grad(set_to_none=True)

        # Restore from serialized checkpoint and run step 2
        loaded = torch.load(buf, map_location="cpu", weights_only=False)
        restored_cfg = MiniPLEConfig.from_checkpoint(loaded["model_config"])
        self.assertEqual(restored_cfg.ffn_type, "swiglu")
        self.assertEqual(restored_cfg.d_ff, 32)
        m_resumed = MiniPLE(restored_cfg)
        m_resumed.load_state_dict(loaded["model"], strict=True)
        opt_resumed = MuonAdamW(
            m_resumed, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95),
        )
        opt_resumed.load_state_dict(loaded["optimizer"])
        m_resumed(x2, y2).backward()
        opt_resumed.step()
        opt_resumed.zero_grad(set_to_none=True)

        for (n1, p1), (n2, p2) in zip(
            m_uninterrupted.named_parameters(), m_resumed.named_parameters()
        ):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.allclose(p1, p2, atol=1e-6, rtol=1e-6), f"Resume mismatch on {n1}")

    def test_resume_mismatch_guards_and_cli_resolution(self) -> None:
        self.assertEqual(train.resolve_d_ff("relu2", None), 3072)
        self.assertEqual(train.resolve_d_ff("swiglu", None), 2048)
        self.assertEqual(train.resolve_d_ff("reglu2", None), 2048)
        self.assertEqual(train.resolve_d_ff("swiglu", 1536), 1536)
        with self.assertRaisesRegex(ValueError, "--d-ff must be positive"):
            train.resolve_d_ff("swiglu", 0)

        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused"]):
            args = train.parse_args()
            self.assertEqual(args.ffn_type, "relu2")
            self.assertIsNone(args.d_ff)

        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused", "--ffn-type", "swiglu", "--d-ff", "2048"]):
            args = train.parse_args()
            self.assertEqual(args.ffn_type, "swiglu")
            self.assertEqual(args.d_ff, 2048)

        base_cfg = MiniPLEConfig(ffn_type="relu2", d_ff=3072)
        # Valid match passes cleanly.
        train.validate_resume_model_config(
            base_cfg, vocab_size=32_768, seq_len=2048, local_window=256, ffn_type="relu2", d_ff=3072,
        )
        # Mismatched ffn_type raises.
        with self.assertRaisesRegex(ValueError, "Resume ffn_type mismatch"):
            train.validate_resume_model_config(
                base_cfg, vocab_size=32_768, seq_len=2048, local_window=256, ffn_type="swiglu", d_ff=3072,
            )
        # Mismatched d_ff raises.
        with self.assertRaisesRegex(ValueError, "Resume d_ff mismatch"):
            train.validate_resume_model_config(
                base_cfg, vocab_size=32_768, seq_len=2048, local_window=256, ffn_type="relu2", d_ff=2048,
            )

    def test_invalid_ffn_type_rejected_by_config_validate(self) -> None:
        cfg = MiniPLEConfig(ffn_type="gelu")
        with self.assertRaisesRegex(ValueError, "ffn_type"):
            cfg.validate()

    @unittest.skipUnless(os.name == "posix", "scripts/train.sh shell launch test requires POSIX bash")
    def test_train_sh_ffn_flag_forwarding_and_validation(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="miniple-swiglu-sh-") as directory:
            root = Path(directory)
            (root / "scripts").mkdir()
            shutil.copy2(repo_root / "scripts/train.sh", root / "scripts/train.sh")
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
            for k in ("PYTHON", "OUT_DIR", "DATA_DIR", "FFN_TYPE", "D_FF"):
                env.pop(k, None)

            # 1. --ffn-type swiglu auto-resolves --d-ff 2048
            subprocess.run(
                ["bash", str(root / "scripts/train.sh"), "--ffn-type", "swiglu"],
                env=dict(env, OUT_DIR="runs/r1"), check=True, capture_output=True, text=True,
            )
            cmd1 = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(cmd1[cmd1.index("--ffn-type") + 1], "swiglu")
            self.assertEqual(cmd1[cmd1.index("--d-ff") + 1], "2048")

            # 2. --ffn-type=reglu2 --d-ff=1536
            subprocess.run(
                ["bash", str(root / "scripts/train.sh"), "--ffn-type=reglu2", "--d-ff=1536"],
                env=dict(env, OUT_DIR="runs/r2"), check=True, capture_output=True, text=True,
            )
            cmd2 = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(cmd2[cmd2.index("--ffn-type") + 1], "reglu2")
            self.assertEqual(cmd2[cmd2.index("--d-ff") + 1], "1536")

            # 3. Default resolves to relu2 / 3072
            subprocess.run(
                ["bash", str(root / "scripts/train.sh")],
                env=dict(env, OUT_DIR="runs/r3"), check=True, capture_output=True, text=True,
            )
            cmd3 = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(cmd3[cmd3.index("--ffn-type") + 1], "relu2")
            self.assertEqual(cmd3[cmd3.index("--d-ff") + 1], "3072")

            # 4. Invalid values rejected with exit 2
            bad1 = subprocess.run(
                ["bash", str(root / "scripts/train.sh"), "--ffn-type", "gelu"],
                env=dict(env, OUT_DIR="runs/r4"), capture_output=True, text=True,
            )
            self.assertEqual(bad1.returncode, 2)
            self.assertIn("Invalid --ffn-type", bad1.stderr)

            bad2 = subprocess.run(
                ["bash", str(root / "scripts/train.sh"), "--ffn-type", "swiglu", "--d-ff", "0"],
                env=dict(env, OUT_DIR="runs/r5"), capture_output=True, text=True,
            )
            self.assertEqual(bad2.returncode, 2)
            self.assertIn("Invalid --d-ff", bad2.stderr)


if __name__ == "__main__":
    unittest.main()
