"""CPU sanity checks for configurable local-attention window size."""

from __future__ import annotations

import unittest

import torch

from model import GQAAttention, MiniPLE, MiniPLEConfig


class LocalWindowTests(unittest.TestCase):
    def test_parameter_count_unchanged(self) -> None:
        for window in (128, 256, 512):
            cfg = MiniPLEConfig(local_window=window, attn_backend="sdpa", loss_backend="chunked")
            model = MiniPLE(cfg)
            self.assertEqual(
                model.num_parameters(),
                146_496_016,
                f"Expected 146,496,016 parameters for local_window={window}",
            )

    def test_causality_with_local_window_512(self) -> None:
        torch.manual_seed(0)
        cfg = MiniPLEConfig(
            vocab_size=64,
            max_seq_len=600,
            n_layers=4,
            d_model=64,
            d_ff=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            local_window=512,
            attention_pattern="GLLG",
            ple_dim=8,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
        model = MiniPLE(cfg).eval()
        # Non-zero residual projections so attention/MLP paths actively affect logits.
        with torch.no_grad():
            for block in model.blocks:
                torch.nn.init.normal_(block.attn.out_proj.weight, std=0.05)
                torch.nn.init.normal_(block.mlp.fc2.weight, std=0.05)

        seq_len = 560
        cutoff = 520
        x1 = torch.randint(0, cfg.vocab_size, (1, seq_len))
        x2 = x1.clone()
        x2[:, cutoff + 1 :] = (x2[:, cutoff + 1 :] + 1) % cfg.vocab_size

        with torch.no_grad():
            h1 = model._decoder(x1)
            h2 = model._decoder(x2)
            logits1 = torch.nn.functional.linear(h1, model.token_embedding.weight)
            logits2 = torch.nn.functional.linear(h2, model.token_embedding.weight)

        self.assertTrue(
            torch.allclose(logits1[:, : cutoff + 1], logits2[:, : cutoff + 1], atol=1e-6, rtol=0.0),
            "Changing future tokens altered past predictions",
        )
        self.assertFalse(
            torch.allclose(logits1[:, cutoff + 1 :], logits2[:, cutoff + 1 :], atol=1e-4),
            "Sanity check failed: future logits did not change when future tokens changed",
        )

    def test_single_local_layer_window_is_512(self) -> None:
        torch.manual_seed(1)
        window = 512
        seq_len = 560
        pos = 550
        cfg = MiniPLEConfig(
            vocab_size=64,
            max_seq_len=seq_len,
            n_layers=1,
            d_model=64,
            d_ff=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            local_window=window,
            attention_pattern="L",
            ple_dim=8,
            attn_backend="sdpa",
            loss_backend="chunked",
        )
        layer = GQAAttention(cfg, is_local=True).eval()
        idx = torch.arange(seq_len)
        local_mask = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) < window)

        x = torch.randn(1, seq_len, cfg.d_model)

        # Perturb token at distance 512 (just outside the 512-token window [pos-511 .. pos]).
        x_outside = x.clone()
        x_outside[:, pos - window] += 5.0

        # Perturb token at distance 511 (farthest token inside the 512-token window).
        x_inside = x.clone()
        x_inside[:, pos - window + 1] += 5.0

        with torch.no_grad():
            out_base = layer(x, local_mask)
            out_outside = layer(x_outside, local_mask)
            out_inside = layer(x_inside, local_mask)

        diff_outside = (out_base[:, pos] - out_outside[:, pos]).abs().max().item()
        diff_inside = (out_base[:, pos] - out_inside[:, pos]).abs().max().item()

        self.assertLessEqual(
            diff_outside,
            1e-6,
            f"Token at distance {window} (outside window) affected output: max_diff={diff_outside}",
        )
        self.assertGreater(
            diff_inside,
            1e-4,
            f"Token at distance {window - 1} (inside window) did not affect output: max_diff={diff_inside}",
        )


if __name__ == "__main__":
    unittest.main()
