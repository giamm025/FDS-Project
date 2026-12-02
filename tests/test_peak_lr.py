"""CPU checks for the Track A peak learning rate experiment."""

import sys
import unittest
from unittest.mock import patch

import torch

import train


class PeakLearningRateTests(unittest.TestCase):
    def optimizer(self, *flags):
        with patch.object(sys, "argv", ["train.py", "--data-dir", "unused", *flags]):
            args = train.parse_args()
        # The weight belongs to Muon and the bias belongs to auxiliary AdamW.
        return train.make_optimizer(torch.nn.Linear(4, 4), args, torch.device("cpu"))

    def test_group_peaks_and_linear_pilot_schedule(self):
        cases = (
            ([], 1.0, 1.0),
            (["--lr", "2.4e-3", "--muon-lr", "8e-4"], 4.0, 1.0),
            (["--lr", "1.5e-3", "--muon-lr", "2e-3"], 2.5, 2.5),
            (["--muon-lr", "2e-3"], 1.0, 2.5),
        )
        # Zero-based updates in the 62 / 1000 / 1500 warmup, stable, decay schedule.
        fractions = {0: 1 / 62, 61: 1, 999: 1, 1000: 1, 1250: 249 / 499, 1499: 0}
        for flags, adamw_scale, muon_scale in cases:
            opt = self.optimizer(*flags)
            expected = {"adamw": 6e-4 * adamw_scale, "muon": 8e-4 * muon_scale}
            for group in opt.param_groups:
                for step, fraction in fractions.items():
                    with self.subTest(flags=flags, kind=group["kind"], step=step):
                        actual = train.wsd_lr(step, 1500, 1000, group["initial_lr"], 62)
                        self.assertAlmostEqual(actual, expected[group["kind"]] * fraction)

    def test_resume_checks_both_peaks_independently_of_current_lr(self):
        flags = ["--lr", "1.5e-3", "--muon-lr", "2e-3"]
        opt = self.optimizer(*flags)
        for group in opt.param_groups:
            group["lr"] = 0.5 * group["initial_lr"]
        saved = opt.state_dict()

        resumed = self.optimizer(*flags)
        resumed.load_state_dict(saved)
        for group in resumed.param_groups:
            self.assertEqual(group["lr"], 0.5 * group["initial_lr"])
        for changed in (["--lr", "1.5e-3"], ["--muon-lr", "2e-3"]):
            with self.subTest(flags=changed), self.assertRaisesRegex(ValueError, "initial_lr"):
                self.optimizer(*changed).load_state_dict(saved)
