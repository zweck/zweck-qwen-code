"""Cheap direction, clipping, masking and normalization checks. CPU only."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .learn import advantages, logps, objective


class TestGRPO(unittest.TestCase):
    def test_binary(self):
        for m in range(5):
            a = advantages([1] * m + [0] * (4 - m))
            self.assertAlmostEqual(sum(a), 0.0)
            self.assertAlmostEqual(sum(t * t for t in a) / 4, float(0 < m < 4))
            self.assertTrue(all(t > 0 for t in a[:m]) or m == 4)
            self.assertTrue(all(t < 0 for t in a[m:]) or m == 0)

    def test_clipped(self):
        for sign in [-1.0, 1.0]:
            before = torch.tensor([-0.9] * 3, requires_grad=True)
            current = torch.tensor(
                [math.log(r) - 0.9 for r in [0.5, 1.0, 1.5]], requires_grad=True
            )
            loss, hits = objective(current, before, sign)
            self.assertEqual(hits, 1)
            loss.backward()
            self.assertIsNone(before.grad)
            self.assertEqual(current.grad[2 if sign > 0 else 0].item(), 0.0)
            self.assertTrue(current.grad[1].item() * sign < 0)
            self.assertAlmostEqual(
                loss.item(),
                -(0.5 + 1 + 1.2) / 3 if sign > 0 else (0.8 + 1 + 1.5) / 3,
                places=6,
            )

    def test_shift(self):
        def fake(**kwargs):
            self.assertEqual(kwargs["input_ids"].tolist(), [[2, 1, 3, 0]])
            self.assertEqual(kwargs["logits_to_keep"], 2)
            return SimpleNamespace(
                logits=torch.tensor([[[4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 4.0, 0.0]]])
            )

        make_tensor = torch.tensor

        def cpu(data, **opts):
            opts.pop("device", None)
            return make_tensor(data, **opts)

        with (
            patch("torch.tensor", cpu),
            patch(
                "torch.autocast", lambda *a, **k: __import__("contextlib").nullcontext()
            ),
        ):
            y = logps(fake, [2, 1, 3], [0, 2], 0.8)
            torch.testing.assert_close(
                y, torch.full((2,), -math.log(1 + 3 * math.exp(-5)))
            )


if __name__ == "__main__":
    unittest.main()
