"""Unit tests for nn.functional operations."""
import unittest

import bloodtorch as bt
import bloodtorch.nn.functional as F


class TestFunctional(unittest.TestCase):
    def test_activations(self):
        x = bt.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=bt.float64)
        self.assertTrue(F.relu(x).allclose(bt.tensor([0.0, 0.0, 0.0, 0.5, 2.0], dtype=bt.float64)))
        self.assertTrue(F.sigmoid(x).allclose(bt.tensor([0.11920292, 0.37754067, 0.5, 0.62245933, 0.88079708], dtype=bt.float64), rtol=1e-5, atol=1e-5))
        self.assertTrue(F.tanh(x).allclose(bt.tensor([-0.96402758, -0.46211716, 0.0, 0.46211716, 0.96402758], dtype=bt.float64), rtol=1e-5, atol=1e-5))
        self.assertTrue(F.leaky_relu(x, 0.1).allclose(bt.tensor([-0.2, -0.05, 0.0, 0.5, 2.0], dtype=bt.float64), rtol=1e-5, atol=1e-6))
        self.assertTrue(F.elu(x).allclose(bt.tensor([-0.8646647, -0.3934693, 0.0, 0.5, 2.0], dtype=bt.float64), rtol=1e-4, atol=1e-5))
        g = F.gelu(x).tolist()
        self.assertTrue(all(isinstance(v, float) for v in g))

    def test_softmax_log_softmax(self):
        x = bt.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=bt.float64)
        sm = F.softmax(x, dim=-1)
        rows = sm.tolist()
        for row in rows:
            self.assertAlmostEqual(sum(row), 1.0, places=9)
        lsm = F.log_softmax(x, dim=-1)
        self.assertTrue(lsm.exp().allclose(sm, rtol=1e-9, atol=1e-9))

    def test_losses(self):
        a = bt.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=bt.float64)
        b = bt.tensor([[1.5, 1.0], [2.0, 5.0]], dtype=bt.float64)
        self.assertAlmostEqual(F.mse_loss(a, b).item(), 0.8125, places=9)
        self.assertAlmostEqual(F.l1_loss(a, b).item(), 0.875, places=9)
        sl = F.smooth_l1_loss(a, b, beta=1.0)
        self.assertGreater(sl.item(), 0.0)
        logits = bt.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=bt.float64)
        target = bt.tensor([0, 1], dtype=bt.int64)
        ce = F.cross_entropy(logits, target)
        self.assertLess(ce.item(), 0.2)
        logp = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(logp, target)
        self.assertAlmostEqual(nll.item(), ce.item(), places=6)
        prob = bt.tensor([0.8, 0.2], dtype=bt.float64)
        tgt = bt.tensor([1.0, 0.0], dtype=bt.float64)
        bce = F.binary_cross_entropy(prob, tgt)
        self.assertGreater(bce.item(), 0.0)
        kld = F.kl_div(prob.log(), bt.tensor([0.9, 0.1], dtype=bt.float64))
        self.assertGreater(kld.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
