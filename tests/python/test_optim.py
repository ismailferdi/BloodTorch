"""Unit tests for optimizers and schedulers-ready parameter updates."""
import unittest

import bloodtorch as bt
import bloodtorch.optim as optim


def optimize_simple(opt_cls, steps=5, **kwargs):
    bt.manual_seed(0)
    w = bt.tensor([2.0, -3.0], requires_grad=True)
    opt = opt_cls([w], **kwargs)
    for _ in range(steps):
        opt.zero_grad()
        loss = (w * w).sum()
        loss.backward()
        opt.step()
    return w.tolist(), loss.item()


class TestOptim(unittest.TestCase):
    def test_sgd_momentum(self):
        w, loss = optimize_simple(optim.SGD, lr=0.05, momentum=0.9)
        self.assertLess(abs(w[0]), 2.0)
        self.assertLess(loss, 13.0)

    def test_adam_adamw(self):
        for cls in (optim.Adam, optim.AdamW):
            w, loss = optimize_simple(cls, steps=20, lr=0.05)
            self.assertLess(loss, 13.0)

    def test_other_optimizers_step(self):
        for cls, kw in [
            (optim.RMSprop, dict(lr=0.01)),
            (optim.Adagrad, dict(lr=0.1)),
            (optim.Adadelta, dict(lr=1.0)),
            (optim.Adamax, dict(lr=0.05)),
            (optim.ASGD, dict(lr=0.05)),
            (optim.Rprop, dict(lr=0.01)),
            (optim.NAdam, dict(lr=0.05)),
            (optim.RAdam, dict(lr=0.05)),
            (optim.SparseAdam, dict(lr=0.05)),
        ]:
            w, loss = optimize_simple(cls, steps=3, **kw)
            self.assertEqual(len(w), 2)

    def test_param_groups(self):
        bt.manual_seed(0)
        a = bt.tensor([1.0], requires_grad=True)
        b = bt.tensor([2.0], requires_grad=True)
        opt = optim.SGD([{"params": [a], "lr": 0.1}, {"params": [b], "lr": 0.01}])
        opt.zero_grad()
        (a * a + b * b).sum().backward()
        opt.step()
        self.assertLess(a.item(), 1.0)
        self.assertLess(b.item(), 2.0)

    def test_lbfgs_not_implemented(self):
        w = bt.tensor([1.0], requires_grad=True)
        opt = optim.LBFGS([w])
        with self.assertRaises(NotImplementedError):
            opt.step(lambda: (w * w).sum())


if __name__ == "__main__":
    unittest.main()
