"""Unit tests for optimizers: reference-value checks against the pinned oracle and
explicit failure for unimplemented algorithms."""
import unittest

import bloodtorch as bt
import bloodtorch.optim as optim

INIT = [1.5, -2.0, 0.5]

# Reference values recorded from torch==2.16.0+cpu (three steps on the f64 quadratic
# loss sum(w*w), initial w=[1.5, -2.0, 0.5]). These are asserted without requiring
# PyTorch; when the oracle is importable the test also checks the live oracle output.
REFERENCE_CASES = [
    ("SGD", dict(lr=0.1, momentum=0.9), [0.09299999999999994, -0.1239999999999998, 0.03099999999999995]),
    ("SGD", dict(lr=0.1, momentum=0.9, nesterov=True), [-0.16252800000000023, 0.21670400000000012, -0.05417600000000003]),
    ("SGD", dict(lr=0.1, weight_decay=0.01), [0.7651235984999999, -1.020164798, 0.2550411995]),
    ("Adam", dict(lr=0.05), [1.3501907619789122, -1.8501369223611017, 0.3507931372522075]),
    ("AdamW", dict(lr=0.05, weight_decay=0.01), [1.3480201749080944, -1.8472164725529399, 0.35012399442676406]),
    ("RMSprop", dict(lr=0.01, momentum=0.5, centered=True), [1.1664419890786815, -1.6641709123714947, 0.18759267873649027]),
    ("RMSprop", dict(lr=0.01), [1.2768514992249174, -1.7753494456014602, 0.2904332263210434]),
    ("Adagrad", dict(lr=0.1, lr_decay=0.01, weight_decay=0.01), [1.2790485779247327, -1.777573814518693, 0.2923665076976776]),
    ("Adadelta", dict(lr=1.0, weight_decay=0.01), [1.490303513570793, -1.990300752388965, 0.4903257182987527]),
    ("Adamax", dict(lr=0.05, weight_decay=0.01), [1.3525047563518837, -1.8518430463324622, 0.3577497373617138]),
    ("Adamax", dict(lr=0.05, maximize=True), [1.6477974189545304, -2.1483237013485383, 0.6440720207980671]),
    ("ASGD", dict(lr=0.05), [1.0934831456966807, -1.4579775275955744, 0.3644943818988936]),
    ("Rprop", dict(lr=0.01), [1.4636, -1.9636, 0.46359999999999996]),
]

UNIMPLEMENTED = ["NAdam", "RAdam", "SparseAdam"]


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

    def test_reference_matches_oracle(self):
        try:
            import torch
        except ImportError:
            torch = None
        for name, kwargs, expected in REFERENCE_CASES:
            with self.subTest(optimizer=name, kwargs=kwargs):
                w = bt.tensor(INIT, dtype=bt.float64, requires_grad=True)
                opt = getattr(optim, name)([w], **kwargs)
                for _ in range(3):
                    opt.zero_grad()
                    (w * w).sum().backward()
                    opt.step()
                got = w.tolist()
                for a, b in zip(got, expected):
                    self.assertLess(abs(a - b), 1e-8, f"{name} {kwargs}: {got} != {expected}")
                if torch is not None:
                    tw = torch.tensor(INIT, dtype=torch.float64, requires_grad=True)
                    topt = getattr(torch.optim, name)([tw], **kwargs)
                    for _ in range(3):
                        topt.zero_grad()
                        (tw * tw).sum().backward()
                        topt.step()
                    tvals = [float(x) for x in tw.detach().tolist()]
                    for a, b in zip(got, tvals):
                        self.assertLess(abs(a - b), 1e-8, f"{name} {kwargs}: {got} != torch {tvals}")

    def test_unimplemented_optimizers_raise(self):
        for name in UNIMPLEMENTED:
            with self.subTest(optimizer=name):
                w = bt.tensor(INIT, dtype=bt.float64, requires_grad=True)
                opt = getattr(optim, name)([w])
                opt.zero_grad()
                (w * w).sum().backward()
                with self.assertRaises(NotImplementedError) as cm:
                    opt.step()
                msg = str(cm.exception).lower()
                self.assertIn("not implemented", msg)
                self.assertIn("not usable for training", msg)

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
