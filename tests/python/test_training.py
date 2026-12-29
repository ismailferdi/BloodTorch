"""Integration tests: full training workflows through nn/optim."""
import unittest

import bloodtorch as bt
import bloodtorch.nn as nn
import bloodtorch.optim as optim


class TestTraining(unittest.TestCase):
    def test_linear_regression_sgd(self):
        bt.manual_seed(0)
        model = nn.Linear(2, 1)
        opt = optim.SGD(model.parameters(), lr=0.05)
        x = bt.tensor([[1.0, 2.0], [3.0, 4.0]])
        y = bt.tensor([[1.0], [2.0]])
        first = None
        for _ in range(200):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(x), y)
            if first is None:
                first = loss.item()
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), first * 0.25)

    def test_classifier_adam(self):
        bt.manual_seed(1)
        model = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 2))
        opt = optim.Adam(model.parameters(), lr=0.05)
        x = bt.randn(16, 3)
        y = bt.randint(0, 2, (16,))
        crit = nn.CrossEntropyLoss()
        for _ in range(100):
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.1)

    def test_state_dict_roundtrip(self):
        bt.manual_seed(2)
        m1 = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
        m2 = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
        sd = m1.state_dict()
        m2.load_state_dict(sd)
        x = bt.randn(4, 2)
        self.assertTrue(m1(x).allclose(m2(x), rtol=1e-6, atol=1e-6))

    def test_sequential_and_module_lists(self):
        model = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 2))
        params = list(model.named_parameters())
        self.assertEqual([n for n, _ in params], ["0.weight", "0.bias", "2.weight", "2.bias"])
        self.assertEqual(len(model.state_dict()), 4)
        self.assertEqual(len(model(x=None) if False else list(model.parameters())), 4)

    def test_embedding(self):
        emb = nn.Embedding(5, 3)
        idx = bt.tensor([[1, 2], [0, 4]], dtype=bt.int64)
        out = emb(idx)
        self.assertEqual(out.shape, (2, 2, 3))
        self.assertTrue(out[0, 0].allclose(emb.weight[1], rtol=1e-6, atol=1e-6))

    def test_dropout_eval(self):
        d = nn.Dropout(0.5)
        x = bt.ones(4, 4)
        d.train(False)
        self.assertTrue(d(x).allclose(x))
        d.train(True)
        y = d(x)
        self.assertEqual(y.shape, (4, 4))


if __name__ == "__main__":
    unittest.main()
