"""RNG frontend tests (statistical and reproducibility checks)."""
import unittest

import bloodtorch as bt


class TestRNG(unittest.TestCase):
    def test_manual_seed_reproducible(self):
        bt.manual_seed(1234)
        a = bt.rand(10).tolist()
        bt.manual_seed(1234)
        b = bt.rand(10).tolist()
        self.assertEqual(a, b)
        bt.manual_seed(99)
        c = bt.rand(10).tolist()
        self.assertNotEqual(a, c)
        s = bt.seed()
        self.assertIsInstance(s, int)
        d = bt.rand(10).tolist()
        bt.manual_seed(s)
        e = bt.rand(10).tolist()
        self.assertEqual(d, e)

    def test_rand_range_and_mean(self):
        bt.manual_seed(1)
        v = bt.rand(20000).tolist()
        self.assertTrue(all(0.0 <= x < 1.0 for x in v))
        mean = sum(v) / len(v)
        self.assertGreater(mean, 0.48)
        self.assertLess(mean, 0.52)

    def test_randn_statistics(self):
        bt.manual_seed(2)
        v = bt.randn(20000).tolist()
        mean = sum(v) / len(v)
        var = sum(x * x for x in v) / len(v) - mean * mean
        self.assertLess(abs(mean), 0.05)
        self.assertGreater(var, 0.9)
        self.assertLess(var, 1.1)

    def test_normal_and_like(self):
        bt.manual_seed(3)
        t = bt.normal(2.0, 0.5, size=(5000,))
        mean = sum(t.tolist()) / 5000
        self.assertGreater(mean, 1.9)
        self.assertLess(mean, 2.1)
        self.assertEqual(bt.rand_like(bt.zeros(2, 3)).shape, (2, 3))
        self.assertEqual(bt.randn_like(bt.zeros(2, 3)).shape, (2, 3))

    def test_randint_bernoulli_randperm(self):
        bt.manual_seed(4)
        r = bt.randint(-2, 5, (5000,)).tolist()
        self.assertTrue(all(-2 <= x < 5 for x in r))
        for k in range(-2, 5):
            self.assertGreater(r.count(k), 300)
        b = bt.bernoulli(bt.zeros(5000), 0.25).tolist()
        self.assertGreater(sum(1 for x in b if x == 1.0), 1100)
        self.assertLess(sum(1 for x in b if x == 1.0), 1400)
        p = bt.randperm(50).tolist()
        self.assertEqual(sorted(p), list(range(50)))


if __name__ == "__main__":
    unittest.main()
