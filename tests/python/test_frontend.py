"""Python frontend unit tests. Run: PYTHONPATH=python python3 -m unittest discover -s tests/python"""
import math
import unittest

import bloodtorch as bt


class TestCreationAndMetadata(unittest.TestCase):
    def test_tensor_inference(self):
        a = bt.tensor([1.0, 2.0])
        self.assertEqual(a.shape, (2,))
        self.assertEqual(a.dtype, bt.float32)
        b = bt.tensor([1, 2, 3])
        self.assertEqual(b.dtype, bt.int64)
        self.assertEqual(b.tolist(), [1, 2, 3])
        c = bt.tensor([True, False])
        self.assertEqual(c.dtype, bt.bool)
        self.assertEqual(c.tolist(), [True, False])
        s = bt.tensor(3.5)
        self.assertEqual(s.shape, ())
        self.assertEqual(s.item(), 3.5)

    def test_nested_shape(self):
        a = bt.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertEqual(a.shape, (2, 3))
        self.assertEqual(a.strides, (3, 1))
        self.assertEqual(a.numel(), 6)
        self.assertEqual(a.ndim, 2)

    def test_factories(self):
        self.assertEqual(bt.zeros(2, 3).shape, (2, 3))
        self.assertEqual(bt.ones(2, 3).sum().item(), 6.0)
        self.assertEqual(bt.full((2, 2), 7, dtype=bt.int64).tolist(), [[7, 7], [7, 7]])
        self.assertEqual(bt.eye(3).tolist(), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.assertEqual(bt.arange(0, 5).dtype, bt.int64)
        self.assertEqual(bt.arange(0, 5).tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(bt.linspace(0, 1, 5).tolist(), [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(bt.zeros_like(bt.zeros(2, 2)).shape, (2, 2))
        self.assertEqual(bt.ones_like(bt.zeros(2, 2)).sum().item(), 4.0)

    def test_misc_api(self):
        self.assertTrue(bt.is_tensor(bt.zeros(1)))
        self.assertFalse(bt.is_tensor([1.0]))
        self.assertEqual(bt.get_default_dtype(), bt.float32)
        bt.set_default_dtype(bt.float64)
        bt.set_default_dtype(bt.float32)
        self.assertEqual(bt.as_tensor([1.0, 2.0]).tolist(), [1.0, 2.0])
        self.assertEqual(bt.empty(2, 2).shape, (2, 2))
        x = bt.tensor([[1.0, 2.0]], dtype=bt.float64)
        self.assertEqual(bt.zeros_like(x).tolist(), [[0.0, 0.0]])
        self.assertEqual(bt.ones_like(x).tolist(), [[1.0, 1.0]])
        self.assertEqual(bt.full_like(x, 3.0).tolist(), [[3.0, 3.0]])
        self.assertEqual(str(bt.device("cpu")), "cpu")
        self.assertTrue(bt.float is bt.float32 and bt.long is bt.int64 and bt.half is bt.float16)
        self.assertTrue(bt.cfloat is bt.complex64 and bt.cdouble is bt.complex128)

    def test_dtype_cast(self):
        a = bt.tensor([1.7, -2.9])
        i = a.long()
        self.assertEqual(i.dtype, bt.int64)
        self.assertEqual(i.tolist(), [1, -2])
        f = i.double()
        self.assertEqual(f.dtype, bt.float64)
        self.assertEqual(f.tolist(), [1.0, -2.0])


class TestOps(unittest.TestCase):
    def test_binary_and_broadcast(self):
        a = bt.tensor([[1.0, 2.0], [3.0, 4.0]])
        b = bt.tensor([10.0, 20.0])
        self.assertEqual((a + b).tolist(), [[11.0, 22.0], [13.0, 24.0]])
        self.assertEqual((a * 2).tolist(), [[2.0, 4.0], [6.0, 8.0]])
        self.assertEqual((2 - a).tolist(), [[1.0, 0.0], [-1.0, -2.0]])
        div = (a / b).tolist()
        self.assertAlmostEqual(div[0][0], 0.1, places=6)
        self.assertAlmostEqual(div[1][0], 0.3, places=6)
        self.assertAlmostEqual(div[1][1], 0.2, places=6)

    def test_reductions(self):
        a = bt.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertAlmostEqual(a.sum().item(), 21.0)
        self.assertEqual(a.sum(dim=0).tolist(), [5.0, 7.0, 9.0])
        self.assertEqual(a.sum(dim=1, keepdim=True).tolist(), [[6.0], [15.0]])
        self.assertAlmostEqual(a.mean().item(), 3.5)
        self.assertEqual(a.mean(dim=1).tolist(), [2.0, 5.0])
        self.assertAlmostEqual(a.prod().item(), 720.0)

    def test_views(self):
        a = bt.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertEqual(a.t().shape, (3, 2))
        self.assertEqual(a.t().tolist(), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        self.assertEqual(a.transpose(0, 1).shape, (3, 2))
        self.assertFalse(a.t().is_contiguous())
        self.assertTrue(a.t().contiguous().is_contiguous())
        self.assertEqual(a.reshape(3, 2).tolist(), [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        self.assertEqual(a.reshape(-1).tolist(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(a.unsqueeze(0).shape, (1, 2, 3))
        self.assertEqual(a.unsqueeze(0).squeeze().shape, (2, 3))
        self.assertEqual(a.permute(1, 0).tolist(), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
        self.assertEqual(a.flatten().tolist(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(a.expand(2, 2, 3).shape, (2, 2, 3))

    def test_indexing_and_cat(self):
        a = bt.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertEqual(a[0].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(a[:, 1].tolist(), [2.0, 5.0])
        self.assertEqual(a[0, 2].item(), 3.0)
        self.assertEqual(a[0:2, 1:3].tolist(), [[2.0, 3.0], [5.0, 6.0]])
        b = bt.tensor([[7.0, 8.0, 9.0]])
        self.assertEqual(bt.cat([a, b], 0).shape, (3, 3))
        self.assertEqual(bt.stack([a[0], a[1]], 0).shape, (2, 3))
        self.assertEqual(a.narrow(1, 1, 2).tolist(), [[2.0, 3.0], [5.0, 6.0]])
        parts = a.chunk(2, 1)
        self.assertEqual([p.tolist() for p in parts], [[[1.0, 2.0], [4.0, 5.0]], [[3.0], [6.0]]])
        parts2 = a.split([1, 2], 1)
        self.assertEqual(len(parts2), 2)

    def test_linear_algebra(self):
        a = bt.tensor([[1.0, 2.0], [3.0, 4.0]])
        b = bt.tensor([[5.0, 6.0], [7.0, 8.0]])
        self.assertEqual((a @ b).tolist(), [[19.0, 22.0], [43.0, 50.0]])
        self.assertEqual(bt.mm(a, b).tolist(), [[19.0, 22.0], [43.0, 50.0]])
        v = bt.tensor([1.0, 2.0])
        self.assertAlmostEqual(bt.dot(v, v).item(), 5.0)
        self.assertEqual(bt.matmul(a, v).tolist(), [5.0, 11.0])
        batched = bt.tensor([[[1.0, 0.0], [0.0, 1.0]], [[2.0, 0.0], [0.0, 2.0]]])
        self.assertEqual(bt.bmm(batched, batched).tolist(),
                         [[[1.0, 0.0], [0.0, 1.0]], [[4.0, 0.0], [0.0, 4.0]]])

    def test_unary_and_comparison(self):
        a = bt.tensor([-1.0, 0.0, 1.0])
        self.assertEqual(a.abs().tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(bt.relu(a).tolist(), [0.0, 0.0, 1.0])
        self.assertEqual((a > 0).tolist(), [False, False, True])
        self.assertEqual((a == 0).tolist(), [False, True, False])
        self.assertAlmostEqual(bt.exp(bt.tensor(0.0)).item(), 1.0)
        self.assertAlmostEqual(bt.sigmoid(bt.tensor(0.0)).item(), 0.5)
        self.assertAlmostEqual(bt.sqrt(bt.tensor(9.0)).item(), 3.0)


class TestAutograd(unittest.TestCase):
    def test_vertical_slice(self):
        x = bt.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = (x * x).sum()
        self.assertTrue(y.requires_grad)
        y.backward()
        self.assertEqual(x.grad.tolist(), [2.0, 4.0, 6.0])

    def test_composite_grad(self):
        x = bt.tensor([0.5, 1.5], dtype=bt.float64, requires_grad=True)
        y = bt.sin(x).exp().sum()
        y.backward()
        expected = [math.exp(math.sin(0.5)) * math.cos(0.5),
                    math.exp(math.sin(1.5)) * math.cos(1.5)]
        for g, e in zip(x.grad.tolist(), expected):
            self.assertAlmostEqual(g, e, places=6)

    def test_broadcast_and_matmul_grad(self):
        a = bt.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = bt.tensor([[10.0], [20.0]], requires_grad=True)
        (a + b).sum().backward()
        self.assertEqual(a.grad.tolist(), [2.0, 2.0, 2.0])
        self.assertEqual(b.grad.tolist(), [[3.0], [3.0]])
        m = bt.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        n = bt.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
        (m @ n).sum().backward()
        self.assertEqual(m.grad.tolist(), [[11.0, 15.0], [11.0, 15.0]])
        self.assertEqual(n.grad.tolist(), [[4.0, 4.0], [6.0, 6.0]])

    def test_no_grad_and_detach(self):
        x = bt.tensor([2.0], requires_grad=True)
        with bt.no_grad():
            y = x * x
        self.assertFalse(y.requires_grad)
        self.assertTrue(y.is_leaf)
        z = (x * x)
        self.assertFalse(z.detach().requires_grad)
        self.assertTrue(z.requires_grad)

    def test_autograd_module_apis(self):
        x = bt.tensor([2.0], requires_grad=True)
        with bt.enable_grad():
            y = (x * x).sum()
        with bt.inference_mode():
            z = x * x
        self.assertFalse(z.requires_grad)
        g = bt.autograd.grad(y, x)
        self.assertEqual(g[0].tolist(), [4.0])
        y2 = (x * x).sum()
        bt.autograd.backward(y2)
        self.assertEqual(x.grad.tolist(), [8.0])
        with bt.set_grad_enabled(False):
            w = x * x
        self.assertFalse(w.requires_grad)

    def test_gradient_accumulation(self):
        x = bt.tensor([2.0, 3.0], requires_grad=True)
        y = (x * x).sum()
        y.backward()
        y.backward()
        self.assertEqual(x.grad.tolist(), [8.0, 12.0])

    def test_inplace_and_views(self):
        a = bt.tensor([1.0, 2.0, 3.0], dtype=bt.float64)
        a.add_(1.0)
        self.assertEqual(a.tolist(), [2.0, 3.0, 4.0])
        a.mul_(bt.tensor([2.0, 2.0, 2.0], dtype=bt.float64))
        self.assertEqual(a.tolist(), [4.0, 6.0, 8.0])
        v = a[0:2]
        v.fill_(9.0)
        self.assertEqual(a.tolist(), [9.0, 9.0, 8.0])
        c = bt.zeros(2, 2, dtype=bt.float64)
        c.copy_(bt.tensor([1.0, 2.0], dtype=bt.float64))
        self.assertEqual(c.tolist(), [[1.0, 2.0], [1.0, 2.0]])
        c.zero_()
        self.assertEqual(c.tolist(), [[0.0, 0.0], [0.0, 0.0]])

    def test_inplace_autograd_guards(self):
        x = bt.tensor([1.0, 2.0], dtype=bt.float64, requires_grad=True)
        with self.assertRaises(bt.BloodTorchError):
            x.add_(1.0)
        z = x * 2.0
        w = z * z
        z.mul_(3.0)  # bumps version of z's storage
        with self.assertRaises(bt.BloodTorchError) as cm:
            w.sum().backward()
        self.assertEqual(cm.exception.code, -23)

    def test_finite_differences(self):
        def f(vals):
            t = bt.tensor(vals, dtype=bt.float64)
            return (t * t).exp().sum().item()
        x = bt.tensor([0.7, -1.2], dtype=bt.float64, requires_grad=True)
        ((x * x).exp().sum()).backward()
        analytic = x.grad.tolist()
        eps = 1e-6
        for i in range(2):
            vals = [0.7, -1.2]
            vp = list(vals)
            vm = list(vals)
            vp[i] += eps
            vm[i] -= eps
            num = (f(vp) - f(vm)) / (2 * eps)
            self.assertAlmostEqual(analytic[i], num, places=5)

    def test_training_step(self):
        torch = __import__("bloodtorch")
        w = bt.tensor([[0.5], [-0.25]], requires_grad=True)
        x = bt.tensor([[1.0, 2.0], [3.0, 4.0]])
        y = bt.tensor([[1.0], [2.0]])
        for _ in range(200):
            pred = x @ w
            loss = ((pred - y) ** 2).mean()
            loss.backward()
            g = w.grad
            w = (w - 0.05 * g).detach()
            w.requires_grad_(True)
        self.assertLess(loss.item(), 1e-2)


if __name__ == "__main__":
    unittest.main()
