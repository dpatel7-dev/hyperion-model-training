"""Hyperion's int8 maths in PyTorch rounds exactly like hyperion_engine (numpy) does."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.hyperion_quant import FakeInt8Linear, int8_cols, int8_rows, q_cols, q_rows, qmm  # noqa: E402
from common.paths import repo  # noqa: E402

repo('kepler')
import hyperion_engine as he  # noqa: E402


class Quant(unittest.TestCase):
    def test_same_rounding_as_the_engine(self):
        r = np.random.default_rng(0)
        x = r.normal(0, 1, (7, 33)).astype(np.float32)
        w = r.normal(0, 0.1, (33, 5)).astype(np.float32)
        qa, sa = he.quantize(x, axis=1)
        qb, sb = he.quantize(w, axis=0)
        self.assertTrue(np.allclose(q_rows(torch.tensor(x)).numpy(), qa * sa, atol=1e-6))
        self.assertTrue(np.allclose(q_cols(torch.tensor(w)).numpy(), qb * sb, atol=1e-6))
        self.assertTrue(np.allclose(qmm(torch.tensor(x), torch.tensor(w)).numpy(), he.Engine('numpy').mm(x, w), atol=1e-5))
        q, s = int8_cols(torch.tensor(w))
        self.assertTrue(np.array_equal(q, qb) and np.allclose(s, sb.ravel()))
        q, s = int8_rows(torch.tensor(x))
        self.assertTrue(np.array_equal(q, qa) and np.allclose(s, sa.ravel()))

    def test_gradients_pass_through(self):
        x = torch.randn(4, 8, requires_grad=True)
        q_rows(x).sum().backward()
        self.assertTrue(torch.allclose(x.grad, torch.ones_like(x)))

    def test_fake_linear(self):
        lin = torch.nn.Linear(16, 4, bias=False)
        f = FakeInt8Linear(lin)
        x = torch.randn(3, 16)
        with torch.no_grad():
            a = f(x)
            b = f(x)                                           # the second time from the cache
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.allclose(a, qmm(x, lin.weight.t()), atol=1e-6))


if __name__ == '__main__':
    unittest.main()
