"""Kepler in PyTorch is Kepler: the same answers as Kepler's own numpy model, before and after export; it learns."""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402

repo('kepler')
import hyperion_engine as he  # noqa: E402
from kepler import tasks  # noqa: E402
from kepler.model import Kepler  # noqa: E402
from train_kepler.model_torch import KeplerTorch  # noqa: E402
from train_kepler.train_torch import Questions, exactly_right  # noqa: E402

CFG = {'vocab': len(tasks.CHARS), 'ctx': 64, 'dim': 32, 'heads': 2, 'layers': 2, 'ff': 64}


class SameModel(unittest.TestCase):
    def test_the_same_numbers_as_numpy(self):
        k = Kepler(CFG, seed=3)
        t = KeplerTorch(CFG).load_numpy(k.p)
        ids = np.random.default_rng(0).integers(0, CFG['vocab'], (2, 20))
        want = k.forward(he.Engine('numpy'), ids)
        with torch.no_grad():
            got = t(torch.tensor(ids)).numpy()
        self.assertLess(np.abs(got - want).max(), 1e-3 * max(1.0, np.abs(want).max()))

    def test_export_runs_the_same_in_kepler(self):
        t = KeplerTorch(CFG, seed=4)
        with tempfile.TemporaryDirectory() as d:
            path = t.export(os.path.join(d, 'k.hyp.npz'), {'step': 1})
            k, extra = Kepler.load(path)
        self.assertEqual(extra, {'step': 1})
        self.assertTrue(k.q)                                   # the int8 weights are used as they are
        ids = np.random.default_rng(1).integers(0, CFG['vocab'], (2, 16))
        want = k.forward(he.Engine('numpy'), ids)
        with torch.no_grad():
            got = t(torch.tensor(ids)).numpy()
        self.assertLess(np.abs(got - want).max(), 1e-3 * max(1.0, np.abs(want).max()))

    def test_it_learns(self):
        torch.manual_seed(0)
        t = KeplerTorch(dict(CFG, ctx=160))
        opt = torch.optim.AdamW(t.parameters(), lr=3e-3)
        data = iter(Questions(8, 160, 'money', 0))
        losses = []
        for _ in range(30):
            x, y, m = next(data)
            logits = t(x)
            nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction='none')
            loss = (nll * m.reshape(-1)).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        self.assertLess(np.mean(losses[-5:]), np.mean(losses[:5]) * 0.8)
        acc, seen = exactly_right(t.eval(), 160, 5, n=4)
        self.assertTrue(0 <= acc <= 1 and len(seen) == 2)


if __name__ == '__main__':
    unittest.main()
