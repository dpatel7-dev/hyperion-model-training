"""Aegis's GPU models: Orion-Aegis's route solver and Kepler-Aegis's quant (tiny versions, on the CPU)."""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import torch
    TORCH = True
except ImportError:
    TORCH = False


@unittest.skipUnless(TORCH, 'needs torch')
class Solver(unittest.TestCase):
    def setUp(self):
        from train_aegis import orion_solver as S
        self.S = S
        torch.manual_seed(0)
        self.model = S.Solver(dim=32, layers=1, heads=4)

    def test_routes_follow_orions_rules_and_cost(self):
        S = self.S
        for kind in ('tsp', 'cvrp', 'deliveries', 'warehouse'):
            maps = S.make_maps(3, 8, kind, 5)
            b = S.batch_of(maps, 'cpu')
            with torch.no_grad():
                total, logp, routes = S.rollout(self.model, b, 4)
            for i, m in enumerate(maps):
                for k in range(4):
                    r = S.tidy_route(routes[i, k].tolist())
                    self.assertIsNone(m.check(r, allow_missing=True), (kind, r))
                    self.assertAlmostEqual(float(total[i, k]), S.cost(m, r), places=3)       # its cost is Orion's cost

    def test_solve_gives_an_allowed_route(self):
        S = self.S
        for kind in ('cvrp', 'deliveries'):
            m = S.make_maps(1, 10, kind, 9)[0]
            r, c = S.solve(self.model, m)
            self.assertIsNone(m.check(r, allow_missing=True))
            self.assertAlmostEqual(c, S.cost(m, r))

    def test_learning_runs_and_saves(self):
        S = self.S
        out = tempfile.mkdtemp()
        try:
            S.main(['--steps', '3', '--batch', '4', '--stops', '6', '--kinds', 'tsp,cvrp', '--dim', '32', '--layers', '1',
                    '--heads', '4', '--every', '3', '--out', out, '--device', 'cpu'])
            model, z = S.load(os.path.join(out, 'solver.pt'))
            self.assertEqual(z['step'], 3)
        finally:
            shutil.rmtree(out, ignore_errors=True)


@unittest.skipUnless(TORCH, 'needs torch')
class Quant(unittest.TestCase):
    def setUp(self):
        from train_aegis import kepler_quant as Q
        self.Q = Q
        torch.manual_seed(0)
        self.model = Q.Quant(dim=32, layers=2, heads=4, window=16)

    def test_shares_add_up_and_never_see_tomorrow(self):
        Q = self.Q
        g = torch.Generator().manual_seed(1)
        r, v = Q.made_up(3, 5, 16 + Q.HORIZON + 40, g, 'cpu')
        f = Q.features(r, v)
        self.model.eval()
        w = self.model(f[:, :, -16:])
        self.assertTrue(bool((w.abs().sum(-1) <= 1 + 1e-5).all()))
        r2 = r.clone()
        r2[:, :, -1] += 0.3                                             # change only the last day
        f2 = Q.features(r2, v)
        self.assertTrue(torch.allclose(f[:, :, :-1], f2[:, :, :-1]))   # nothing before it changes
        pr, _ = Q.trade(self.model, f[:, :, 40:], r[:, :, 40:], 16, 0.0005)
        self.assertEqual(tuple(pr.shape), (3, Q.HORIZON))

    def test_masked_markets_get_nothing(self):
        x = torch.randn(2, 4, 16, self.Q.FEATS)
        mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
        w = self.model.eval()(x, mask)
        self.assertEqual(float(w[0, 2:].abs().sum()), 0.0)

    def test_learning_on_your_markets(self):
        Q = self.Q
        out = tempfile.mkdtemp()
        try:
            prices = os.path.join(out, 'prices')
            os.makedirs(prices)
            rng = np.random.default_rng(0)
            for name in ('alpha', 'beta', 'gamma'):
                p = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 260)))
                with open(os.path.join(prices, name + '.csv'), 'w') as fh:
                    fh.write('date,close,volume\n' + ''.join('2025-%03d,%.4f,%d\n' % (i, x, 1000 + i) for i, x in enumerate(p)))
            Q.main(['--steps', '2', '--real-steps', '2', '--batch', '3', '--assets', '3', '--window', '16', '--dim', '32',
                    '--layers', '2', '--heads', '4', '--every', '2', '--csv', prices, '--out', out, '--device', 'cpu'])
            model, z = Q.load(os.path.join(out, 'quant.pt'))
            self.assertIn('real', z['extra'])
            self.assertEqual(set(z['extra']['real']), {'quant', 'equal', 'momentum', 'markets', 'from', 'to'})
            closes = {n: list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 40)))) for n in ('a', 'b')}
            shares = Q.allocate(model, closes)
            self.assertLessEqual(sum(abs(x) for x in shares.values()), 1.0001)
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
