"""The crowd (a whole generation at once, on the GPU or the CPU) gives exactly the scores of hermes.es.evaluate."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import crowd  # noqa: E402
from common.paths import repo  # noqa: E402

repo('hermes')
import hyperion_engine  # noqa: E402
from hermes.es import evaluate  # noqa: E402
from hermes.policy import Pilot  # noqa: E402
from hermes.skills import SKILLS, set_like, sizes  # noqa: E402

try:
    import torch  # noqa: F401
    TORCH = True
except ImportError:
    TORCH = False


class Crowd(unittest.TestCase):
    def tearDown(self):
        set_like({})

    def crowd_of(self, skill, n=3, hidden=None, seed=1):
        shape = sizes(skill) if not hidden else (sizes(skill)[0],) + tuple(hidden) + (sizes(skill)[-1],)
        pilot = Pilot(shape, seed=seed)
        r = np.random.default_rng(seed)
        thetas = pilot.flat().astype(np.float64)[None, :] + 0.05 * r.standard_normal((n, pilot.flat().size))
        return pilot, thetas

    def check(self, backend, skills=None, worlds=3, explore=True, hidden=None):
        eng = hyperion_engine.Engine('numpy')
        for skill in skills or sorted(SKILLS):
            wind = 1.0 if skill == 'lander' else 0.0
            pilot, thetas = self.crowd_of(skill, hidden=hidden)
            want = [evaluate(pilot, eng, th, worlds, 11, wind, explore=explore, skill=skill)[0] for th in thetas]
            c = crowd.Crowd(skill, pilot.sizes, worlds=worlds, wind=wind, backend=backend, device='cpu' if backend == 'gpu' else None)
            got = c.scores(thetas, 11, explore=explore)
            self.assertEqual(list(got), want, '%s on %s' % (skill, backend))     # exactly, not nearly
            if skill == 'lander':
                self.assertEqual(len(c.landed), len(thetas))

    def test_cpu_crowd_is_exactly_evaluate(self):
        self.check('cpu')

    def test_cpu_crowd_without_trying_things(self):
        self.check('cpu', skills=['sorting', 'lander', 'battery'], explore=False)

    def test_wider_worlds_and_pilots(self):
        set_like({'mean_out': [-15, 38], 'tau': [6, 24]})
        self.check('cpu', skills=['home'], hidden=[96, 96])

    @unittest.skipUnless(TORCH, 'needs torch')
    def test_torch_crowd_is_exactly_evaluate(self):
        self.check('gpu', worlds=4)                 # (the torch maths; on the CPU here, the same code runs on the GPU)

    @unittest.skipUnless(TORCH, 'needs torch')
    def test_torch_wide_pilots(self):
        self.check('gpu', skills=['sorting', 'ev'], hidden=[512, 512])

    def test_random_draws_go_to_every_pilot(self):
        rng = crowd.TiledRNG(np.random.default_rng(5), 4, 3)
        x = rng.random(12)
        self.assertEqual(list(x[:4]), list(x[4:8]))
        self.assertEqual(list(np.random.default_rng(5).random(4)), list(x[:4]))
        y = rng.normal(0, 1, (7, 12))
        self.assertTrue(np.array_equal(y[:, :4], y[:, 8:]))
        self.assertEqual(rng.integers(0, 10, (2, 5)).shape, (2, 5))          # (a draw not by world: as it is)
        with self.assertRaises(NotImplementedError):
            rng.uniform(np.zeros(12), np.ones(12), 12)


if __name__ == '__main__':
    unittest.main()


class SameLearning(unittest.TestCase):
    def test_crowd_es_learns_exactly_like_the_cores(self):
        import multiprocessing as mp
        sys.argv = sys.argv[:1]
        from train_hermes import train_es as T
        skill, worlds = 'battery', 3
        a, b = Pilot(sizes(skill), seed=2), Pilot(sizes(skill), seed=2)
        es1 = T.ParallelES(a, 4, 0.05, 0.03, seed=9, skill=skill)
        es2 = T.CrowdES(b, 4, 0.05, 0.03, seed=9, skill=skill)
        flyer = crowd.Crowd(skill, b.sizes, worlds=worlds, backend='cpu')
        with mp.Pool(2, initializer=T._init, initargs=(skill, {}, None, 0.0)) as pool:
            for g in range(3):
                x = es1.generation_on(pool, worlds, 100 + g)
                y = es2.generation_crowd(flyer, 100 + g)
                self.assertEqual(x, y)
        self.assertTrue(np.array_equal(es1.theta, es2.theta))
