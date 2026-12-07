"""Hermes and Orion train over several processes, and save files their own train.py --resume carries on from."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_hermes import train_es as th  # noqa: E402
from train_orion import train_es as to  # noqa: E402


class Parallel(unittest.TestCase):
    def test_hermes(self):
        with tempfile.TemporaryDirectory() as d:
            th.main(['--skill', 'sorting', '--generations', '2', '--every', '1', '--pairs', '2', '--worlds', '2', '--workers', '2', '--out', d])
            from hermes.policy import Pilot
            p, extra = Pilot.load(os.path.join(d, 'hermes-sorting.npz'))
            self.assertEqual(extra['skill'], 'sorting')
            self.assertTrue(os.path.exists(os.path.join(d, 'hermes-sorting.npz.es.npz')))

    def test_orion(self):
        with tempfile.TemporaryDirectory() as d:
            to.main(['--generations', '2', '--every', '1', '--pairs', '2', '--maps', '4', '--workers', '2', '--out', d])
            from orion.policy import Dispatcher
            dd, extra = Dispatcher.load(os.path.join(d, 'orion.npz'))
            self.assertEqual(extra['generation'] in (1, 2), True)
            self.assertTrue(np.isfinite(dd.flat()).all())


if __name__ == '__main__':
    unittest.main()
