"""The cores a container really lets us use (not the whole machine's), and keeping each job's threads in its share.

Aegis's first start on a B200 pod: os.cpu_count() said 192 (the host), the pod may use 23, so Orion started 93
processes with 64 threads each, and everything (the GPU too) waited.
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import cores as C  # noqa: E402


class Cores(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='cores-')

    def write(self, name, text):
        p = os.path.join(self.d, name)
        with open(p, 'w') as f:
            f.write(text)
        return p

    def test_a_containers_limit_wins_over_the_hosts_cores(self):
        v2 = self.write('cpu.max', '2325000 100000\n')
        with mock.patch('os.cpu_count', return_value=192), mock.patch('os.sched_getaffinity', return_value=set(range(192)), create=True):
            self.assertEqual(C.quota(v2, ('/nope', '/nope')), 23.25)
            self.assertEqual(C.cores(v2, ('/nope', '/nope')), 23)

    def test_no_limit_and_the_older_kind_of_limit(self):
        free = self.write('cpu.max', 'max 100000\n')
        self.assertIsNone(C.quota(free, ('/nope', '/nope')))
        q, p = self.write('quota', '400000'), self.write('period', '100000')
        self.assertEqual(C.quota('/nope', (q, p)), 4.0)
        with mock.patch('os.cpu_count', return_value=64), mock.patch('os.sched_getaffinity', return_value=set(range(64)), create=True):
            self.assertEqual(C.cores('/nope', (q, p)), 4)
            self.assertEqual(C.cores(free, ('/nope', '/nope')), 64)
        never = self.write('tiny', '20000 100000\n')                 # a fifth of a core is still one
        self.assertEqual(C.cores(never, ('/nope', '/nope')), 1)

    def test_threads_are_limited_unless_the_person_said_otherwise(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(C.limit_threads(3), 3)
            self.assertEqual({os.environ[k] for k in C.THREAD_VARS}, {'3'})
        with mock.patch.dict(os.environ, {'OMP_NUM_THREADS': '8'}, clear=True):
            self.assertEqual(C.limit_threads(1), 8)
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'], '1')

    def test_the_runners_use_it(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for rel in ('train_orion/all.py', 'train_hermes/all.py', 'train_kepler/all.py', 'train_orion/train_es.py', 'train_hermes/train_es.py',
                    'train_kepler/train_torch.py'):
            with open(os.path.join(here, rel)) as f:
                text = f.read()
            self.assertNotIn('os.cpu_count()', text, rel)
            self.assertIn('cores()', text, rel)


if __name__ == '__main__':
    unittest.main()
