"""Two processes writing one job's status at once (Kepler-Aegis's trading base and its quant, December 11) must
not crash each other: each writes its own temporary file before swapping it in."""
import multiprocessing
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.status import Status  # noqa: E402


def _write_many(root, n):
    s = Status('kepler', ['learning', 'trading base', 'quant'], root=root)
    for i in range(n):
        s.update(step=i, force=True)


class TwoWriters(unittest.TestCase):
    def test_two_processes_writing_one_status(self):
        with tempfile.TemporaryDirectory() as root:
            ctx = multiprocessing.get_context('fork' if sys.platform != 'win32' else 'spawn')
            ps = [ctx.Process(target=_write_many, args=(root, 400)) for _ in range(2)]
            for p in ps:
                p.start()
            for p in ps:
                p.join(60)
            self.assertEqual([p.exitcode for p in ps], [0, 0])
            self.assertEqual([f for f in os.listdir(root) if f.endswith('.tmp')], [])


if __name__ == '__main__':
    unittest.main()
