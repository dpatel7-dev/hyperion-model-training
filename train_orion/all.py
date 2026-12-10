"""Orion's two steps, one after the other, carrying on from where it got to. Both use the CPU's cores (not the
GPU), so they can run while Kepler and Phaethon use the GPU:

    routes    deliveries, vans that fill up, visit them all, warehouse picking (about 30-60 minutes)
    crews     a crew's day of jobs: who does what, and when (about 10-20 minutes)

    python3 train_orion/all.py              # everything (or the rest of it, after a stop)
    python3 train_orion/all.py --fresh      # forget what's done and start again

The studio (studio.py) starts this for you. It shares the CPU with Hermes, leaving a few cores for Kepler's and
Phaethon's helpers.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import steps  # noqa: E402
from common import lines  # noqa: E402
from common import buildoff  # noqa: E402
from common.cores import cores, limit_threads  # noqa: E402
from common.status import ORION_STAGES  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('orion'))
    ap.add_argument('--workers', type=int, default=max(1, (cores() - 6) // 2),
                    help='CPU cores to use (default: half of all but 6 that this machine lets us use; Hermes gets the other half)')
    ap.add_argument('--fresh', action='store_true')
    a = ap.parse_args(argv)
    limit_threads(1)                               # (one maths thread for each of its processes: they're many already)
    buildoff.ensure('orion')                       # (a line that builds off another: what it starts from)
    w = ['--workers', str(a.workers), '--out', a.out, '--resume']
    solver = bool(lines.settings('orion').get('solver'))                 # Aegis: then the route solver, on the GPU
    todo = [('routes', ['train_orion/train_es.py', '--then'] + w),
            ('crews', ['train_orion/train_es.py', '--kind', 'crew'] + w + (['--then'] if solver else []))]
    if solver:
        todo.append(('solver', ['train_aegis/orion_solver.py', '--out', a.out, '--resume']))
    return steps.run('orion', ORION_STAGES, todo, a.out, a.fresh, about=lines.name('orion'))


if __name__ == '__main__':
    sys.exit(main())
