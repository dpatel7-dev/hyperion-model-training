"""Hermes's skills, one after the other, carrying on from where it got to. They use the CPU's cores (not the GPU),
so they run alongside Kepler and Phaethon:

    home  battery  robot  sorting  lander        (Primal; each: copy the ordinary rule, then evolution strategies)
    ... ev  building                              (Nyx adds an electric car's charging and an office's heating and cooling)

    python3 train_hermes/all.py              # every skill (or the rest of them, after a stop)
    python3 train_hermes/all.py --fresh      # forget what's done and start again

The studio (studio.py) starts this for you. It shares the CPU with Orion, leaving a few cores for Kepler's and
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
from common.status import HERMES_STAGES  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('hermes'))
    ap.add_argument('--workers', type=int, default=max(1, (cores() - 6) // 2),
                    help='CPU cores to use (default: half of all but 6; Orion gets the other half)')
    ap.add_argument('--fresh', action='store_true')
    a = ap.parse_args(argv)
    # many processes on the cores, one maths thread each; or, flown on the GPU, one process with a few threads
    limit_threads(max(2, cores() // 6) if lines.settings('hermes').get('gpu') else 1)
    buildoff.ensure('hermes')                       # (a line that builds off another: what it starts from)
    w = ['--workers', str(a.workers), '--out', a.out, '--resume', '--then']
    return steps.run('hermes', HERMES_STAGES, [(skill, ['train_hermes/train_es.py', '--skill', skill] + w)
                                               for skill in HERMES_STAGES], a.out, a.fresh, about=lines.name('hermes'))


if __name__ == '__main__':
    sys.exit(main())
