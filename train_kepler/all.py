"""Kepler's two steps, one after the other, carrying on from where it got to:

    learning        the calculator half: the transformer that writes programs (on the GPU, 2-3 hours)
    trading base    the quant half: what markets in different moods look like, from made-up ones (the CPU,
                    a couple of minutes)

    python3 train_kepler/all.py            # everything (or the rest of it, after a stop)
    python3 train_kepler/all.py --fresh    # forget what's done and start again

The studio (studio.py) starts this for you.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import steps  # noqa: E402
from common import lines  # noqa: E402
from common import buildoff  # noqa: E402
from common.cores import cores, limit_threads  # noqa: E402
from common.status import KEPLER_STAGES  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('kepler'))
    ap.add_argument('--workers', type=int, default=4, help='processes making practice questions for the GPU')
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--markets', help='Aegis: a folder of your markets\' prices for the quant (one CSV each: date,close[,volume])')
    a = ap.parse_args(argv)
    limit_threads(max(2, cores() // 6))            # (its GPU work needs few CPU threads: the cores are shared)
    buildoff.ensure('kepler')                       # (a line that builds off another: what it starts from)

    def learning():
        cmd = ['train_kepler/train_torch.py', '--workers', str(a.workers), '--out', a.out]
        if os.path.exists(os.path.join(a.out, 'last.pt')):
            cmd.append('--resume')
        return cmd
    quant = bool(lines.settings('kepler').get('quant'))                  # Aegis: then the quant, on the GPU
    todo = [('learning', learning), ('trading base', ['train_kepler/trading_base.py', '--out', a.out] + (['--then'] if quant else []))]
    if quant:
        todo.append(('quant', ['train_aegis/kepler_quant.py', '--out', a.out, '--resume'] + (['--csv', a.markets] if a.markets else [])))
    return steps.run('kepler', KEPLER_STAGES, todo, a.out, a.fresh, about=lines.name('kepler'))


if __name__ == '__main__':
    sys.exit(main())
