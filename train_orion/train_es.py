"""Train Orion's dispatcher on a computer with many cores: the same learning as Orion's own train.py (evolution
strategies, Hyperion's exact int8 maths), with the crowd of dispatchers spread over every core, and more of it.

    python3 train_orion/train_es.py                       # a mix of every kind of job, 20 stops a map
    python3 train_orion/train_es.py --stops 30 --generations 1000

It saves out/orion/orion.npz (and its .es.npz), which Orion's train.py --resume carries on from (on the Arty,
and with --places, on your own town).
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402

repo('orion')
import hyperion_engine  # noqa: E402
from orion.es import ES, gain, ranks  # noqa: E402
from orion.policy import Dispatcher, drive  # noqa: E402
from orion.routes import KINDS, cost, maps, nearest  # noqa: E402

_W = {}


def _init():
    _W['d'] = Dispatcher()
    _W['eng'] = hyperion_engine.Engine('numpy')


def _score(job):
    flat, count, n, kind, seed = job
    ms = maps(count, n, kind, seed)
    base = [cost(m, nearest(m)) for m in ms]
    return gain(ms, drive(_W['d'], _W['eng'], ms, _W['d'].weights(flat)), base)


class ParallelES(ES):
    def generation_on(self, pool, count, n, kind, seed):
        eps = self.rng.standard_normal((self.pairs, self.theta.size))
        jobs = [(self.theta + sign * self.sigma * e, count, n, kind, seed) for e in eps for sign in (1, -1)]
        scores = pool.map(_score, jobs)
        r = ranks(scores).reshape(self.pairs, 2)
        grad = ((r[:, 0] - r[:, 1])[:, None] * eps).sum(0) / (self.pairs * self.sigma)
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        self.theta += self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
        self.d.set_flat(self.theta)
        return float(np.mean(scores))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--generations', type=int, default=600)
    ap.add_argument('--pairs', type=int, default=24)
    ap.add_argument('--maps', type=int, default=48)
    ap.add_argument('--stops', type=int, default=20)
    ap.add_argument('--kind', default='all', choices=KINDS + ('all',))
    ap.add_argument('--sigma', type=float, default=0.05)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--every', type=int, default=25)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--out', default='out/orion')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, 'orion.npz')
    d, start, best = Dispatcher(seed=args.seed), 0, -1.0
    if args.resume and os.path.exists(out):
        d, extra = Dispatcher.load(out)
        start, best = extra.get('generation', 0), extra.get('best', -1.0)
    es = ParallelES(d, args.pairs, args.sigma, args.lr, seed=args.seed + start)
    if args.resume and os.path.exists(out + '.es.npz'):
        es.load_state(np.load(out + '.es.npz'))
    eng = hyperion_engine.Engine('numpy')
    held = maps(128, args.stops, args.kind, seed=10 ** 6)
    print('Orion: %d dispatchers a generation, %d maps of %d stops (%s), on %d cores' % (2 * args.pairs, args.maps, args.stops, args.kind, args.workers), flush=True)
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init) as pool:
        for g in range(start, args.generations):
            crowd = es.generation_on(pool, args.maps, args.stops, args.kind, args.seed * 100003 + g)
            if (g + 1) % args.every == 0 or g + 1 == args.generations:
                held_gain = gain(held, drive(d, eng, held))
                print('generation %5d  crowd %+5.1f%%  dispatcher %+5.1f%% shorter than nearest-stop  (%.0f min)'
                      % (g + 1, 100 * crowd, 100 * held_gain, (time.time() - t0) / 60), flush=True)
                if held_gain > best:
                    best = held_gain
                    d.save(out, {'generation': g + 1, 'best': best, 'backend': 'numpy (hyperion-model-training)', 'kind': args.kind, 'stops': args.stops})
                    np.savez(out + '.es.npz', **es.state())
    print('saved %s (%+.1f%% shorter than the nearest-stop rule)' % (out, 100 * best))


if __name__ == '__main__':
    main()
