"""Train Orion's dispatchers on a computer with many cores: the same learning as Orion's own train.py (evolution
strategies, Hyperion's exact int8 maths), with the crowd of dispatchers spread over every core, and more of it.

    python3 train_orion/train_es.py                       # routes: a mix of every kind of job, 20 stops a map
    python3 train_orion/train_es.py --stops 30 --generations 1000
    python3 train_orion/train_es.py --kind crew           # a crew's day of jobs (plan.py jobs)

It saves out/orion/orion.npz (routes) or out/orion/crew.npz (crews), each with its .es.npz. Copy them into
Orion's runs/orion/: plan.py uses them, and train.py --resume carries on from them (on the Arty, and with
--places, on your own town).
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common import buildoff, lines  # noqa: E402
from common.cores import cores  # noqa: E402
from common.status import ORION_STAGES, Status  # noqa: E402

repo('orion')
import hyperion_engine  # noqa: E402
from orion.es import ES, gain, ranks  # noqa: E402
from orion.policy import Dispatcher, drive  # noqa: E402
from orion.routes import KINDS, cost, maps, nearest  # noqa: E402

_W = {}


def _init(hidden=32):
    _W['d'] = Dispatcher(hidden=hidden)
    _W['eng'] = hyperion_engine.Engine('numpy')


def _init_crew(hidden=32, company=None):
    from orion.crew import Crew
    _W['c'] = Crew(hidden=hidden)
    _W['eng'] = hyperion_engine.Engine('numpy')
    _W['company'] = company


def day(seed, company=None):
    """A made-up day of jobs. With company (Nyx), some of them are a company's: many people, many jobs."""
    from orion.crew import made_up
    if company:
        r = np.random.default_rng([seed, 7])
        if r.random() < company['share']:
            return made_up(seed, int(r.integers(company['people'][0], company['people'][1] + 1)),
                           int(r.integers(company['jobs'][0], company['jobs'][1] + 1)))
    return made_up(seed)


def _score_crew(job):
    from orion.crew import plan, value
    flat, seeds = job
    days = [day(s, _W.get('company')) for s in seeds]
    return float(np.mean([value(w, q) for w, q in zip(days, plan(days, _W['c'], _W['eng'], _W['c'].weights(flat)))]))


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
    ap.add_argument('--generations', type=int, default=None, help='the line\'s (Primal: 600 for routes, 300 for crews)')
    ap.add_argument('--pairs', type=int, default=None, help='the line\'s (Primal: 24)')
    ap.add_argument('--maps', type=int, default=None, help='maps (or made-up days, for crews) each try is scored on (Primal: 48)')
    ap.add_argument('--stops', type=int, default=None, help='stops a map (Primal: 20, Nyx: 25)')
    ap.add_argument('--hidden', type=int, default=None, help='the dispatcher\'s hidden layer (Primal: 32, Nyx: 96)')
    ap.add_argument('--kind', default='all', choices=KINDS + ('all', 'crew'))
    ap.add_argument('--sigma', type=float, default=None, help='0.05 for routes, 0.03 for crews')
    ap.add_argument('--lr', type=float, default=None, help='0.02 for routes, 0.004 for crews')
    ap.add_argument('--every', type=int, default=None, help='check every this many generations (25; crews 10)')
    ap.add_argument('--workers', type=int, default=cores())
    ap.add_argument('--out', default=lines.out('orion'))
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--then', action='store_true', help=argparse.SUPPRESS)       # (more steps follow: all.py)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    crews = args.kind == 'crew'
    L = lines.settings('orion')['crews' if crews else 'routes']
    args.generations = args.generations or L['generations']
    args.pairs = args.pairs or L['pairs']
    args.maps = args.maps or L['maps']
    args.stops = args.stops or lines.settings('orion')['routes']['stops']
    args.hidden = args.hidden or L['hidden']
    args.sigma = args.sigma if args.sigma is not None else 0.03 if crews else 0.05
    args.lr = args.lr if args.lr is not None else 0.004 if crews else 0.02
    args.every = args.every or (10 if crews else 25)
    os.makedirs(args.out, exist_ok=True)
    status = Status('orion', ORION_STAGES)
    status.stage('crews' if crews else 'routes', total=args.generations, unit='generations')
    try:
        (train_crews if crews else train_routes)(args, status)
    except Exception as e:
        status.failed('%s: %s' % (type(e).__name__, e))
        raise


def train_routes(args, status):
    out = os.path.join(args.out, 'orion.npz')
    d, start, best = Dispatcher(hidden=args.hidden, seed=args.seed), 0, -1.0
    if args.resume and os.path.exists(out):
        d, extra = Dispatcher.load(out)
        start, best = extra.get('generation', 0), extra.get('best', -1.0)
    elif buildoff.start_file('orion', 'orion.npz'):
        was = Dispatcher.load(buildoff.start_file('orion', 'orion.npz'))[0]
        if getattr(was, 'hidden', None) == args.hidden:
            d = was
            buildoff.say('orion', '(routes) starts from the earlier line\'s')
    es = ParallelES(d, args.pairs, args.sigma, args.lr, seed=args.seed + start)
    if args.resume and os.path.exists(out + '.es.npz'):
        es.load_state(np.load(out + '.es.npz'))
    eng = hyperion_engine.Engine('numpy')
    held = maps(128, args.stops, args.kind, seed=10 ** 6)
    status.update(about='%s · routes: %d stops a map (%s), %d wide · %d CPU cores' % (lines.name('orion'), args.stops, args.kind, d.hidden, args.workers),
                  step=start, step0=start, force=True)
    print('Orion: %d dispatchers a generation, %d maps of %d stops (%s), on %d cores' % (2 * args.pairs, args.maps, args.stops, args.kind, args.workers), flush=True)
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(d.hidden,)) as pool:
        for g in range(start, args.generations):
            crowd = es.generation_on(pool, args.maps, args.stops, args.kind, args.seed * 100003 + g)
            status.update(step=g + 1)
            if (g + 1) % args.every == 0 or g + 1 == args.generations:
                held_gain = gain(held, drive(d, eng, held))
                print('generation %5d  crowd %+5.1f%%  dispatcher %+5.1f%% shorter than nearest-stop  (%.0f min)'
                      % (g + 1, 100 * crowd, 100 * held_gain, (time.time() - t0) / 60), flush=True)
                status.metric('shorter than nearest-stop', held_gain, '%+.1f%%' % (100 * held_gain))
                if held_gain > best:
                    best = held_gain
                    d.save(out, {'generation': g + 1, 'best': best, 'backend': 'numpy (hyperion-model-training)', 'kind': args.kind, 'stops': args.stops,
                                 'model': lines.name('orion')})
                    np.savez(out + '.es.npz', **es.state())
    print('saved %s (%+.1f%% shorter than the nearest-stop rule)' % (out, 100 * best))
    status.done('routes %+.1f%% shorter than nearest-stop' % (100 * best), last=not args.then)


def train_crews(args, status):
    try:
        from orion.crew import Crew, Rule, plan, value
    except ImportError:
        raise SystemExit('This Orion has no crews yet. Merge Orion\'s pull request "Orion for any crew\'s day of jobs", '
                         'then run bash setup.sh again (it updates Orion).')
    out = os.path.join(args.out, 'crew.npz')
    c, start, best = Crew(hidden=args.hidden, seed=args.seed), 0, -1.0
    if args.resume and os.path.exists(out):
        c, extra = Crew.load(out)
        start, best = extra.get('generation', 0), extra.get('best', -1.0)
    elif buildoff.start_file('orion', 'crew.npz'):
        was = Crew.load(buildoff.start_file('orion', 'crew.npz'))[0]
        if getattr(was, 'hidden', None) == args.hidden:
            c = was
            buildoff.say('orion', '(crews) starts from the earlier line\'s')
    es = ES(c, args.pairs, args.sigma, args.lr, seed=args.seed + start)
    if args.resume and os.path.exists(out + '.es.npz'):
        es.load_state(np.load(out + '.es.npz'))
    eng = hyperion_engine.Engine('numpy')
    company = lines.settings('orion')['crews'].get('company')
    held = [day(10 ** 6 + i, company) for i in range(64)]
    rule = float(np.mean([value(w, q) for w, q in zip(held, plan(held, Rule(), eng))]))
    status.update(about='%s · crews: made-up days of jobs%s, %d wide · %d CPU cores' % (
        lines.name('orion'), ', some company-sized' if company else '', c.hidden, args.workers), step=start, step0=start, force=True)
    print('Orion for crews: %d dispatchers a generation, %d made-up days each, on %d cores; the plain rule scores %.3f'
          % (2 * args.pairs, args.maps, args.workers, rule), flush=True)
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init_crew, initargs=(c.hidden, company)) as pool:
        for g in range(start, args.generations):
            seeds = [args.seed * 100003 + g * 1000 + i for i in range(args.maps)]
            es.step(lambda tries: pool.map(_score_crew, [(th, seeds) for th in tries]))
            status.update(step=g + 1)
            if (g + 1) % args.every == 0 or g + 1 == args.generations:
                mine = float(np.mean([value(w, q) for w, q in zip(held, plan(held, c, eng))]))
                print('generation %5d  Orion %.3f, the plain rule %.3f (%+.1f%%)  (%.0f min)'
                      % (g + 1, mine, rule, 100 * (mine / rule - 1), (time.time() - t0) / 60), flush=True)
                status.metric('against the plain rule', mine / rule - 1, '%+.1f%%' % (100 * (mine / rule - 1)))
                if mine > best:
                    best = mine
                    c.save(out, {'generation': g + 1, 'best': best, 'rule': rule, 'kind': 'crew',
                                 'backend': 'numpy (hyperion-model-training)', 'model': lines.name('orion')})
                    np.savez(out + '.es.npz', **es.state())
    print('saved %s (%.3f; the plain rule %.3f)' % (out, best, rule))
    summary = 'crews %+.1f%% against the plain rule' % (100 * (best / rule - 1))
    before = status.s.get('summary') or ''
    if before.startswith('routes'):                  # (keep the routes' score: the card shows both)
        summary = before.split(' · crews')[0] + ' · ' + summary
    status.done(summary)


if __name__ == '__main__':
    main()
