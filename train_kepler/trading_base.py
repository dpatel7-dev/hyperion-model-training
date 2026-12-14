"""Kepler's trading base (the quant half): it learns what markets in different moods look like, and when it
pays to step aside, from thousands of made-up markets. The same learning as Kepler's own `trade.py base`
(evolution strategies, Hyperion's exact int8 maths), with the studio watching. It doesn't need the GPU: a
couple of minutes on the CPU.

    python3 train_kepler/trading_base.py                    # both bases: holding only, and able to short
    python3 train_kepler/trading_base.py --generations 600

It saves out/kepler/trader-base.npz and trader-base-short.npz: copy them into Kepler's runs/kepler/, and
`python3 trade.py learn YOUR-PRICES.csv` specialises one on your market (on the Arty, if you like).

Each round's tries are scored on every CPU core this machine lets it use (--workers; the same answers as one core,
since scoring has no randomness). Aegis's 256-wide bases take about 23 seconds a round on one core.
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
from common.status import KEPLER_STAGES, Status  # noqa: E402

repo('kepler')
try:
    import trade  # noqa: E402  (Kepler's trade.py)
    from kepler.trader import ES, LONG, SHORT, Trader  # noqa: E402
except ImportError:
    raise SystemExit('This Kepler has no trading half yet. Merge Kepler\'s pull request "Kepler the quant", then run '
                     'bash setup.sh again (it updates Kepler).')
import hyperion_engine  # noqa: E402

BASES = [('trader-base', LONG, 'holding only'), ('trader-base-short', SHORT, 'able to short')]
_W = {}                       # (what the worker processes score with: forked, so the made-up markets aren't copied)


def _score(job):
    pick, theta = job
    return trade.learning_score(_W['t'], _W['eng'], _W['pf'][pick], _W['pc'][pick], theta)


def scorer(a, t, eng, pf, pc):
    """(score(pick), close): score(pick) scores a round's tries on the markets picked, on a.workers cores."""
    n = max(1, min(a.workers, 2 * a.pairs))
    if n == 1 or 'fork' not in mp.get_all_start_methods():
        def one(pick):
            f, c = pf[pick], pc[pick]
            return lambda tries: [trade.learning_score(t, eng, f, c, th) for th in tries]
        return one, (lambda: None)
    _W.update(t=t, eng=eng, pf=pf, pc=pc)
    pool = mp.get_context('fork').Pool(n)
    print('scoring each round on %d cores' % n, flush=True)
    return (lambda pick: lambda tries: pool.map(_score, [(pick, th) for th in tries])), (lambda: (pool.terminate(), pool.join()))


def learn(name, choices, a, eng, status, done_before):
    path = os.path.join(a.out, name + '.npz')
    last = os.path.join(a.out, name + '-last.npz')
    t = Trader(choices, hidden=a.hidden, seed=a.seed)
    es = ES(t.flat(), pairs=a.pairs, sigma=0.04, lr=0.01, seed=a.seed)
    best = -1e9
    init = None if os.path.exists(last) else buildoff.start_file('kepler', name + '.npz')
    if init:
        was = Trader.load(init)[0]
        if len(was.flat()) == len(t.flat()):
            t.set_flat(was.flat())
            es = ES(t.flat(), pairs=a.pairs, sigma=0.04, lr=0.01, seed=a.seed)
            buildoff.say('kepler', '(%s) starts from the earlier line\'s trader' % name)
    if os.path.exists(last):
        z = np.load(last)
        es.load_state(z)
        best = float(z['best'])
        t.set_flat(es.theta)
    if es.t >= a.generations:
        print('%s: done already (%d generations)' % (name, es.t), flush=True)
        return None
    print('%s (%s, %d wide): making %d made-up markets to learn from, and 48 to check on...' % (name, choices, a.hidden, a.pool), flush=True)
    pf, pc = trade.pool(a.pool, seed=1)
    cf, cc = trade.pool(48, seed=2)
    _, hold, _, hold_d = trade.evaluate(t, eng, cf, cc)
    rng = np.random.default_rng(a.seed + es.t)
    t0, said = time.time(), None
    score, close = scorer(a, t, eng, pf, pc)
    try:
        said = rounds(name, a, t, es, eng, rng, score, cf, cc, hold, hold_d, best, path, last, status, done_before, t0)
    finally:
        close()
    return said


def rounds(name, a, t, es, eng, rng, score, cf, cc, hold, hold_d, best, path, last, status, done_before, t0):
    said = None
    for g in range(es.t, a.generations):
        pick = rng.choice(a.pool, a.markets, replace=False)
        es.generation(score(pick))
        t.set_flat(es.theta)
        status.update(step=done_before + g + 1)
        if (g + 1) % 10 == 0 or g + 1 == a.generations:
            mine, _, d, _ = trade.evaluate(t, eng, cf, cc)
            mark = ''
            if mine > best:
                best = mine
                t.save(path, {'kind': 'base', 'generation': g + 1, 'check_score': mine, 'hold_score': hold, 'model': lines.name('kepler')})
                mark = '  (best so far: saved)'
            np.savez(last, best=best, **es.state())
            yearly = trade.show('', d).strip()
            if mark:
                said = '%s (buying and holding: %s)' % (yearly, trade.show('', hold_d).strip())
            print('%s generation %4d  score %+.3f (buy and hold %+.3f)  %s  %.0f s%s'
                  % (name, g + 1, mine, hold, yearly, time.time() - t0, mark), flush=True)
            status.point('score', mine)
            status.metric('against buying and holding', mine - hold, '%+.3f' % (mine - hold))
            status.update(note='%s: %s (buying and holding: %s)' % (name, yearly, trade.show('', hold_d).strip()), force=True)
    return said


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    T = lines.settings('kepler')['trader']
    ap.add_argument('--generations', type=int, default=T['generations'])
    ap.add_argument('--pool', type=int, default=T['pool'])
    ap.add_argument('--markets', type=int, default=T['markets'])
    ap.add_argument('--pairs', type=int, default=T['pairs'])
    ap.add_argument('--hidden', type=int, default=T['hidden'], help='the trader\'s hidden layer (Primal 32, Nyx 96)')
    ap.add_argument('--only', choices=[b[0] for b in BASES], help='just one of the two')
    ap.add_argument('--out', default=lines.out('kepler'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=cores(), help='CPU cores to score each round on (the same answers on any number)')
    ap.add_argument('--then', action='store_true', help=argparse.SUPPRESS)       # (more steps follow: Aegis's quant)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    todo = [b for b in BASES if not a.only or b[0] == a.only]
    status = Status('kepler', KEPLER_STAGES)
    status.stage('trading base', total=a.generations * len(todo), unit='generations')
    status.update(step=0, step0=0, force=True)
    eng = hyperion_engine.Engine('numpy', seed=a.seed)
    results = [learn(name, choices, a, eng, status, k * a.generations) for k, (name, choices, _) in enumerate(todo)]
    before = status.s.get('summary')
    said = 'trading base on made-up markets: %s' % results[0] if results[0] else 'trading bases ready'
    status.done((before + ' · ' if before and 'trading' not in before else '') + said, last=not a.then)
    print(eng.report())


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        Status('kepler', KEPLER_STAGES).failed('%s: %s' % (type(e).__name__, e))
        raise
