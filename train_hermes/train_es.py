"""Train Hermes's skills: the same learning as Hermes's own train.py (copy the ordinary rule, then evolution
strategies, with Hyperion's exact int8 maths), with the whole crowd of pilots flown at once on the GPU (Nyx and
Aegis), or spread over the CPU's cores (Primal, or with no GPU). Both give the same pilot, bit for bit.

    python3 train_hermes/train_es.py --skill home --device gpu    # the GPU (the default when there is one and the
                                                                  # line says so); --device cores: the CPU's cores

    python3 train_hermes/train_es.py --skill home                 # one skill
    python3 train_hermes/train_es.py --skill all                  # home, battery, robot, sorting, lander in turn
    python3 train_hermes/train_es.py --skill home --like ../Hermes/examples/my-home.json

It saves out/hermes/hermes-SKILL.npz (and its .es.npz), which Hermes's train.py --resume carries on from,
on the Arty.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common import buildoff, lines  # noqa: E402
from common.cores import cores  # noqa: E402
from common.status import HERMES_STAGES, Status  # noqa: E402
from common import crowd  # noqa: E402

repo('hermes')
import hyperion_engine  # noqa: E402
from hermes import skills  # noqa: E402
from hermes.es import ES, evaluate, ranks  # noqa: E402
from hermes.imitate import imitate  # noqa: E402
from hermes.policy import Pilot  # noqa: E402
from hermes.skills import SKILLS, run, sizes  # noqa: E402

_W = {}


def pilot_sizes(skill, hidden=None):
    """The pilot's layers: Hermes's own (Primal: 64 x 64, the lander 32 x 32), or wider (Nyx: 128 x 128, the lander
    half that)."""
    base = sizes(skill)
    if not hidden:
        return base
    hidden = [max(8, h // 2) for h in hidden] if skill == 'lander' else list(hidden)
    return (base[0],) + tuple(hidden) + (base[-1],)


def _init(skill, like, hidden, wind):
    skills.set_like(like)
    _W['pilot'] = Pilot(pilot_sizes(skill, hidden))
    _W['eng'] = hyperion_engine.Engine('numpy')
    _W['skill'] = skill
    _W['wind'] = wind


def _score(job):
    flat, worlds, seed = job
    return evaluate(_W['pilot'], _W['eng'], flat, worlds, seed, _W['wind'], skill=_W['skill'])[0]


class ParallelES(ES):
    def generation_on(self, pool, worlds, seed):
        eps = self.rng.standard_normal((self.pairs, self.theta.size))
        jobs = [(self.theta + sign * self.sigma * e, worlds, seed) for e in eps for sign in (1, -1)]
        scores = pool.map(_score, jobs)
        r = ranks(np.array(scores)).reshape(self.pairs, 2)
        grad = ((r[:, 0] - r[:, 1])[:, None] * eps).sum(0) / (self.pairs * self.sigma)
        grad -= 0.005 * self.theta
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        self.theta += self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
        self.pilot.set_flat(self.theta)
        return float(np.mean(scores))


class CrowdES(ES):
    """The same step as ParallelES, with the crowd scored all at once (common/crowd.py)."""

    def generation_crowd(self, flyer, seed):
        eps = self.rng.standard_normal((self.pairs, self.theta.size))
        thetas = np.stack([self.theta + sign * self.sigma * e for e in eps for sign in (1, -1)])
        scores = flyer.scores(thetas, seed)
        r = ranks(np.array(scores)).reshape(self.pairs, 2)
        grad = ((r[:, 0] - r[:, 1])[:, None] * eps).sum(0) / (self.pairs * self.sigma)
        grad -= 0.005 * self.theta
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        self.theta += self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
        self.pilot.set_flat(self.theta)
        return float(np.mean(scores))


def device_for(asked, line_gpu):
    """'gpu' or 'cores': asked (gpu, cores, or auto: the GPU if the line uses it and there is one)."""
    if asked == 'gpu':
        if not crowd.gpu_ready():
            raise SystemExit('--device gpu, but PyTorch can\'t see a GPU here (try --device cores).')
        return 'gpu'
    if asked == 'cores':
        return 'cores'
    return 'gpu' if line_gpu and crowd.gpu_ready() else 'cores'


def check(pilot, eng, skill, n=128, wind=0.0):
    env = run(skill, lambda obs, env: pilot.act(eng, obs), n=n, seed=10 ** 6, wind=wind)
    return float(env.result().mean()), env.report()


def train(skill, args, status=None, last=True):
    status = status or Status('hermes', HERMES_STAGES)
    status.stage(skill, total=args.generations, unit='generations')
    # yours (--like), or the line's wider worlds (Nyx: colder, hotter, cloudier, more damaged parcels)
    like = json.load(open(args.like)) if args.like else dict(lines.settings('hermes').get('wide', {}).get(skill, {}))
    skills.set_like(like)
    wind = args.wind if skill == 'lander' else 0.0
    eng = hyperion_engine.Engine('numpy')
    out = os.path.join(args.out, 'hermes-%s.npz' % skill)
    pilot = Pilot(pilot_sizes(skill, args.hidden), seed=args.seed)
    start, best = 0, -np.inf
    if args.resume and os.path.exists(out):
        pilot, extra = Pilot.load(out)
        start, best = extra.get('generation', 0), extra.get('best', -np.inf)
    else:
        init = buildoff.start_file('hermes', 'hermes-%s.npz' % skill)
        was = Pilot.load(init)[0] if init else None
        if was is not None and list(was.sizes) == list(pilot.sizes):
            pilot = was
            buildoff.say('hermes', '(%s) starts from the earlier line\'s pilot' % skill)
        else:
            imitate(pilot, skill, seed=args.seed, wind=wind)
    on = device_for(args.device, lines.settings('hermes').get('gpu'))
    es = (CrowdES if on == 'gpu' else ParallelES)(pilot, args.pairs, args.sigma, args.lr, seed=args.seed + start, skill=skill)
    if args.resume and os.path.exists(out + '.es.npz'):
        es.load_state(np.load(out + '.es.npz'))
    rule = run(skill, SKILLS[skill].rule, n=128, seed=10 ** 6, wind=wind)
    where = 'the GPU, %d worlds at once' % (2 * args.pairs * args.worlds) if on == 'gpu' else '%d CPU cores' % args.workers
    status.update(about='%s · %s · %s · %s' % (lines.name('hermes'), skill, 'x'.join(map(str, pilot.sizes[1:-1])), where),
                  step=start, step0=start, force=True)
    print('Hermes, %s: the ordinary rule scores %.1f (%s)' % (skill, rule.result().mean(), ', '.join('%s %.2f' % kv for kv in rule.report().items())), flush=True)
    t0 = time.time()
    flyer = crowd.Crowd(skill, pilot.sizes, worlds=args.worlds, wind=wind, backend='gpu') if on == 'gpu' else None
    with (mp.Pool(args.workers, initializer=_init, initargs=(skill, like, args.hidden, wind)) if on == 'cores' else _NoPool()) as pool:
        for g in range(start, args.generations):
            seed = args.seed * 100003 + g
            crowd_score = es.generation_crowd(flyer, seed) if on == 'gpu' else es.generation_on(pool, args.worlds, seed)
            status.update(step=g + 1)
            if (g + 1) % args.every == 0 or g + 1 == args.generations:
                score, rep = check(pilot, eng, skill, wind=wind)
                status.metric(skill, score - float(rule.result().mean()),
                              '%.1f vs the rule\'s %.1f' % (score, rule.result().mean()))
                print('generation %5d  crowd %7.1f  pilot %7.1f  %s  (%.0f min)' % (
                    g + 1, crowd_score, score, ', '.join('%s %.2f' % kv for kv in rep.items()), (time.time() - t0) / 60), flush=True)
                extra = {'generation': g + 1, 'best': max(best, score), 'backend': 'numpy (hyperion-model-training, %s)' % on,
                         'skill': skill, 'rule': float(rule.result().mean()), 'like': like, 'model': lines.name('hermes'), 'wind': wind}
                if score > best:
                    best = score
                    pilot.save(out, extra)
                    np.savez(out + '.es.npz', **es.state())
    print('saved %s (best %.1f; the rule %.1f)' % (out, best, rule.result().mean()), flush=True)
    summary = '%s %.1f (the rule %.1f)' % (skill, best, rule.result().mean())
    before = status.s.get('summary') or ''
    if before and not before.startswith(skill):
        summary = before + ' · ' + summary
    status.done(summary, last=last)


class _NoPool:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--skill', default='all', choices=('all',) + tuple(sorted(SKILLS)))
    ap.add_argument('--like', metavar='JSON')
    L = lines.settings('hermes')
    ap.add_argument('--generations', type=int, default=L['generations'])
    ap.add_argument('--pairs', type=int, default=L['pairs'])
    ap.add_argument('--worlds', type=int, default=L['worlds'])
    ap.add_argument('--sigma', type=float, default=L['sigma'])
    ap.add_argument('--lr', type=float, default=L['lr'])
    ap.add_argument('--hidden', type=lambda t: [int(x) for x in t.split(',')], default=L['hidden'],
                    help='the pilot\'s hidden layers, like 128,128 (default: the line\'s; Primal uses Hermes\'s own)')
    ap.add_argument('--wind', type=float, default=L['wind'], help='gusts for the lander (Nyx: 1.0)')
    ap.add_argument('--every', type=int, default=25)
    ap.add_argument('--workers', type=int, default=cores())
    ap.add_argument('--device', choices=('auto', 'gpu', 'cores'), default='auto',
                    help='auto (default): the GPU when the line uses it (Nyx, Aegis) and there is one; else the CPU\'s cores')
    ap.add_argument('--out', default=lines.out('hermes'))
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--then', action='store_true', help=argparse.SUPPRESS)       # (more steps follow: all.py)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    todo = HERMES_STAGES if args.skill == 'all' else [args.skill]
    missing = [k for k in todo if k not in SKILLS]
    if missing:
        raise SystemExit('This Hermes has no %s skill yet. Merge Hermes\'s pull request "Hermes-Nyx: two new skills", '
                         'then run bash setup.sh again (it updates Hermes).' % ' or '.join(missing))
    status = Status('hermes', HERMES_STAGES)
    try:
        for k, skill in enumerate(todo):
            train(skill, args, status, last=k == len(todo) - 1 and not args.then)
    except Exception as e:
        status.failed('%s: %s' % (type(e).__name__, e))
        raise


if __name__ == '__main__':
    main()
