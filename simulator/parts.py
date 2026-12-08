"""What each model does in a situation, next to the ordinary rule it has to beat. Each returns plain numbers and
lists (JSON), in the same shapes as the website's live demos, so the same drawings show them.
"""
import numpy as np

from .models import code

code()                                    # (Kepler's, Hermes's and Orion's code, importable from here on)


def _round(xs, k=3):
    return [round(float(x), k) for x in xs]


def _thin(n, most=400):
    """At most `most` evenly spread indexes of n (a long market shown without sending every day)."""
    if n <= most:
        return list(range(n))
    return sorted(set(np.linspace(0, n - 1, most).round().astype(int).tolist()))


# ── Hermes ────────────────────────────────────────────────────────────────────────────────────────────────
FLEET = ('ev', 'building')                 # the skills a company runs many of at once: a fleet of cars, a set of buildings


def hermes(models, skill, like=None, seed=1, wind=0.0, copies=64, fleet=None):
    """A day of one of Hermes's skills: home, battery, an electric car and a building hour by hour (one of each),
    robot one walk through the room, sorting a whole shift and lander many landings (the totals). fleet: run that
    many cars or buildings at once (a company's), and give the totals."""
    from hermes import skills
    from hermes.skills import SKILLS as WORLDS, make
    W = WORLDS[skill]
    pilot = models.pilot(skill)
    eng = models.eng
    like = dict(like or {}) if skill not in ('robot', 'lander') else {}

    def hermes_says(obs, env):
        return pilot.scores(eng, obs).argmax(1)

    out = {'skill': skill, 'actions': list(W.ACTIONS), 'model': models.name('hermes') if pilot else None, 'like': like}
    who = [('hermes', hermes_says)] if pilot else []
    who.append(('rule', W.rule))
    skills.set_like(like)
    try:
        if skill in ('sorting', 'lander') or (fleet and skill in FLEET):
            n = int(fleet) if fleet and skill in FLEET else copies
            for name, decide in who:
                env = make(skill, n, seed=seed, wind=wind) if skill == 'lander' else make(skill, n, seed=seed)
                while not env.done.all():
                    env.step(decide(env.observe(), env))
                out[name] = {'score': float(env.result().mean()), 'report': env.report(), 'shield': int(env.overrides)}
                if skill in FLEET:
                    out[name]['total'] = {'cost $': round(float(env.cost.sum()), 2)}
                    if skill == 'ev':
                        out[name]['total']['short at leaving kWh'] = round(float(env.short.sum()), 1)
                        out[name]['total']['cars ready'] = int((env.short < 0.5).sum())
                    else:
                        out[name]['total']['highest draw kW'] = round(float(env.peak_kw.sum()), 1)
            out['copies'] = n
            if fleet and skill in FLEET:
                out['fleet'] = n
            return out
        for name, decide in who:
            env = make(skill, 1, seed=seed)
            trace = {'a': [], 'shield': []}
            extra = {}
            if skill == 'robot':
                extra = {'table': _round(np.concatenate([env.tc[0], env.th[0]]), 2), 'goal': _round(env.goal[0], 2), 'room': float(env.ROOM)}
                trace.update(robot=[], people=[])
            while not env.done.all():
                obs = env.observe()
                want = np.asarray(decide(obs, env)).astype(int)
                safe = env.safe(want.copy())
                if skill == 'home':
                    for k, v in (('inside', env.T[0]), ('outside', env.outside()[0]), ('home', env.occupied()[0]), ('price', env.price()[0])):
                        trace.setdefault(k, []).append(round(float(v), 3))
                elif skill == 'battery':
                    t = env.t
                    for k, v in (('battery', env.soc[0] * 100), ('sun', env.sun[t, 0]), ('use', env.load[t, 0]), ('price', env.buy[t, 0])):
                        trace.setdefault(k, []).append(round(float(v), 3))
                elif skill == 'robot':
                    trace['robot'].append(_round(env.pos[0], 2))
                    trace['people'].append([_round(p, 2) for p in env.ppl[0]])
                elif skill == 'ev':
                    t = env.t
                    for k, v in (('battery', env.soc[0] * 100), ('price', env.price[t, 0]), ('plugged in', float(env.plugged()[0]))):
                        trace.setdefault(k, []).append(round(float(v), 3))
                elif skill == 'building':
                    for k, v in (('inside', env.T[0].mean()), ('outside', env.outside()[0]), ('people', env.occupancy()[0]),
                                 ('price', env.price()[0]), ('draw kW', env.LEVEL[int(safe[0])] * env.size[0])):
                        trace.setdefault(k, []).append(round(float(v), 3))
                trace['a'].append(int(safe[0]))
                trace['shield'].append(int(safe[0] != want[0]))
                env.step(want)
            if skill == 'robot':
                trace['robot'].append(_round(env.pos[0], 2))
                trace['people'].append([_round(p, 2) for p in env.ppl[0]])
            out[name] = dict(score=float(env.result()[0]), report=env.report(), trace=trace, **extra)
        if skill == 'home':
            out['outside_mean'] = round(float(make('home', 1, seed=seed).mean_out[0]), 1)
            out['minutes'] = 5
        elif skill == 'battery':
            out['minutes'] = 15
        elif skill == 'ev':
            e = make('ev', 1, seed=seed)
            out.update(minutes=15, starts_at=12, need=round(float(e.need[0]) * 100), cap=float(e.cap[0]),
                       arrive=round(float(e.arrive[0]), 2), leave=round(float(e.leave[0]), 2))
        elif skill == 'building':
            out.update(minutes=5, comfort=[W.LOW, W.HIGH], size=round(float(make('building', 1, seed=seed).size[0])))
        else:
            out['seconds'] = 0.1
        return out
    finally:
        skills.set_like({})


# ── Orion ─────────────────────────────────────────────────────────────────────────────────────────────────
def _clock(h):
    m = int(round(max(0.0, float(h)) * 60))
    return '%d:%02d' % (m // 60, m % 60)


def plan_day(world, crew, eng):
    """Orion's plan and the plain rule's, both repaired and checked (as Orion's plan.py does): (the better one,
    the rule's, who planned it)."""
    from orion.crew import Rule, plan, repair, value
    plain = repair(world, plan([world], Rule(), eng)[0])
    if crew is None:
        return plain, plain, 'the plain rule'
    mine = repair(world, plan([world], crew, eng)[0])
    return (mine if value(world, mine) >= value(world, plain) else plain), plain, 'Orion'


def orion(models, world, title):
    from orion.crew import timeline, travelled, why_left, worth
    crew = models.crew()
    seqs, plain, by = plan_day(world, crew, models.eng)
    when, _ = timeline(world, seqs)
    people = []
    for w, seq in enumerate(seqs):
        c = world.crew[w]
        rows, prev = [], world.begin[w]
        for j in seq:
            _, s, e = when[j]
            go = world.go(prev, world.place[j])
            rows.append({'job': world.jobs[j]['name'], 'start': round(s, 3), 'end': round(e, 3), 'skill': world.skill[j],
                         'priority': int(world.pri[j]), 'travel': round(go * 60), 'from': _clock(s), 'to': _clock(e)})
            if world.place[j] >= 0:
                prev = world.place[j]
        people.append({'name': c['name'], 'skills': sorted(c['skills']), 'start': float(world.start[w]), 'end': float(world.end[w]),
                       'back': round(float(when[('back', w)]), 3), 'jobs': rows})
    left = [{'job': world.jobs[j]['name'], 'priority': int(world.pri[j]), 'why': why}
            for j, why in sorted(why_left(world, seqs).items(), key=lambda x: -world.pri[x[0]])]
    done = [j for s in seqs for j in s]
    pdone = [j for s in plain for j in s]

    def share(js):
        return round(100 * float(worth(world.pri[js]).sum()) / world.total, 1) if js else 0.0
    return {'title': title, 'by': by, 'model': models.name('orion') if crew is not None else None, 'people': people, 'left': left,
            'done': len(done), 'jobs': world.n, 'worth': share(done), 'travel': round(travelled(world, seqs), 2),
            'rule_done': len(pdone), 'rule_worth': share(pdone), 'rule_travel': round(travelled(world, plain), 2),
            'places': bool(world.travel.size > 1)}


def orion_replan(models, world, first, now, late=None, new=(), title='The rest of the day'):
    """The day changes at `now`: jobs running over (late: {job: extra hours}) and jobs that came in (new: their
    indexes). What's started carries on; the rest is planned again, by Orion and by the plain rule."""
    from orion.crew import replan
    rest, idx, started = replan(world, first, now, late or {}, new)
    out = orion(models, rest, title)
    out['replan'] = {
        'at': _clock(now), 'hour': now,
        'started': [{'job': world.jobs[j]['name'], 'person': world.crew[w]['name'], 'from': _clock(a), 'to': _clock(b),
                     'late': round(60 * (late or {}).get(j, 0.0))} for j, (w, a, b) in sorted(started.items(), key=lambda x: (x[1][0], x[1][1]))],
        'new': [world.jobs[j]['name'] for j in new],
        'late': [{'job': world.jobs[j]['name'], 'minutes': round(60 * h)} for j, h in (late or {}).items()]}
    return out


def morning(models, world, new=()):
    """This morning's plan, before the jobs in `new` were known (nobody could take them)."""
    from orion.crew import World
    known = World([dict(j, skill='(not known yet)') if i in set(new) else j for i, j in enumerate(world.jobs)], world.crew, world.travel)
    return plan_day(known, models.crew(), models.eng)[0]


# ── Kepler's trader ───────────────────────────────────────────────────────────────────────────────────────
def kepler(models, prices, short=False, show_from=0):
    """Kepler trading a market (decide at each close, hold to the next), against buying and holding."""
    import trade                                 # (Kepler's trade.py: the reasons it gives)
    from kepler import market
    from kepler.trader import decide, hold_all, run
    t = models.trader(short)
    eng = models.eng
    f = market.features(prices)
    start = market.WARM + show_from
    days = f[start:-1]
    close = prices.close[start:]
    hold = hold_all(close)
    out = {'name': prices.name, 'short': short, 'model': models.name('kepler') if t else None, 'buy_and_hold': hold.summary()}
    keep = _thin(hold.days)
    dates = prices.dates[start + 1:]
    out['dates'] = [str(dates[i]) for i in keep]
    out['hold'] = _round(100 * hold.equity[keep], 2)
    out['close'] = _round(prices.close[start + 1:][keep], 2)
    if t is None:
        return out
    mine = run(t, eng, days, close)
    idx = decide(t.scores(eng, f[start:]), t.cash)
    now = int(idx[-1])
    reasons, runner = trade.why(t, eng, f[-1], now)
    out.update(kepler=_round(100 * mine.equity[keep], 2), held=_round(mine.held[keep], 2), mine=mine.summary(),
               today={'date': str(prices.dates[-1]), 'close': round(float(prices.close[-1]), 2), 'hold': t.choices[now],
                      'words': trade.words(t.choices[now]), 'instead_of': trade.words(t.choices[runner]),
                      'why': [{'what': n, 'value': round(v, 2)} for n, v, _ in reasons]})
    return out


def portfolio(models, markets, short=False):
    """Kepler-Nyx's add-on: several markets in one account (Kepler's own portfolio.py). Each market gets a share
    by how calm it has been; Kepler decides in or out inside each share."""
    from kepler.portfolio import run as run_portfolio
    t = models.trader(short)
    if t is None:
        raise LookupError('%s (its trader) isn\'t here.' % models.name('kepler'))
    r = run_portfolio(t, models.eng, markets)
    keep = _thin(len(r['days']))
    return {'model': models.name('kepler'), 'short': short, 'markets': [p.name for p in markets],
            'dates': [str(r['days'][i]) for i in keep], 'account': _round(100 * r['account'].equity[keep], 2),
            'even_hold': _round(100 * r['even_hold'].equity[keep], 2), 'mine': r['account'].summary(), 'even': r['even_hold'].summary(),
            'shares': [_round(100 * x[keep], 1) for x in r['shares']], 'each': r['each']}


# ── Kepler, the calculator ────────────────────────────────────────────────────────────────────────────────
def kepler_ask(models, question, table_csv=None, name='table'):
    """Kepler answers: the program it wrote, and the exact answer it gives (or why it couldn't)."""
    import os
    import tempfile
    from kepler import calc
    from kepler.solve import solve
    k = models.kepler()
    if k is None:
        raise LookupError('%s (kepler.hyp.npz) isn\'t here.' % models.name('kepler'))
    table = None
    if table_csv:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'table.csv')
            with open(p, 'w') as f:
                f.write(table_csv)
            table = calc.Table.from_csv(p)
    out = solve(k, models.eng, question, table, name)
    return {'question': question, 'program': out['program'], 'answer': out['answer'], 'why': out.get('why'), 'model': models.name('kepler')}
