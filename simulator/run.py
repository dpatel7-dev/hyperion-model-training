"""Run a situation: every model at work in it, each next to the ordinary rule it has to beat, and what it all adds
up to. run() gives the numbers (JSON, for the website and the API); text() a summary for the terminal.
"""
import time

from common import lines

from . import parts
from .report import text  # noqa: F401  (the summary, for the terminal)
from .situations import SITUATIONS, market, markets, world


def _vs(name, mine, rule, unit, better='high', fmt='%.1f'):
    """One line of the scoreboard: the model's number, the rule's, and who did better."""
    def say(v):
        return ('$' + fmt % v) if unit == '$' else (fmt % v) + unit
    if mine is None:
        return {'what': name, 'model': None, 'rule': round(rule, 3), 'unit': unit, 'won': None, 'rule_text': say(rule)}
    won = (mine > rule) if better == 'high' else (mine < rule)
    tie = abs(mine - rule) < 1e-9
    return {'what': name, 'model': round(mine, 3), 'rule': round(rule, 3), 'unit': unit, 'better': better,
            'won': None if tie else bool(won), 'text': say(mine) + ' vs ' + say(rule), 'rule_text': say(rule)}


HERMES_TITLE = {'home': 'Hermes runs the heating', 'battery': 'Hermes runs the home battery', 'sorting': 'Hermes sorts the parcels',
                'robot': 'Hermes walks the robot through the crowd', 'lander': 'Hermes lands 64 landers',
                'ev': 'Hermes charges the car overnight', 'building': 'Hermes heats and cools the office building'}


def _hermes_score(skill, d):
    """What a person cares about, for each skill (the model's and the rule's)."""
    h, r = d.get('hermes'), d['rule']
    hr = h['report'] if h else None
    if skill == 'home':
        return [_vs('cost', hr and hr.get('cost $'), r['report'].get('cost $'), '$', 'low', '%.2f'),
                _vs('out of comfort', hr and hr.get('uncomfortable degree-hours'), r['report'].get('uncomfortable degree-hours'), ' °h', 'low')]
    if skill == 'battery':
        return [_vs('the day\'s bill', hr and hr.get('bill $'), r['report'].get('bill $'), '$', 'low', '%.2f')]
    if skill == 'sorting':
        return [_vs('handled right', hr and hr.get('handled right %'), r['report'].get('handled right %'), '%', 'high'),
                _vs('damaged sent on', hr and hr.get('damaged sent on'), r['report'].get('damaged sent on'), '', 'low', '%.2f')]
    if skill == 'lander':
        return [_vs('landed', hr and hr.get('landed %'), r['report'].get('landed %'), '%', 'high')]
    if skill == 'robot':
        return [_vs('got there', hr and hr.get('reached %'), r['report'].get('reached %'), '%', 'high'),
                _vs('bumped into someone', hr and hr.get('bumped into someone %'), r['report'].get('bumped into someone %'), '%', 'low')]
    if skill in ('ev', 'building') and d.get('fleet'):            # a company's: the totals
        ht, rt = h and h['total'], r['total']
        if skill == 'ev':
            return [_vs('the night\'s charging', ht and ht['cost $'], rt['cost $'], '$', 'low', '%.2f'),
                    _vs('vans ready on time', ht and ht['cars ready'], rt['cars ready'], '', 'high', '%d')]
        return [_vs('the day\'s bill', ht and ht['cost $'], rt['cost $'], '$', 'low', '%.2f')]
    if skill == 'ev':
        return [_vs('cost to charge', hr and hr.get('cost $'), r['report'].get('cost $'), '$', 'low', '%.2f'),
                _vs('short when leaving', hr and hr.get('short at leaving kWh'), r['report'].get('short at leaving kWh'), ' kWh', 'low')]
    if skill == 'building':
        return [_vs('the day\'s bill', hr and hr.get('cost $'), r['report'].get('cost $'), '$', 'low', '%.2f'),
                _vs('out of comfort', hr and hr.get('uncomfortable degree-hours'), r['report'].get('uncomfortable degree-hours'), ' °h', 'low')]
    return [_vs('score', h and h['score'], r['score'], '', 'high')]


def run(situation, models, seed=1):
    if situation not in SITUATIONS:
        raise ValueError('There\'s no situation called "%s" (the situations: %s).' % (situation, ', '.join(SITUATIONS)))
    S = SITUATIONS[situation]
    t0 = time.time()
    out = {'id': situation, 'name': S['name'], 'story': S['story'], 'line': models.line, 'seed': seed, 'parts': [], 'missing': []}
    from hermes.skills import SKILLS as WORLDS
    for skill, like, wind, *fleet in S['hermes']:
        fleet = fleet[0] if fleet else None
        if skill not in WORLDS:                                   # (Hermes's code from before Nyx: it doesn't know this one)
            out['missing'].append('Hermes\'s %s skill (update Hermes: bash setup.sh)' % skill)
            continue
        d = parts.hermes(models, skill, like, seed=seed, wind=wind, fleet=fleet)
        if d['model'] is None:
            out['missing'].append('%s (%s%s)' % (models.name('hermes'), skill, '' if skill in lines.settings('hermes', models.line)['skills']
                                                 else ': new in Nyx'))
        title = HERMES_TITLE[skill]
        if fleet:
            title = 'Hermes charges %d vans overnight' % fleet if skill == 'ev' else 'Hermes runs %d buildings' % fleet
        out['parts'].append({'family': 'hermes', 'skill': skill, 'title': title, 'data': d, 'score': _hermes_score(skill, d)})
    if S.get('orion'):
        title, jobs, people = S['orion']
        w = world(jobs, people, seed)
        d = parts.orion(models, w, title)
        if d['model'] is None:
            out['missing'].append(models.name('orion'))
        out['parts'].append({'family': 'orion', 'title': 'Orion plans: ' + title.lower(), 'data': d, 'score': _orion_score(d)})
        if S.get('change'):
            try:
                from orion.crew import replan  # noqa: F401
            except ImportError:
                out['missing'].append('Orion\'s re-planning (update Orion: bash setup.sh)')
            else:
                C = S['change']
                w, new, late = world(jobs, people, seed, C)
                first = parts.morning(models, w, new)
                what = []
                if new:
                    what.append('%d new job%s' % (len(new), 's' if len(new) > 1 else ''))
                if late:
                    what.append('%d running over' % len(late))
                d = parts.orion_replan(models, w, first, C['at'], late, new, 'The rest of the day')
                out['parts'].append({'family': 'orion', 'replan': True, 'title': 'At %s the day changes (%s): Orion re-plans the rest' % (
                    d['replan']['at'], ', '.join(what)), 'data': d, 'score': _orion_score(d)})
    K = S['kepler']
    if K.get('portfolio'):
        ms = markets(K['portfolio'], seed)
        try:
            d = parts.portfolio(models, ms)
        except (LookupError, ImportError) as e:
            out['missing'].append(str(e) if isinstance(e, LookupError) else 'Kepler\'s portfolio (update Kepler: bash setup.sh)')
        else:
            m, h = d['mine'], d['even']
            out['parts'].append({'family': 'kepler', 'portfolio': True, 'title': 'Kepler minds the reserve: %d funds, one account' % len(ms),
                                 'data': d, 'score': [_vs('return', 100 * m['total'], 100 * h['total'], '%', 'high', '%+.1f'),
                                                      _vs('worst drop', 100 * m['worst_drop'], 100 * h['worst_drop'], '%', 'low')]})
        return _finish(out, t0)
    prices, show_from = market(K, seed)
    for short in ((False, True) if K.get('short') == 'both' else (bool(K.get('short')),)):
        d = parts.kepler(models, prices, short=short, show_from=show_from)
        if d['model'] is None:
            out['missing'].append(models.name('kepler'))
        m, h = d.get('mine'), d['buy_and_hold']
        out['parts'].append({'family': 'kepler', 'short': short, 'title': 'Kepler trades the market' + (', able to bet on falls' if short else ''),
                             'data': d, 'score': [_vs('return', m and 100 * m['total'], 100 * h['total'], '%', 'high', '%+.1f'),
                                                  _vs('worst drop', m and 100 * m['worst_drop'], 100 * h['worst_drop'], '%', 'low')]})
    return _finish(out, t0)


def _orion_score(d):
    score = [_vs('jobs done', d['done'] if d['by'] == 'Orion' else None, d['rule_done'], '', 'high', '%d'),
             _vs('what was done is worth', d['worth'] if d['by'] == 'Orion' else None, d['rule_worth'], '%', 'high')]
    if d['model'] and d['by'] != 'Orion':                         # Orion's plan wasn't better: it said so and used the rule's
        score = [dict(_vs('what was done is worth', d['rule_worth'], d['rule_worth'], '%', 'high'), won=None,
                      text='the plain rule\'s plan was as good: it kept that one')]
    return score


def _finish(out, t0):
    won = [s['won'] for p in out['parts'] for s in p['score'] if s.get('won') is not None]
    out['tally'] = {'won': sum(won), 'of': len(won)}
    out['seconds'] = round(time.time() - t0, 2)
    return out
