"""Make Phaethon's practice conversations: questions where it should use its tools, with the tools' real answers.

    python3 train_phaethon/make_data.py                  # out/phaethon/data/tools.jsonl and data/tables/

Every conversation has Phaethon's system message and a set of tools (look and calc always; plan_deliveries and
home_decision some of the time, so it learns to use what it's offered). The tools really run: calc and look
are Phaethon's own tools on CSV files written here, plan_deliveries is Orion's planner. Kepler's practice
questions (kepler/jobs.py) give the money, table and company questions, with the right program for each.

Nyx adds the add-ons' tools, for people and companies alike: plan_jobs (a crew's day, and re-planning it when it
changes), charge_plan (a car or a fleet overnight), building_plan (an office's heating and cooling) and portfolio
(several markets in one account). They run for real too: Orion's planner, Hermes's worlds (its ordinary rule
decides while Hermes-Nyx is still training: the conversation is the same), and Kepler's portfolio.
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common import lines  # noqa: E402
from common.status import PHAETHON_STAGES, Status  # noqa: E402

repo('kepler')
repo('orion')
repo('hermes')
repo('phaethon')
from kepler import jobs  # noqa: E402
from phaethon.agent import SYSTEM  # noqa: E402
from phaethon.tools import CALC, DELIVERIES, HOME, LOOK, Tools  # noqa: E402
try:                                                          # (Phaethon from before the night planner doesn't have it)
    from phaethon.tools import HOME_PLAN  # noqa: E402
except ImportError:
    HOME_PLAN = None
try:                                                          # (Phaethon from before Nyx doesn't have these)
    from phaethon.tools import BUILDING, CHARGE, JOBS, PORTFOLIO  # noqa: E402
except ImportError:
    BUILDING = CHARGE = JOBS = PORTFOLIO = None

MONEY_WORDS = ('$', 'pay', 'cost', 'price', 'earn', 'save', 'bill', 'budget', 'loan', 'salary', 'tip', 'spend', 'rent')
NO_SUCH = ('profit', 'rating', 'weight', 'salary', 'discount', 'customer', 'tax', 'margin')


def number_words(q, shown):
    try:
        x = float(shown)
    except ValueError:
        return shown
    ql = q.lower()
    if 'percent' in ql or '%' in ql and 'what percent' in ql:
        return ('%.1f%%' % x).replace('.0%', '%')
    counting = 'how many' in ql or 'runway' in ql or 'count' in ql
    if any(w in ql for w in MONEY_WORDS) and not counting:
        return ('-$' if x < 0 else '$') + '{:,.2f}'.format(abs(x))
    return '{:,}'.format(int(x)) if x == int(x) else '{:,}'.format(x)


def say(q, shown, r):
    """Phaethon's answer in words, around the calculator's result."""
    if '\n' in shown:
        lines = [ln.split(': ', 1) for ln in shown.splitlines()]
        intro = r.choice(['Here it is:', 'Here they are:', 'Worked out exactly:', 'From the table:'])
        return intro + '\n' + '\n'.join('- %s: %s' % (k, number_words(q, v)) for k, v in lines)
    if ': ' in shown:
        k, v = shown.split(': ', 1)
        return r.choice(['%s, with %s.', 'It\'s %s: %s.', '%s comes first, at %s.']) % (k, number_words(q, v))
    s = number_words(q, shown)
    return r.choice(['That\'s %s.', 'It comes to %s.', 'The answer is %s.', '%s.', 'Exactly %s.']) % s


def write_table(table, path):
    cols = [c for c in table.cols if not ('date' in table.cols and c in ('month', 'year'))]
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(table.n):
            row = []
            for c in cols:
                v = table.cols[c][i]
                row.append(('%d' % v if float(v) == int(v) else repr(float(v))) if isinstance(v, float) else v)
            w.writerow(row)


def specs(r, have_orion=True, nyx=()):
    s = [LOOK, CALC]
    if have_orion and r.random() < 0.3:
        s.append(DELIVERIES)
    if r.random() < 0.3:
        s.append(HOME)
    if HOME_PLAN and r.random() < 0.3:
        s.append(HOME_PLAN)
    for spec in nyx:                                          # the add-ons' tools, when this line has them
        if r.random() < 0.3:
            s.append(spec)
    return s


def thought(text, think):
    return text if think else ''


def money_chat(r, tools, think):
    q, p = jobs.money(r)
    shown = tools.run('calc', {'program': p})
    return [{'role': 'user', 'content': q},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'calc', 'arguments': {'program': p}}],
             'reasoning': thought(r.choice(['This is arithmetic, so calc should do it exactly.', 'I\'ll let calc work this out.',
                                            'Let me write the calculation for calc.']), think)},
            {'role': 'tool', 'content': shown},
            {'role': 'assistant', 'content': say(q, shown, r), 'reasoning': thought('calc gave %s.' % shown.replace('\n', '; ')[:120], think)}]


def table_chat(r, tools, think, job, k, root):
    ctx, q, p, table = jobs.example(r, job)
    name = ctx.split(':')[0].strip()
    rel = 'tables/%s_%d.csv' % (name, k)
    write_table(table, os.path.join(root, rel))
    lead = r.choice(['In %s, ', 'Looking at %s: ', 'From %s, ', 'Using %s, '])
    q2 = (lead % rel) + q[0].lower() + q[1:]
    seen = tools.run('look', {'table': rel})
    shown = tools.run('calc', {'program': p, 'table': rel})
    return [{'role': 'user', 'content': q2},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'look', 'arguments': {'table': rel}}],
             'reasoning': thought('First I need to see the columns of %s.' % rel, think)},
            {'role': 'tool', 'content': seen},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'calc', 'arguments': {'program': p, 'table': rel}}],
             'reasoning': thought('The columns are there. calc can do it over the whole table.', think)},
            {'role': 'tool', 'content': shown},
            {'role': 'assistant', 'content': say(q, shown, r), 'reasoning': thought('That\'s the answer from calc.', think)}]


def missing_chat(r, tools, think, k, root):
    ctx, q, p, table = jobs.example(r, 'tables')
    name = ctx.split(':')[0].strip()
    rel = 'tables/%s_%d.csv' % (name, k)
    write_table(table, os.path.join(root, rel))
    word = r.choice([w for w in NO_SUCH if w not in table.cols])
    q2 = r.choice(['What is the total %s in %s?' % (word, rel), 'In %s, what\'s the average %s?' % (rel, word)])
    seen = tools.run('look', {'table': rel})
    cols = seen.splitlines()[0].replace('columns: ', '')
    return [{'role': 'user', 'content': q2},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'look', 'arguments': {'table': rel}}],
             'reasoning': thought('Let me check what %s has.' % rel, think)},
            {'role': 'tool', 'content': seen},
            {'role': 'assistant', 'content': 'There\'s no %s column in %s, so I can\'t work that out from it. It has: %s. '
                                             'Tell me which of those you mean and I\'ll calculate it.' % (word, rel, cols),
             'reasoning': thought('No %s column. I shouldn\'t guess.' % word, think)}]


def delivery_chat(r, tools, think, k, root):
    lat, lon = r.uniform(25, 48), r.uniform(-122, -71)
    n = r.randint(4, 12)
    rel = 'stops/stops_%d.csv' % k
    with open(os.path.join(root, rel), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'lat', 'lon', 'boxes', 'from', 'to', 'minutes'])
        w.writerow(['Depot', '%.4f' % lat, '%.4f' % lon, 0, '', '', 0])
        for i in range(n):
            s = r.choice([9, 10, 11, 12, 13, 14])
            win = r.random() < 0.5
            w.writerow(['Stop %d' % (i + 1), '%.4f' % (lat + r.uniform(-0.06, 0.06)), '%.4f' % (lon + r.uniform(-0.08, 0.08)),
                        r.randint(1, 8), '%d:00' % s if win else '', '%d:00' % (s + r.choice([1, 2, 3])) if win else '', r.choice([5, 10])])
    vans, holds = r.randint(1, 3), r.choice([None, 20, 30, 40])
    args = {'stops': rel, 'vans': vans, 'start': '9:00', 'end': '17:00'}
    if holds:
        args['van_holds'] = holds
    q = 'Plan deliveries for %s with %d van%s%s, leaving at 9 and back by 5.' % (rel, vans, 's' if vans > 1 else '', ', each holding %d boxes' % holds if holds else '')
    plan = tools.run('plan_deliveries', args)
    body = [ln for ln in plan.splitlines() if ln.startswith(('Van', '   ')) or 'km of driving' in ln or 'No van' in ln]
    return [{'role': 'user', 'content': q},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'plan_deliveries', 'arguments': args}],
             'reasoning': thought('Orion plans and checks routes; I\'ll ask it.', think)},
            {'role': 'tool', 'content': plan},
            {'role': 'assistant', 'content': 'Here\'s the plan Orion made (checked: every stop on time, no van over its load):\n' + '\n'.join(body),
             'reasoning': thought('I\'ll pass on the plan.', think)}]


ACT_WORDS = {'off': 'leave the heat pump off', 'heat low': 'heat on low', 'heat high': 'heat on full',
             'cool low': 'cool on low', 'cool high': 'cool on full'}


def _home_reason(act, a):
    """Hermes's reason for a decision (hermes/live.py says it with every decision; this is for a Hermes without it)."""
    try:
        from hermes.live import reason
    except ImportError:
        return ''
    return reason(act, a['inside'], a['outside'], a['someone_home'], a.get('minutes_until_home', 0), a['price'], a.get('price_soon', a['price']))


def home_chat(r, tools, think):
    """What the heat pump should do right now: Hermes decides (its trained pilot when it's here, else the ordinary rule
    with Hermes's own reasons), and Phaethon says what that means and why, in plain words."""
    inside, outside = round(r.uniform(14, 28), 1), round(r.uniform(-8, 34), 1)
    home, hour, price = r.random() < 0.6, round(r.uniform(0, 23.75) * 4) / 4, r.choice([0.12, 0.13, 0.15, 0.22, 0.36])
    args = {'inside': inside, 'outside': outside, 'someone_home': home, 'minutes_until_home': 0 if home else r.choice([15, 30, 45, 90, 240]),
            'price': price, 'price_soon': r.choice([price, price, 0.13, 0.36]), 'hour': hour}
    q = r.choice(['It\'s %s°C inside and %s°C out, %s. What should the heat pump do?',
                  'Inside %s°C, outside %s°C, %s. Heat, cool or nothing?',
                  'Should the heating be on? %s°C in the house, %s°C outside, %s.']) % (
        inside, outside, 'we\'re home' if home else 'nobody\'s home' + (' for another %d minutes' % args['minutes_until_home'] if r.random() < 0.7 else ''))
    if not home and 'minutes' not in q:
        q += ' (Back in %d minutes.)' % args['minutes_until_home']
    q += ' (It\'s %s, power is $%.2f/kWh.)' % ('%d:%02d' % (int(hour), int(hour % 1 * 60)), price)
    shown = tools.run('home_decision', args) if tools.home_model and os.path.exists(tools.home_model) else None
    if not shown or shown.startswith('error'):
        lo, hi = (20.5, 23.5) if home else (16, 28)
        act = 'heat high' if inside < lo - 2 else 'heat low' if inside < lo else 'cool high' if inside > hi + 2 else 'cool low' if inside > hi else 'off'
        why = _home_reason(act, args)
        shown = '%s (Hermes chose %s%s)' % (act, act, ': ' + why if why else '')
    act = shown.split(' (', 1)[0]
    why = shown.split(': ', 1)[1].rstrip(')') if ': ' in shown else ''
    shield = 'safety shield changed it' in shown
    answer = 'Hermes says %s for now' % ACT_WORDS.get(act, act)
    answer += (': ' + why + '.') if why else '.'
    if shield:
        answer += ' (Its safety rules came first: it had chosen something else.)'
    if not home and act == 'off':
        answer += r.choice([' Want me to plan the whole night, so you can see when it starts heating and what it costs?',
                            ' If you tell me when you\'re back and how cold it gets tonight, I can plan the whole night.', ''])
    return [{'role': 'user', 'content': q},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'home_decision', 'arguments': args}],
             'reasoning': thought('Hermes decides this, with its safety rules.', think)},
            {'role': 'tool', 'content': shown},
            {'role': 'assistant', 'content': answer[0].upper() + answer[1:],
             'reasoning': thought('Hermes chose %s; I\'ll say what that means and why.' % act, think)}]


VAGUE_NIGHTS = ('Keep a house warm through a winter night as cheaply as it can.', 'How should I heat my house tonight to save money?',
                'Plan my heating for tonight.', 'It\'s going to be freezing tonight. What should the heat pump do overnight?',
                'What\'s the cheapest way to keep the house warm overnight?', 'Run the heating tonight for me, as cheaply as you can.')


def _num(text, after, default=None):
    import re
    m = re.search(re.escape(after) + r'\s*\$?(-?[\d.]+)', text)
    return float(m.group(1).rstrip('.')) if m else default


def nights_chat(r, tools, think):
    """A whole night of a home's heating: Hermes flies it (home_plan), and Phaethon sums it up. When the question
    gives no numbers, Phaethon uses ordinary ones and says plainly what it assumed, never pretending they're the
    person's own."""
    vague = r.random() < 0.4
    winter = r.random() < 0.85
    outside = r.choice([-12, -8, -5, -3, -1, 0, 2, 4]) if winter else r.choice([8, 10, 12])
    args = {'inside': r.choice([17, 18, 18.5, 19, 19.5, 20, 21]), 'outside': outside}
    if vague:
        q = r.choice(VAGUE_NIGHTS)
        args.update(inside=19, outside=r.choice([-5, -3, 0]) if winter else 8, start='21:00', until='7:00', someone_home=True, price=0.15)
        assumed = ['19°C inside now', '%g°C outside, dropping to %g°C by 5 am' % (args['outside'], args['outside'] - 4),
                   'someone home all night', 'power at $0.15/kWh', 'an average house', 'from 9 pm to 7 am']
    else:
        start = r.choice([20, 21, 21.5, 22, 23])
        until = r.choice([6, 6.5, 7, 7.5, 8])
        args.update(start=wrap_clock(start), until=wrap_clock(until))
        bits = ['it\'s %g°C inside and %g°C out' % (args['inside'], outside)]
        if r.random() < 0.5:
            args['outside_low'] = outside - r.choice([2, 3, 4, 6])
            bits.append('it\'ll drop to %g°C' % args['outside_low'])
        if r.random() < 0.5:
            args['someone_home'] = False
            args['minutes_until_home'] = r.choice([20, 30, 45, 60, 90])
            bits.append('nobody\'s home until %s' % wrap_clock(start + args['minutes_until_home'] / 60))
        else:
            args['someone_home'] = True
        if r.random() < 0.35:
            args['leave'] = wrap_clock(r.choice([6.5, 7, 7.5]))
            if hours_of(args['leave']) >= hours_of(args['until']):
                args.pop('leave')
            else:
                bits.append('we leave at %s' % args['leave'])
        args['price'] = r.choice([0.11, 0.13, 0.15, 0.18, 0.24, 0.32])
        bits.append('power is $%.2f/kWh' % args['price'])
        if r.random() < 0.35:
            args['night_price'] = r.choice([0.06, 0.08, 0.1])
            bits.append('$%.2f from 11 pm to 7 am' % args['night_price'])
        if r.random() < 0.4:
            args['house'] = r.choice(['leaky', 'snug'])
            bits.append('the house is %s' % ('drafty' if args['house'] == 'leaky' else 'well insulated'))
        q = r.choice(['Plan the heating from %s to %s: %s.', 'Heat the house cheaply from %s until %s. %s.',
                      'What should the heat pump do tonight, %s to %s? %s.']) % (wrap_clock(start), wrap_clock(until), _cap('; '.join(bits)))
        assumed = [] if 'house' in args else ['an average house (tell me if it\'s drafty or well insulated)']
    shown = tools.run('home_plan', args)
    if shown.startswith('error'):
        return None
    lines_ = shown.splitlines()
    hours_ = [ln for ln in lines_ if ln.startswith('  ')]
    kwh = _num(shown, 'Electricity: ', 0)
    cost = _num(shown.split('Electricity:', 1)[1], 'kWh, ', 0)
    after = shown.split('ordinary thermostat:', 1)[1] if 'ordinary thermostat:' in shown else ''
    plain = _num(after, 'kWh, ', None) if after else None
    plain_cold = _num(after, 'below 20°C for ', 0) if after else 0
    coldest = _num(shown, 'coldest ', None)
    below = _num(shown, 'below 20°C for ', 0)
    by = 'Hermes' if shown.startswith('Planned by Hermes') else 'the ordinary thermostat (Hermes isn\'t trained here yet)'
    out = []
    if assumed:
        out.append(('I don\'t have your house\'s numbers, so I assumed ' if vague else 'I assumed ') + _and(assumed) +
                   ('. Tell me yours and I\'ll plan it again.' if vague else '.'))
    out.append('Here\'s the night %s planned, deciding every 5 minutes:' % by)
    out += hours_
    if coldest is not None:
        if 'not 20°C yet when they arrive' in shown:
            out.append('It starts warming the house before you\'re back, but it\'s a little under 20°C when you walk in and gets there soon after.')
        elif 'already 20°C or warmer' in shown:
            out.append('It\'s warm (20°C or more) by the time you\'re back.')
        out.append('While someone\'s home, %s.' % ('it never drops below 20°C' if not below else
                                                    'the coldest it gets is %.1f°C, and it\'s under 20°C for %d minutes in all' % (coldest, below)))
    if plain is None:
        vs = ''
    elif plain - cost >= 0.01:
        vs = ', $%.2f less than an ordinary thermostat' % (plain - cost)
    elif cost - plain >= 0.01:
        vs = ', $%.2f more than an ordinary thermostat%s' % (cost - plain, ', which would leave you under 20°C for %d minutes' % plain_cold
                                                             if plain_cold > below else '')
    else:
        vs = ', about what an ordinary thermostat would cost'
    out.append('It uses %.1f kWh, about $%.2f%s.' % (kwh, cost, vs))
    if args.get('night_price') is not None and 'heat' in ' '.join(hours_[-4:]):
        out.append('Most of the heating falls in the cheap night hours.')
    return [{'role': 'user', 'content': q},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'home_plan', 'arguments': args}],
             'reasoning': thought('A whole night: Hermes can fly it 5 minutes at a time with home_plan.' +
                                  (' They gave no numbers, so I\'ll use ordinary ones and say so.' if vague else ''), think)},
            {'role': 'tool', 'content': shown},
            {'role': 'assistant', 'content': '\n'.join(out), 'reasoning': thought('I\'ll show the plan and sum it up.', think)}]


def _cap(text):
    return text[:1].upper() + text[1:]


def _and(items):
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def wrap_clock(h):
    m = int(round(float(h) * 60)) % (24 * 60)
    return '%d:%02d' % (m // 60, m % 60)


def hours_of(t):
    h, m = str(t).split(':')
    return int(h) + int(m) / 60


# ── Nyx: the add-ons' tools ──────────────────────────────────────────────────────────────────────────────
SKILL_WORDS = ('plumbing', 'heating', 'electrical', 'carpentry', 'roofing', 'forklift', 'van')
JOB_WORDS = {'plumbing': ['Burst pipe', 'Leaky tap', 'Blocked drain', 'New toilet'], 'heating': ['Boiler service', 'No heat', 'Radiator leak'],
             'electrical': ['Rewire a light', 'Fuse keeps tripping', 'EV charger install'], 'carpentry': ['Hang a door', 'Fix the stairs', 'Shelves'],
             'roofing': ['Missing tiles', 'Gutter repair'], 'forklift': ['Unload the lorry', 'Move pallets'], 'van': ['Deliver parts', 'Collect returns'],
             '': ['Paint the hall', 'Tidy the yard', 'Fix a fence', 'Meter reading', 'Window seal', 'Assemble furniture']}
NAMES = ('Ana', 'Ben', 'Chloe', 'Dev', 'Ella', 'Finn', 'Gia', 'Hugo', 'Isla', 'Jay', 'Kim', 'Leo', 'Mia', 'Noah', 'Omar', 'Priya',
         'Quinn', 'Rosa', 'Sam', 'Tom', 'Uma', 'Vik', 'Wren', 'Yara', 'Zack')
STREETS = ('Oak St', 'Elm Rd', 'Mill Ln', 'High St', 'Park Ave', 'Church Rd', 'Lake Dr', 'Hill St')


def _clock(h):
    return '%d:%02d' % (int(h), int(round(h % 1 * 60)))


def jobs_chat(r, tools, think, k, root):
    """A crew's day (sometimes a company's), and half the time the day changes and Orion re-plans the rest."""
    big = r.random() < 0.25
    m = r.randint(6, 15) if big else r.randint(1, 4)
    n = r.randint(20, 45) if big else r.randint(3, 10)
    skills = r.sample(SKILL_WORDS, r.randint(1, 3))
    lat, lon = r.uniform(30, 47), r.uniform(-120, -72)
    rel_j, rel_p = 'crews/jobs_%d.csv' % k, 'crews/people_%d.csv' % k
    rows = []
    for i in range(n):
        sk = r.choice(skills + [''] * 2)
        what = '%s at %d %s' % (r.choice(JOB_WORDS[sk]), r.randint(1, 99), r.choice(STREETS))
        win = r.random() < 0.3
        start = r.choice([8, 9, 10, 11, 12, 13, 14])
        rows.append([what, r.choice([20, 30, 45, 60, 90, 120]), sk, '%d:00' % start if win else '', '%d:00' % (start + r.choice([2, 3])) if win else '',
                     r.choice([1, 2, 3, 3, 4, 5]), '', '%.4f' % (lat + r.uniform(-0.05, 0.05)), '%.4f' % (lon + r.uniform(-0.06, 0.06))])
    with open(os.path.join(root, rel_j), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['job', 'minutes', 'skill', 'from', 'to', 'priority', 'after', 'lat', 'lon'])
        w.writerows(rows)
    with open(os.path.join(root, rel_p), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'skills', 'start', 'end', 'lat', 'lon'])
        for p in r.sample(NAMES, m):
            st = r.choice([7, 8, 8, 9])
            w.writerow([p, '; '.join(r.sample(skills, r.randint(0, len(skills)))), '%d:00' % st, '%d:00' % (st + r.choice([4, 6, 8, 9])),
                        '%.4f' % (lat + r.uniform(-0.05, 0.05)), '%.4f' % (lon + r.uniform(-0.06, 0.06))])
    args = {'jobs': rel_j, 'people': rel_p}
    who = 'the team' if big else r.choice(['my crew', 'us', 'the two of us' if m == 2 else 'my team'])
    q = r.choice(['Plan the day for %s: the jobs are in %s and who\'s working is in %s.' % (who, rel_j, rel_p),
                  'Who should do which job today, and when? Jobs: %s. People: %s.' % (rel_j, rel_p),
                  '%s has today\'s jobs and %s has the crew. Make a plan.' % (rel_j, rel_p)])
    msgs = [{'role': 'user', 'content': q}]
    plan = tools.run('plan_jobs', args)
    msgs += [{'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'plan_jobs', 'arguments': args}],
              'reasoning': thought('Orion plans a crew\'s day and checks it; I\'ll ask it.', think)},
             {'role': 'tool', 'content': plan}]
    body = '\n'.join(ln for ln in plan.splitlines()[1:] if ln.strip() and not ln.startswith('checked'))
    if r.random() < 0.5 and rows:
        msgs.append({'role': 'assistant', 'content': 'Here\'s the plan Orion made (checked: skills, time windows, everyone home on time):\n' + body,
                     'reasoning': thought('I\'ll pass on the plan.', think)})
        at = r.choice([10.0, 10.5, 11.0, 11.5, 12.0, 13.0])
        late = r.choice(rows)[0]
        new = '%s at %d %s' % (r.choice(['Burst pipe', 'No heat', 'Power out', 'Leak through the ceiling', 'Urgent call-out']), r.randint(1, 99), r.choice(STREETS))
        rel_a = 'crews/urgent_%d.csv' % k
        with open(os.path.join(root, rel_a), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['job', 'minutes', 'skill', 'priority', 'lat', 'lon'])
            w.writerow([new, r.choice([30, 45, 60, 90]), r.choice(skills + ['']), 5, '%.4f' % lat, '%.4f' % lon])
        mins = r.choice([20, 30, 45, 60])
        q2 = r.choice(['It\'s %s now. "%s" is running %d minutes over, and %s just came in (it\'s in %s). Re-plan the rest of the day.',
                       'Change of plan at %s: "%s" is taking %d minutes longer, and there\'s a new job, %s (%s). What now?'])
        q2 = q2 % (_clock(at), late, mins, new, rel_a)
        args2 = dict(args, at=_clock(at), add=rel_a, late=['%s=%d' % (late, mins)])
        again = tools.run('plan_jobs', args2)
        body2 = '\n'.join(ln for ln in again.splitlines() if ln.strip() and not ln.startswith('checked'))
        msgs += [{'role': 'user', 'content': q2},
                 {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'plan_jobs', 'arguments': args2}],
                  'reasoning': thought('Orion can re-plan from %s: what\'s started carries on.' % _clock(at), think)},
                 {'role': 'tool', 'content': again},
                 {'role': 'assistant', 'content': 'Orion re-planned from %s (what\'s under way carries on):\n%s' % (_clock(at), body2),
                  'reasoning': thought('I\'ll pass on the new plan.', think)}]
    else:
        msgs.append({'role': 'assistant', 'content': 'Here\'s the plan Orion made (checked: skills, time windows, everyone home on time):\n' + body,
                     'reasoning': thought('I\'ll pass on the plan.', think)})
    return msgs


def charging_chat(r, tools, think):
    fleet = r.random() < 0.3
    now, need = r.randint(5, 60), r.choice([70, 80, 85, 90, 95, 100])
    plug, leave = r.choice([16.5, 17.0, 18.0, 18.5, 19.0, 20.0, 21.5, 23.0]), r.choice([5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0])
    args = {'battery_now': now, 'battery_needed': need, 'plug_in': _clock(plug), 'leave': _clock(leave)}
    if r.random() < 0.6:
        args['battery_kwh'] = r.choice([40, 58, 60, 64, 75, 77, 82, 100, 118, 135])
    if r.random() < 0.4:
        args['evening_price'], args['night_price'] = round(r.uniform(0.25, 0.6), 2), round(r.uniform(0.05, 0.15), 2)
    if fleet:
        args['cars'] = r.choice([5, 8, 12, 20, 25, 40, 60, 120, 300])
        q = r.choice(['We have %d delivery vans that come back at about %s with %d%% charge and must leave at %s with %d%%. When should we charge them?',
                      'Our fleet of %d electric vans: back around %s at %d%%, out again at %s needing %d%%. Plan the charging.'])
        q = q % (args['cars'], _clock(plug), now, _clock(leave), need)
    else:
        q = r.choice(['I plug my car in at %s with %d%% battery and leave at %s. I need %d%%. When should it charge?',
                      'My EV is at %d%% when I get home at %s. I leave at %s and want %d%%. What\'s the cheapest way to charge it?'])
        q = (q % (_clock(plug), now, _clock(leave), need)) if q.startswith('I plug') else (q % (now, _clock(plug), _clock(leave), need))
    if 'battery_kwh' in args:
        q += ' It\'s a %d kWh battery.' % args['battery_kwh']
    if 'evening_price' in args:
        q += ' Power is $%.2f/kWh in the evening and $%.2f at night.' % (args['evening_price'], args['night_price'])
    shown = tools.run('charge_plan', args)
    if shown.startswith('error'):
        return None
    return [{'role': 'user', 'content': q},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'charge_plan', 'arguments': args}],
             'reasoning': thought('Hermes plans charging around the prices and makes sure it\'s ready on time.', think)},
            {'role': 'tool', 'content': shown},
            {'role': 'assistant', 'content': 'Here\'s the charging plan:\n' + shown.split('\n', 1)[-1] if not fleet else shown.split(', planned by')[0] + ': '
             + shown.split(': ', 1)[-1], 'reasoning': thought('I\'ll pass on Hermes\'s plan.', think)}]


def building_chat(r, tools, think):
    args = {'outside': round(r.uniform(-12, 36), 0)}
    if r.random() < 0.7:
        args['size_kw'] = r.choice([20, 40, 60, 100, 150, 250, 400, 600])
    if r.random() < 0.5:
        args['how_full'] = round(r.uniform(0.3, 1.0), 1)
    if r.random() < 0.4:
        args['peak_price'], args['demand_charge'] = round(r.uniform(0.15, 0.5), 2), round(r.uniform(0.3, 2.0), 1)
    q = r.choice(['It\'ll be about %g°C today. How should we run the office\'s heating and cooling?',
                  'Plan our building\'s HVAC for a %g°C day.', 'What should the office\'s heat pumps do today? Average %g°C outside.'])
    q = q % args['outside']
    if 'size_kw' in args:
        q += ' The plant is %d kW.' % args['size_kw']
    if 'demand_charge' in args:
        q += ' Peak power is $%.2f/kWh and the demand charge is $%.1f per kW.' % (args['peak_price'], args['demand_charge'])
    shown = tools.run('building_plan', args)
    if shown.startswith('error'):
        return None
    last = shown.splitlines()[-1]
    return [{'role': 'user', 'content': q},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'building_plan', 'arguments': args}],
             'reasoning': thought('Hermes runs buildings zone by zone; I\'ll ask it for the day.', think)},
            {'role': 'tool', 'content': shown},
            {'role': 'assistant', 'content': 'Here\'s the day Hermes planned:\n' + '\n'.join(shown.splitlines()[1:-1]) + '\n' + last,
             'reasoning': thought('I\'ll pass on the plan and what it costs.', think)}]


def portfolio_chat(r, tools, think, k, root):
    from kepler import market
    n = r.randint(2, 4)
    rels = []
    for i in range(n):
        p = market.made_up(market.WARM + r.randint(300, 700), seed=r.randint(0, 10 ** 6))
        rel = 'markets/%s_%d.csv' % (r.choice(['fund', 'index', 'stock', 'etf']) + str(i + 1), k)
        with open(os.path.join(root, rel), 'w', newline='') as f:
            f.write('date,close\n' + ''.join('%s,%.4f\n' % (d, c) for d, c in zip(p.dates, p.close)))
        rels.append(rel)
    args = {'prices': rels}
    q = r.choice(['I hold %s. How should I split my money between them, and should I be in or out of each?',
                  'Run Kepler over %s as one account.', 'Our company keeps its reserve in %s. What would Kepler do with it?'])
    q = q % ', '.join(rels)
    shown = tools.run('portfolio', args)
    if shown.startswith('error'):
        return None
    return [{'role': 'user', 'content': q},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'portfolio', 'arguments': args}],
             'reasoning': thought('Kepler can trade them from one account; I\'ll ask it.', think)},
            {'role': 'tool', 'content': shown},
            {'role': 'assistant', 'content': 'Kepler\'s view (not financial advice):\n' + '\n'.join(shown.splitlines()[1:-1]),
             'reasoning': thought('I\'ll pass on what Kepler said, with the warning.', think)}]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    D = lines.settings('phaethon')['data']
    ap.add_argument('--out', default=os.path.join(lines.out('phaethon'), 'data'))
    ap.add_argument('--money', type=int, default=D['money'])
    ap.add_argument('--tables', type=int, default=D['tables'])
    ap.add_argument('--company', type=int, default=D['company'])
    ap.add_argument('--deliveries', type=int, default=D['deliveries'])
    ap.add_argument('--home', type=int, default=D['home'])
    ap.add_argument('--nights', type=int, default=D.get('nights', 0), help='a whole night of a home\'s heating (home_plan)')
    ap.add_argument('--models', default=None, help='a line\'s trained files (hermes/hermes-home.npz, orion/crew.npz...): the tools use them')
    ap.add_argument('--missing', type=int, default=D['missing'])
    ap.add_argument('--crews', type=int, default=D.get('crews', 0), help='Nyx: crews\' days, and re-planning them')
    ap.add_argument('--charging', type=int, default=D.get('charging', 0), help='Nyx: charging a car or a fleet')
    ap.add_argument('--buildings', type=int, default=D.get('buildings', 0), help='Nyx: an office\'s heating and cooling')
    ap.add_argument('--portfolios', type=int, default=D.get('portfolios', 0), help='Nyx: several markets in one account')
    ap.add_argument('--think', type=float, default=D['think'], help='share of conversations with thinking on')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    for d in ('tables', 'stops', 'crews', 'markets'):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    r = random.Random(args.seed)
    have_files = {'home': 'hermes/hermes-home.npz', 'routes': 'orion/orion.npz', 'crew': 'orion/crew.npz', 'ev': 'hermes/hermes-ev.npz',
                  'building': 'hermes/hermes-building.npz', 'trader': 'kepler/trader-base.npz'}
    models = {k: os.path.join(args.models, rel) for k, rel in have_files.items()
              if args.models and os.path.exists(os.path.join(args.models, rel))}
    if models:
        print('The tools use these trained files: %s' % ', '.join(sorted(models)), flush=True)
    tools = Tools(args.out, models)
    if args.portfolios and PORTFOLIO and tools.kepler and not os.path.exists(tools._trader_path()):
        import subprocess                                      # Kepler's base trader: about a minute, on the CPU
        print('Making Kepler\'s base trader for the portfolio questions (about a minute)...', flush=True)
        subprocess.run([sys.executable, 'trade.py', 'base'], cwd=tools.kepler, check=True)
    have = {'crews': bool(JOBS and tools.orion), 'charging': bool(CHARGE and tools.hermes and tools._hermes_has('ev')),
            'buildings': bool(BUILDING and tools.hermes and tools._hermes_has('building')),
            'portfolios': bool(PORTFOLIO and tools.kepler and os.path.exists(tools._trader_path()))}
    for kind, ok in have.items():
        if getattr(args, kind) and not ok:
            print('(no %s questions: update Phaethon, Orion, Hermes and Kepler with bash setup.sh)' % kind, flush=True)
    nyx = [spec for kind, spec in (('crews', JOBS), ('charging', CHARGE), ('buildings', BUILDING), ('portfolios', PORTFOLIO))
           if getattr(args, kind) and have[kind]]
    plan = [('money', args.money), ('tables', args.tables), ('company', args.company), ('deliveries', args.deliveries if tools.orion else 0),
            ('home', args.home), ('nights', args.nights if HOME_PLAN and tools.hermes else 0), ('missing', args.missing)] + [(kind, getattr(args, kind) if have[kind] else 0)
                                                               for kind in ('crews', 'charging', 'buildings', 'portfolios')]
    path = os.path.join(args.out, 'tools.jsonl')
    k = 0
    status = Status('phaethon', PHAETHON_STAGES)
    status.stage('practice data', total=sum(c for _, c in plan), unit='conversations')
    with open(path, 'w', encoding='utf-8') as f:
        for kind, count in plan:
            for _ in range(count):
                think = r.random() < args.think
                if kind == 'money':
                    msgs = money_chat(r, tools, think)
                elif kind in ('tables', 'company'):
                    msgs = table_chat(r, tools, think, kind, k, args.out)
                elif kind == 'deliveries':
                    msgs = delivery_chat(r, tools, think, k, args.out)
                elif kind == 'home':
                    msgs = home_chat(r, tools, think)
                elif kind == 'nights':
                    msgs = nights_chat(r, tools, think)
                elif kind == 'crews':
                    msgs = jobs_chat(r, tools, think, k, args.out)
                elif kind == 'charging':
                    msgs = charging_chat(r, tools, think)
                elif kind == 'buildings':
                    msgs = building_chat(r, tools, think)
                elif kind == 'portfolios':
                    msgs = portfolio_chat(r, tools, think, k, args.out)
                else:
                    msgs = missing_chat(r, tools, think, k, args.out)
                k += 1
                status.update(step=k, note='%s questions, with real tool answers' % kind)
                if not msgs:
                    continue
                s = specs(r, bool(tools.orion), nyx)
                for need in ({'deliveries': DELIVERIES, 'home': HOME, 'nights': HOME_PLAN, 'crews': JOBS, 'charging': CHARGE, 'buildings': BUILDING,
                              'portfolios': PORTFOLIO}.get(kind),):
                    if need and need not in s:
                        s.append(need)
                f.write(json.dumps({'kind': kind, 'think': think, 'tools': s,
                                    'messages': [{'role': 'system', 'content': SYSTEM}] + msgs}, ensure_ascii=False) + '\n')
            print('%-10s %5d' % (kind, count), flush=True)
    print('wrote %s (%d conversations)' % (path, k))
    status.update(step=k, note='%d conversations' % k)
    status.stage_done()


if __name__ == '__main__':
    main()
