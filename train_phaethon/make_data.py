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


def home_chat(r, think):
    inside, outside = round(r.uniform(14, 28), 1), round(r.uniform(-8, 34), 1)
    home, hour, price = r.random() < 0.7, round(r.uniform(0, 23.75) * 4) / 4, r.choice([0.13, 0.13, 0.36])
    lo, hi = (20.5, 23.5) if home else (16, 28)
    act = 'heat high' if inside < lo - 2 else 'heat low' if inside < lo else 'cool high' if inside > hi + 2 else 'cool low' if inside > hi else 'off'
    args = {'inside': inside, 'outside': outside, 'someone_home': home, 'minutes_until_home': 0 if home else r.choice([30, 90, 240]),
            'price': price, 'price_soon': r.choice([0.13, 0.36]), 'hour': hour}
    q = r.choice(['It\'s %s°C inside and %s°C out, %s. What should the heat pump do?',
                  'Inside %s°C, outside %s°C, %s. Heat, cool or nothing?']) % (inside, outside, 'we\'re home' if home else 'nobody\'s home')
    q += ' (It\'s %s, power is $%.2f/kWh.)' % ('%d:%02d' % (int(hour), int(hour % 1 * 60)), price)
    shown = '%s (Hermes chose %s)' % (act, act)
    return [{'role': 'user', 'content': q},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'home_decision', 'arguments': args}],
             'reasoning': thought('Hermes decides this, with its safety rules.', think)},
            {'role': 'tool', 'content': shown},
            {'role': 'assistant', 'content': 'Hermes says: %s.' % act + ('' if act == 'off' else ' (Its safety rules always come first.)'),
             'reasoning': thought('Pass on what Hermes chose.', think)}]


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
    tools = Tools(args.out)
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
            ('home', args.home), ('missing', args.missing)] + [(kind, getattr(args, kind) if have[kind] else 0)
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
                    msgs = home_chat(r, think)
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
                for need in ({'deliveries': DELIVERIES, 'home': HOME, 'crews': JOBS, 'charging': CHARGE, 'buildings': BUILDING,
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
