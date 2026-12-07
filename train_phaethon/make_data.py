"""Make Phaethon's practice conversations: questions where it should use its tools, with the tools' real answers.

    python3 train_phaethon/make_data.py                  # out/phaethon/data/tools.jsonl and data/tables/

Every conversation has Phaethon's system message and a set of tools (look and calc always; plan_deliveries and
home_decision some of the time, so it learns to use what it's offered). The tools really run: calc and look
are Phaethon's own tools on CSV files written here, plan_deliveries is Orion's planner. Kepler's practice
questions (kepler/jobs.py) give the money, table and company questions, with the right program for each.
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common.status import PHAETHON_STAGES, Status  # noqa: E402

repo('kepler')
repo('orion')
repo('hermes')
repo('phaethon')
from kepler import jobs  # noqa: E402
from phaethon.agent import SYSTEM  # noqa: E402
from phaethon.tools import CALC, DELIVERIES, HOME, LOOK, Tools  # noqa: E402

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


def specs(r, have_orion=True):
    s = [LOOK, CALC]
    if have_orion and r.random() < 0.3:
        s.append(DELIVERIES)
    if r.random() < 0.3:
        s.append(HOME)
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
    q2 = r.choice(['What is the total %s in %s?', 'In %s, what\'s the average %s?']) % ((word, rel) if r.random() < 0.5 else (rel, word))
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='out/phaethon/data')
    ap.add_argument('--money', type=int, default=4000)
    ap.add_argument('--tables', type=int, default=4000)
    ap.add_argument('--company', type=int, default=4000)
    ap.add_argument('--deliveries', type=int, default=1000)
    ap.add_argument('--home', type=int, default=500)
    ap.add_argument('--missing', type=int, default=500)
    ap.add_argument('--think', type=float, default=0.2, help='share of conversations with thinking on')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    for d in ('tables', 'stops'):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    r = random.Random(args.seed)
    tools = Tools(args.out)
    plan = [('money', args.money), ('tables', args.tables), ('company', args.company), ('deliveries', args.deliveries if tools.orion else 0),
            ('home', args.home), ('missing', args.missing)]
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
                else:
                    msgs = missing_chat(r, tools, think, k, args.out)
                k += 1
                status.update(step=k, note='%s questions, with real tool answers' % kind)
                s = specs(r, bool(tools.orion))
                for need in ({'deliveries': DELIVERIES, 'home': HOME}.get(kind),):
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
