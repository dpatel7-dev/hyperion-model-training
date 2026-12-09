"""Phaethon-Aegis's practice conversations, in the format Kimi K3 (and GLM-5.3) learn from: OpenAI-style messages
with tools, tool calls (each with an id) and the tools' answers.

Two kinds:
  - Hyperion's own tools (calc, look, plan_deliveries, plan_jobs, charge_plan, building_plan, portfolio, ...),
    made by train_phaethon/make_data.py with the Aegis line's counts: every tool really runs, so every answer in
    them is right.
  - Connectors (MCP): tools from servers the person connects in Helios, named server__tool (files__read_file,
    github__list_issues, calendar__create_event, db__query, web__fetch). Small pretend servers answer, so the
    conversations hang together. They teach Hyperion's ways with any tool: pick the right one, give it what its
    schema asks, recover when it says no (a wrong file name: look, then try again), say what it's about to change
    and wait for the person's yes (Helios asks them), and never make up what a tool would have said.

    python3 train_aegis/phaethon_data.py                     # out-aegis/phaethon/data/{train,held}.jsonl
    python3 train_aegis/phaethon_data.py --only mcp --mcp 50 # just the connector ones (a quick look)
    python3 train_aegis/phaethon_data.py --swift             # also train-swift.jsonl (ms-swift's agent format, for GLM)
"""
import argparse
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402

SYSTEM = ('You are Phaethon, the largest of the models that run on Hyperion, a home-made AI chip, in its Aegis line. You are '
          'careful and honest. Use your tools for anything they can do: for any number use calc rather than working it out '
          'yourself, and for anything in the person\'s files, accounts or apps use their connectors. Before anything that '
          'changes something (writing a file, creating an issue or an event, sending a message), say what you will do; the '
          'person is asked to approve it. Never make up what a tool would say. If you are not sure, say so.')


def fn(name, description, props, required):
    return {'type': 'function', 'function': {'name': name, 'description': description,
                                             'parameters': {'type': 'object', 'properties': props, 'required': required}}}


S = {'type': 'string'}
I = {'type': 'integer'}
SERVERS = {
    'files': [fn('files__list_dir', 'List a folder\'s files.', {'path': S}, ['path']),
              fn('files__read_file', 'Read a text file.', {'path': S}, ['path']),
              fn('files__write_file', 'Write a text file (changes something: the person approves it first).', {'path': S, 'content': S},
                 ['path', 'content']),
              fn('files__search', 'Find files whose text contains something.', {'text': S, 'path': S}, ['text'])],
    'github': [fn('github__list_issues', 'A repository\'s issues.', {'repo': S, 'state': {'type': 'string', 'enum': ['open', 'closed', 'all']}},
                  ['repo']),
               fn('github__get_issue', 'One issue, with its text.', {'repo': S, 'number': I}, ['repo', 'number']),
               fn('github__create_issue', 'Open a new issue (changes something: the person approves it first).',
                  {'repo': S, 'title': S, 'body': S}, ['repo', 'title'])],
    'calendar': [fn('calendar__list_events', 'The events on a day (YYYY-MM-DD).', {'day': S}, ['day']),
                 fn('calendar__create_event', 'Add an event (changes something: the person approves it first).',
                    {'title': S, 'start': S, 'minutes': I}, ['title', 'start'])],
    'db': [fn('db__query', 'Run a read-only SQL query on the company database. Tables: orders(id, customer, total, day), '
              'customers(name, city).', {'sql': S}, ['sql'])],
    'web': [fn('web__fetch', 'Fetch a web page\'s text.', {'url': S}, ['url'])],
}
NAMES = ['notes', 'budget', 'plan', 'todo', 'report', 'ideas', 'invoice', 'readme', 'changelog', 'minutes']
WORDS = ['heat pump', 'battery', 'fleet', 'warehouse', 'deliveries', 'van 3', 'the Arty board', 'payroll', 'solar', 'Q3']
PEOPLE = ['Ana', 'Ben', 'Chloe', 'Dev', 'Eli', 'Femi', 'Grace', 'Hiro']


class World:
    """What the pretend servers know, made up fresh for each conversation."""

    def __init__(self, r):
        self.r = r
        self.files = {}
        for name in r.sample(NAMES, 4):
            ext = r.choice(['.md', '.txt', '.csv'])
            topic = r.choice(WORDS)
            self.files['docs/%s%s' % (name, ext)] = ('%s\n\n- %s\n- %s: %d\n' % (name.title(), topic, r.choice(PEOPLE), r.randint(2, 99)))
        self.repo = 'acme/%s' % r.choice(['hyperion-app', 'routes', 'billing', 'site'])
        self.issues = [{'number': n, 'title': '%s %s' % (r.choice(['Fix', 'Add', 'Speed up', 'Document']), r.choice(WORDS)),
                        'state': r.choice(['open', 'open', 'closed']), 'by': r.choice(PEOPLE)} for n in r.sample(range(1, 300), 5)]
        self.day = '2026-12-%02d' % r.randint(1, 28)
        self.events = sorted([{'title': '%s with %s' % (r.choice(['Call', 'Review', 'Lunch', 'Standup']), r.choice(PEOPLE)),
                               'start': '%s %02d:%02d' % (self.day, r.randint(8, 17), r.choice([0, 30])), 'minutes': r.choice([15, 30, 60])}
                              for _ in range(r.randint(0, 4))], key=lambda e: e['start'])
        self.orders = [{'id': i, 'customer': r.choice(PEOPLE), 'total': round(r.uniform(5, 900), 2), 'day': self.day} for i in range(1, 9)]

    def call(self, name, args):
        if name == 'files__list_dir':
            p = args['path'].rstrip('/')
            got = sorted(f.split('/', 1)[1] for f in self.files if f.startswith(p + '/'))
            return '\n'.join(got) if got else 'error: no folder %s' % p
        if name == 'files__read_file':
            return self.files.get(args['path'], 'error: no file %s' % args['path'])
        if name == 'files__search':
            got = [f for f, t in self.files.items() if args['text'].lower() in t.lower()]
            return '\n'.join(got) if got else 'nothing has "%s"' % args['text']
        if name == 'github__list_issues':
            want = args.get('state', 'open')
            got = [i for i in self.issues if want == 'all' or i['state'] == want]
            return json.dumps([{'number': i['number'], 'title': i['title'], 'state': i['state']} for i in got])
        if name == 'github__get_issue':
            i = next((i for i in self.issues if i['number'] == args['number']), None)
            return json.dumps(dict(i, body='Reported by %s. Steps to see it are in the thread.' % i['by'])) if i else 'error: no issue #%d' % args['number']
        if name == 'calendar__list_events':
            return json.dumps(self.events if args['day'] == self.day else [])
        if name == 'db__query':
            return 'customer,total\n' + '\n'.join('%s,%.2f' % (o['customer'], o['total']) for o in self.orders)
        if name == 'web__fetch':
            return 'error: that page didn\'t answer (timeout)'
        return 'done'


def call(i, name, args):
    return {'id': 'call_%d' % i, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args, ensure_ascii=False)}}


def mcp_chat(r):
    """One connector conversation: (tools offered, messages)."""
    w = World(r)
    offered = r.sample(sorted(SERVERS), r.randint(2, len(SERVERS)))
    kind = r.choice(['read', 'list_then_read', 'wrong_name', 'issues', 'issue', 'calendar', 'write', 'declined', 'sql', 'no_tool',
                     'web_down'])
    need = {'read': 'files', 'list_then_read': 'files', 'wrong_name': 'files', 'issues': 'github', 'issue': 'github', 'calendar': 'calendar',
            'write': r.choice(['files', 'github', 'calendar']), 'declined': 'github', 'sql': 'db', 'no_tool': None, 'web_down': 'web'}[kind]
    if need and need not in offered:
        offered.append(need)
    tools = [t for s in sorted(offered) for t in SERVERS[s]]
    m, k = [], [0]

    def use(name, args, then=None):
        k[0] += 1
        got = w.call(name, args) if then is None else then
        m.append({'role': 'assistant', 'content': '', 'tool_calls': [call(k[0], name, args)]})
        m.append({'role': 'tool', 'tool_call_id': 'call_%d' % k[0], 'name': name, 'content': got})
        return got

    f = r.choice(sorted(w.files))
    if kind == 'read':
        m.append({'role': 'user', 'content': 'What\'s in %s?' % f})
        got = use('files__read_file', {'path': f})
        m.append({'role': 'assistant', 'content': '%s says:\n\n%s' % (f, got.strip())})
    elif kind == 'list_then_read':
        stem = f.split('/')[1].rsplit('.', 1)[0]
        m.append({'role': 'user', 'content': 'Can you find my %s and tell me what it says?' % stem})
        use('files__list_dir', {'path': 'docs'})
        got = use('files__read_file', {'path': f})
        m.append({'role': 'assistant', 'content': 'It\'s %s:\n\n%s' % (f, got.strip())})
    elif kind == 'wrong_name':
        stem, ext = f.split('/')[1].rsplit('.', 1)
        wrong = 'docs/%s.%s' % (stem, 'docx' if ext != 'docx' else 'txt')
        m.append({'role': 'user', 'content': 'Read %s for me' % wrong})
        use('files__read_file', {'path': wrong})
        use('files__list_dir', {'path': 'docs'})
        got = use('files__read_file', {'path': f})
        m.append({'role': 'assistant', 'content': 'There\'s no %s, but there is %s, which I think you meant:\n\n%s' % (wrong, f, got.strip())})
    elif kind == 'issues':
        m.append({'role': 'user', 'content': 'What issues are open on %s?' % w.repo})
        got = json.loads(use('github__list_issues', {'repo': w.repo, 'state': 'open'}))
        m.append({'role': 'assistant', 'content': ('%d open:\n' % len(got) + '\n'.join('- #%d %s' % (i['number'], i['title']) for i in got))
                  if got else 'None: every issue on %s is closed.' % w.repo})
    elif kind == 'issue':
        i = r.choice(w.issues)
        m.append({'role': 'user', 'content': 'Who opened #%d on %s, and is it still open?' % (i['number'], w.repo)})
        use('github__get_issue', {'repo': w.repo, 'number': i['number']})
        m.append({'role': 'assistant', 'content': '%s opened #%d ("%s"), and it\'s %s.' % (i['by'], i['number'], i['title'],
                                                                                         'still open' if i['state'] == 'open' else 'closed now')})
    elif kind == 'calendar':
        m.append({'role': 'user', 'content': 'What do I have on %s?' % w.day})
        got = json.loads(use('calendar__list_events', {'day': w.day}))
        m.append({'role': 'assistant', 'content': '\n'.join('- %s, %s (%d min)' % (e['start'][11:], e['title'], e['minutes']) for e in got)
                  if got else 'Nothing: %s is clear.' % w.day})
    elif kind in ('write', 'declined'):
        yes = kind == 'write'
        if need == 'files':
            name, args = 'files__write_file', {'path': 'docs/summary.md', 'content': '# Summary\n\n%s\n' % r.choice(WORDS)}
            ask, did = 'Write a short summary file for me in docs', 'I\'ll write docs/summary.md'
        elif need == 'calendar':
            name, args = 'calendar__create_event', {'title': 'Review with %s' % r.choice(PEOPLE), 'start': '%s 15:00' % w.day, 'minutes': 30}
            ask, did = 'Put a 30-minute review with %s on %s at 3pm' % (args['title'][12:], w.day), 'I\'ll add "%s" at 15:00 on %s' % (args['title'], w.day)
        else:
            name, args = 'github__create_issue', {'repo': w.repo, 'title': 'Check %s' % r.choice(WORDS)}
            ask, did = 'Open an issue on %s to check %s' % (w.repo, args['title'][6:]), 'I\'ll open "%s" on %s' % (args['title'], w.repo)
        m.append({'role': 'user', 'content': ask})
        k[0] += 1
        m.append({'role': 'assistant', 'content': did + ' (you\'ll be asked to approve it).', 'tool_calls': [call(k[0], name, args)]})
        m.append({'role': 'tool', 'tool_call_id': 'call_%d' % k[0], 'name': name,
                  'content': 'done' if yes else 'the person said no: not done'})
        m.append({'role': 'assistant', 'content': 'Done.' if yes else 'OK, I haven\'t. Tell me if you\'d like it differently.'})
    elif kind == 'sql':
        m.append({'role': 'user', 'content': 'Who were our biggest customers on %s?' % w.day})
        use('db__query', {'sql': "SELECT customer, total FROM orders WHERE day = '%s'" % w.day})
        best = {}
        for o in w.orders:
            best[o['customer']] = best.get(o['customer'], 0) + o['total']
        top = sorted(best.items(), key=lambda kv: -kv[1])[:3]
        m.append({'role': 'assistant', 'content': '\n'.join('- %s: $%.2f' % kv for kv in top)})
    elif kind == 'web_down':
        url = 'https://example.com/%s' % r.choice(['prices', 'news', 'status'])
        m.append({'role': 'user', 'content': 'What does %s say today?' % url})
        use('web__fetch', {'url': url})
        m.append({'role': 'assistant', 'content': 'I couldn\'t get it: the page didn\'t answer. I won\'t guess what it says; want me to try again?'})
    else:
        m.append({'role': 'user', 'content': 'Can you %s?' % r.choice(['book me a flight to Lisbon', 'send a text to %s' % r.choice(PEOPLE),
                                                                     'pay the electricity bill'])})
        m.append({'role': 'assistant', 'content': 'I can\'t: none of the tools I have here can do that. If you connect one that can '
                                                   '(in Helios: /mcp add), I can.'})
    return tools, m


# ── Hyperion's own tools: make_data.py, converted ──────────────────────────────────────────────────────────────────
def openai(conv, k0=0):
    """A make_data conversation ({'name', 'arguments'} calls) in OpenAI's format, with ids."""
    out, k = [], k0
    for msg in conv['messages']:
        if msg['role'] == 'system':
            out.append({'role': 'system', 'content': SYSTEM})
            continue
        m = {'role': msg['role'], 'content': msg.get('content', '')}
        if msg.get('reasoning'):
            m['reasoning_content'] = msg['reasoning']
        if msg.get('tool_calls'):
            m['tool_calls'] = []
            for c in msg['tool_calls']:
                k += 1
                m['tool_calls'].append(call(k, c['name'], c['arguments']))
        if msg['role'] == 'tool':
            m['tool_call_id'] = 'call_%d' % k
            prev = next((x for x in reversed(out) if x.get('tool_calls')), None)
            if prev:
                m['name'] = prev['tool_calls'][-1]['function']['name']
        out.append(m)
    return {'kind': conv.get('kind'), 'tools': conv['tools'], 'messages': out}


def swift(conv):
    """ms-swift's agent format: tools as a JSON string, calls as role tool_call, answers as tool_response."""
    msgs = []
    for m in conv['messages']:
        if m.get('tool_calls'):
            if m.get('content'):
                msgs.append({'role': 'assistant', 'content': m['content']})
            for c in m['tool_calls']:
                msgs.append({'role': 'tool_call', 'content': json.dumps({'name': c['function']['name'],
                                                                          'arguments': json.loads(c['function']['arguments'])})})
        elif m['role'] == 'tool':
            msgs.append({'role': 'tool_response', 'content': m['content']})
        else:
            msgs.append({'role': m['role'], 'content': m['content']})
    return {'tools': json.dumps(conv['tools']), 'messages': msgs}


def check(conv):
    """Why a conversation is broken, or None: every call is to an offered tool, with what it requires, and answered."""
    names = {t['function']['name']: t['function'] for t in conv['tools']}
    open_ids = []
    for m in conv['messages']:
        for c in m.get('tool_calls') or []:
            f = c['function']
            if f['name'] not in names:
                return 'calls %s, which isn\'t offered' % f['name']
            args = json.loads(f['arguments'])
            missing = [p for p in names[f['name']]['parameters'].get('required', []) if p not in args]
            if missing:
                return '%s without %s' % (f['name'], ', '.join(missing))
            open_ids.append(c['id'])
        if m['role'] == 'tool':
            if m.get('tool_call_id') not in open_ids:
                return 'a tool answer for a call that wasn\'t made'
            open_ids.remove(m['tool_call_id'])
    if open_ids:
        return 'a call nobody answered'
    if conv['messages'][-1]['role'] != 'assistant':
        return 'it doesn\'t end with an answer'
    return None


def main(argv=None):
    L = lines.LINES['aegis']['phaethon']['data']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(lines.out('phaethon', 'aegis'), 'data'))
    ap.add_argument('--mcp', type=int, default=L['mcp'])
    ap.add_argument('--only', choices=('mcp', 'hyperion'))
    ap.add_argument('--held', type=float, default=0.02, help='the share kept back to check it on')
    ap.add_argument('--swift', action='store_true', help='also write train-swift.jsonl (ms-swift\'s format, for GLM-5.3)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    r = random.Random(a.seed)
    convs = []
    if a.only != 'mcp':
        made = os.path.join(a.out, 'hyperion')
        env = dict(os.environ, HYPERION_LINE='aegis')
        cmd = [sys.executable, '-u', os.path.join(HERE, 'train_phaethon', 'make_data.py'), '--out', made]
        for kind in ('money', 'tables', 'company', 'deliveries', 'home', 'missing', 'crews', 'charging', 'buildings', 'portfolios', 'think'):
            cmd += ['--' + kind, str(L[kind])]
        print('Hyperion\'s own tools (make_data.py, the Aegis counts)...', flush=True)
        subprocess.run(cmd, cwd=HERE, env=env, check=True)
        with open(os.path.join(made, 'tools.jsonl'), encoding='utf-8') as fh:
            convs += [openai(json.loads(ln)) for ln in fh]
    if a.only != 'hyperion':
        for _ in range(a.mcp):
            tools, msgs = mcp_chat(r)
            convs.append({'kind': 'mcp', 'tools': tools, 'messages': [{'role': 'system', 'content': SYSTEM}] + msgs})
    bad = [(i, why) for i, c in enumerate(convs) for why in [check(c)] if why]
    if bad:
        raise SystemExit('%d broken conversations, the first: %s' % (len(bad), bad[0]))
    r.shuffle(convs)
    cut = max(1, int(len(convs) * a.held)) if len(convs) > 10 else 0
    for name, part in (('held', convs[:cut]), ('train', convs[cut:])):
        with open(os.path.join(a.out, name + '.jsonl'), 'w', encoding='utf-8') as fh:
            for c in part:
                fh.write(json.dumps({'tools': c['tools'], 'messages': c['messages']}, ensure_ascii=False) + '\n')
    if a.swift:
        with open(os.path.join(a.out, 'train-swift.jsonl'), 'w', encoding='utf-8') as fh:
            for c in convs[cut:]:
                fh.write(json.dumps(swift(c), ensure_ascii=False) + '\n')
    kinds = {}
    for c in convs:
        kinds[c.get('kind') or '?'] = kinds.get(c.get('kind') or '?', 0) + 1
    print('wrote %s: %d to learn from, %d kept back (%s)' % (a.out, len(convs) - cut, cut, ', '.join('%s %d' % kv for kv in sorted(kinds.items()))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
