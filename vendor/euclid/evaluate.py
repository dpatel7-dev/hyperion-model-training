"""How good is Euclid? Each task in a .jsonl file (task, expect) goes to Euclid in a fresh workspace, and its
answer is checked: it finished, and what it made passes the task's check (size, watertight, pieces, on the bed).

    python3 -m euclid.evaluate tasks/starter.jsonl --endpoint ID --model NAME [--out runs/] [--most 5]

Writes results.json in --out, with every task's folder next to it (each has its own index.html).
"""
import argparse
import json
import os
import sys
import time

from . import agent, model, report
from .workspace import Workspace


def evaluate(tasks, chat, out, steps=30, think=False):
    rows = []
    for t in tasks:
        ws = Workspace(os.path.join(out, t['id']), t['task'])
        start = time.time()
        try:
            r = agent.run(t['task'], chat, ws=ws, steps=steps, think=think, expect=t.get('expect'))
        except model.ModelError as e:
            r = {'done': False, 'passed': False, 'summary': None, 'error': str(e)}
        report.build(ws.root)
        rows.append({'id': t['id'], 'task': t['task'], 'done': r['done'], 'passed': bool(r.get('passed')), 'seconds': round(time.time() - start, 1),
                     'error': r.get('error')})
        print('%s  %-10s %s' % ('✓' if rows[-1]['passed'] else '✗', t['id'], t['task'][:70]), flush=True)
    passed = sum(r['passed'] for r in rows)
    summary = {'passed': passed, 'of': len(rows), 'rows': rows}
    with open(os.path.join(out, 'results.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tasks')
    ap.add_argument('--endpoint'); ap.add_argument('--base-url'); ap.add_argument('--model', default='phaethon-code-nyx')
    ap.add_argument('--out', default='runs/' + time.strftime('%Y%m%d-%H%M%S'))
    ap.add_argument('--most', type=int, default=0); ap.add_argument('--steps', type=int, default=30); ap.add_argument('--think', action='store_true')
    a = ap.parse_args(argv)
    with open(a.tasks) as f:
        tasks = [json.loads(x) for x in f if x.strip()]
    if a.most:
        tasks = tasks[:a.most]
    if a.endpoint:
        chat = model.Runpod(a.endpoint, os.environ['RUNPOD_API_KEY'], a.model)
    elif a.base_url:
        chat = model.OpenAI(a.base_url, os.environ.get('OPENAI_API_KEY', ''), a.model)
    else:
        print('Say which model: --endpoint or --base-url', file=sys.stderr)
        return 2
    os.makedirs(a.out, exist_ok=True)
    s = evaluate(tasks, chat, a.out, steps=a.steps, think=a.think)
    print('\n%d of %d passed. Results: %s' % (s['passed'], s['of'], os.path.join(a.out, 'results.json')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
