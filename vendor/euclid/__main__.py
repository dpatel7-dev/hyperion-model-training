"""Ask Euclid for a 3D model, from a terminal.

    python3 -m euclid "a phone stand, 80 mm wide, leaning back 60 degrees"
    python3 -m euclid "a 20 mm cube" --check '{"size": [20, 20, 20]}'

Which model does the thinking (until Euclid-Lambda is trained, one you already have):
    --endpoint ID      a RunPod serverless vLLM endpoint (with RUNPOD_API_KEY set), e.g. phaethon-code-nyx's
    --base-url URL     any OpenAI-compatible server (with OPENAI_API_KEY if it needs one)
    --model NAME       the model's name on that endpoint or server

Everything it does goes in a folder (--out, default euclid-<time>): the files, every version, the renders, and
index.html, a page of every step with the model in 3D. Open it in a browser (refresh while Euclid works).
"""
import argparse
import json
import os
import sys
import time

from . import agent, model, report
from .workspace import Workspace, openscad


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m euclid', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('task', help='what to make, in words')
    ap.add_argument('--out', default=None)
    ap.add_argument('--endpoint', default=os.environ.get('EUCLID_ENDPOINT'))
    ap.add_argument('--base-url', default=os.environ.get('EUCLID_BASE_URL'))
    ap.add_argument('--model', default=os.environ.get('EUCLID_MODEL', 'phaethon-code-nyx'))
    ap.add_argument('--think', action='store_true', help='let the model think before each step (slower)')
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--check', default=None, help='a check its answer must pass, as JSON (size, pieces, on_bed, ...)')
    a = ap.parse_args(argv)
    if not openscad():
        print('OpenSCAD isn\'t installed, so Euclid can write models but not render or check them. Get it from openscad.org.', file=sys.stderr)
    if a.endpoint:
        key = os.environ.get('RUNPOD_API_KEY')
        if not key:
            print('Set RUNPOD_API_KEY first (RunPod -> Settings -> API Keys).', file=sys.stderr)
            return 2
        chat = model.Runpod(a.endpoint, key, a.model, on_wait=lambda s, t: print('  (the model is %s: %d s)' % (s, t), end='\r', flush=True))
    elif a.base_url:
        chat = model.OpenAI(a.base_url, os.environ.get('OPENAI_API_KEY', ''), a.model)
    else:
        print('Say which model thinks: --endpoint (RunPod) or --base-url (any OpenAI-compatible server).', file=sys.stderr)
        return 2
    out = a.out or 'euclid-' + time.strftime('%Y%m%d-%H%M%S')
    ws = Workspace(out, a.task)

    def said(s):
        k = s.get('kind')
        if k == 'end':
            return
        line = {'ask': 'asked', 'think': 'thought', 'say': 'said: ' + s.get('text', '')[:200], 'write': 'wrote %s v%s' % (s.get('file'), s.get('version')),
                'render': 'rendered %s v%s%s' % (s.get('file'), s.get('version'), '' if s.get('ok') else ' (it failed)'),
                'picture': 'drew %s' % ', '.join(s.get('views') or []), 'check': 'checked: %s' % ('passed' if s.get('passed') else 'not yet'),
                'finish': 'finished: ' + s.get('summary', ''), 'problem': 'problem: ' + s.get('said', '')}.get(k, k)
        print('  %3d  %s' % (s['n'], line), flush=True)
        report.build(ws.root)
    print('Euclid is working in %s/ (open index.html there to watch)' % out)
    r = agent.run(a.task, chat, ws=ws, steps=a.steps, think=a.think, expect=json.loads(a.check) if a.check else None, on_step=said)
    report.build(ws.root)
    print('\n' + ('Done: ' + (r['summary'] or '') if r['done'] else 'It stopped before it finished.'))
    if r['passed'] is not None:
        print('Its check: ' + ('passed' if r['passed'] else 'didn\'t pass'))
    print('See every step: ' + os.path.join(ws.root, 'index.html'))
    return 0 if r['done'] else 1


if __name__ == '__main__':
    sys.exit(main())
