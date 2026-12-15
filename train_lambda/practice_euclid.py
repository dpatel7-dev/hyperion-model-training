"""Euclid's practice, worked by its teacher (Kimi K3.1 Pro) in Euclid's own OpenSCAD workspace, many tasks at once.
A run whose model passes its check (measured: size, pieces, watertight, flat on the bed) is kept, whole: every
OpenSCAD file it wrote, every render and check it asked for, and why. That's what Euclid-Lambda learns from. The
check is in the teacher's request; in what Euclid learns from, the request is the person's words alone. Its three
sub-models' tasks (gears, pegs and wheels; pieces that fit LEGO bricks; cases with lids) are worked with Euclid's
instructions followed by the sub-model's own (common/submodels.py), and learned with them.

    python3 train_lambda/practice_euclid.py        # with the teacher up (train_lambda/kimi.py): out-lambda/euclid/practice.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'vendor'))
from common import lines  # noqa: E402
from common import submodels  # noqa: E402
from common.status import EUCLID_STAGES, Status  # noqa: E402
from train_lambda import euclid_tasks, kimi  # noqa: E402


def euclid():
    try:
        from euclid import agent, tools
        from euclid.workspace import Workspace
    except ImportError:                                      # (vendor/euclid is a copy of github.com/dpatel7-dev/Euclid)
        raise SystemExit('Euclid isn\'t here: vendor/euclid is missing.')
    return agent, tools, Workspace


def teacher_chat(most=6144):
    """Euclid's model: the teacher, without thinking out loud (its reasoning still comes back, and is kept)."""
    def chat(messages, specs, think=False):
        msg, fin = kimi.ask(messages, tools=specs, most=most * (2 if think else 1), kwargs=kimi.how(think))
        msg = dict(msg)
        msg['finish_reason'] = fin
        return msg
    return chat


def plain(messages, task, specs):
    """A run as it's learned from: the request is the person's words (no check), each tool call's arguments an object."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if v is not None and k not in ('reasoning', 'reasoning_content', 'finish_reason')}
        if m.get('role') == 'user' and len(out) == 1:
            m['content'] = task
        if m.get('tool_calls'):
            calls = []
            for c in m['tool_calls']:
                f = c.get('function', {})
                args = f.get('arguments')
                if isinstance(args, str):
                    try:
                        args = json.loads(args or '{}')
                    except ValueError:
                        return None
                calls.append({'id': c.get('id'), 'type': 'function', 'function': {'name': f.get('name'), 'arguments': args}})
            m['tool_calls'] = calls
        out.append(m)
    return {'messages': out, 'tools': specs}


def all_tasks(count, subs):
    """Everyday printable things and its sub-models' tasks, interleaved so a short run gets some of each."""
    sets = [euclid_tasks.make(count), euclid_tasks.make_subs(subs)]
    out = []
    for i in range(max(len(s) for s in sets)):
        out += [s[i] for s in sets if i < len(s)]
    return out


def system_for(t, base):
    """Euclid's instructions, then its sub-model's (if the task is one of theirs)."""
    return submodels.system(t['sub'], base) if t.get('sub') else base


def main(argv=None):
    E = lines.settings('euclid', 'lambda')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('euclid', 'lambda'))
    ap.add_argument('--count', type=int, default=E['tasks'])
    ap.add_argument('--subs', type=int, default=E.get('subs', 0), help='tasks for its sub-models')
    ap.add_argument('--attempts', type=int, default=E['attempts'])
    ap.add_argument('--steps', type=int, default=E['steps'])
    ap.add_argument('--threads', type=int, default=24)
    ap.add_argument('--until', type=float, default=0, help='stop starting new tasks at this time (seconds since 1970)')
    a = ap.parse_args(argv)
    agent, tools, Workspace = euclid()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'practice.jsonl')
    done = set()
    if os.path.exists(path):
        done = {json.loads(ln).get('id') for ln in open(path) if ln.strip()}
    every = all_tasks(a.count, a.subs)
    todo = [t for t in every if t['id'] not in done]
    status = Status('euclid', EUCLID_STAGES)
    status.stage('from the teacher', total=len(every), unit='models')
    status.update(step=len(done), about='%s · its teacher (Kimi K3.1 Pro) makes %d models in its workspace' % (lines.name('euclid', 'lambda'), len(every)),
                  force=True)
    lock, kept, tried = threading.Lock(), [len(done)], [0]
    root = tempfile.mkdtemp(prefix='euclid-practice-')
    chat = teacher_chat()

    def one(t):
        if a.until and time.time() > a.until:
            return None
        for k in range(a.attempts):
            folder = os.path.join(root, '%s-%d' % (t['id'], k))
            try:
                r = agent.run(t['task'], chat, ws=Workspace(folder, t['task']), steps=a.steps, expect=t['expect'],
                              system=system_for(t, agent.SYSTEM) if t.get('sub') else None)   # (None: Euclid's own)
            except Exception as e:                           # (one run that broke: the next try)
                print('  %s: %s' % (t['id'], str(e)[:120]), flush=True)
                continue
            finally:
                with lock:
                    tried[0] += 1
            if r.get('done') and r.get('passed'):
                row = plain(r['messages'], t['task'], tools.SPECS)
                shutil.rmtree(folder, ignore_errors=True)
                if row:
                    row.update(id=t['id'], sub=t.get('sub'), tries=k + 1)
                    return row
            shutil.rmtree(folder, ignore_errors=True)
        return None

    t0 = time.time()
    with open(path, 'a', encoding='utf-8') as f, cf.ThreadPoolExecutor(a.threads) as pool:
        for row in pool.map(one, todo):
            if not row:
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()
                kept[0] += 1
                status.update(step=kept[0], note='%d models checked out, of %d runs (%.0f min)' % (kept[0], tried[0], (time.time() - t0) / 60))
    shutil.rmtree(root, ignore_errors=True)
    print('Euclid: %d models checked out, of %d runs' % (kept[0], tried[0]), flush=True)
    status.stage_done()
    return 0 if kept[0] else 1


if __name__ == '__main__':
    sys.exit(main())
