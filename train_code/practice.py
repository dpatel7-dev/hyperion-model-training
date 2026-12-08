"""Phaethon Code practises: every task (tasks.py), worked on by its own brain on this pod, many at once. An attempt
whose tests pass at the end is kept, whole (what it read, what it ran, what it wrote, and why): that's what
Phaethon-Code-Nyx learns from. Up to --attempts tries a task, until one passes.

    python3 train_code/practice.py          # with the brain running (all.py starts it): out-nyx/code/practice.jsonl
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import lines  # noqa: E402
from common.paths import repo  # noqa: E402
from common.status import CODE_LEARN_STAGES, Status  # noqa: E402

repo('code')
from phaethon_code import agent  # noqa: E402
from phaethon_code import sandbox as box  # noqa: E402
from phaethon_code.brain import Brain  # noqa: E402
from phaethon_code.tools import Workbench  # noqa: E402


def plain(messages):
    """The conversation as it's learned from: the thinking left out (the chat template drops earlier turns' anyway),
    and each tool call's arguments as an object."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if k not in ('reasoning_content', 'step')}
        if m.get('tool_calls'):
            calls = []
            for c in m['tool_calls']:
                args = c['function']['arguments']
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        return None                     # a call it couldn't even write: not something to learn
                calls.append({'id': c.get('id'), 'type': 'function', 'function': {'name': c['function']['name'], 'arguments': args}})
            m['tool_calls'] = calls
        out.append(m)
    return out


def attempt(brain, sb, t, steps, work_root):
    """One try at one task, in a copy of its folder. Returns (passed, the conversation, the tools it had)."""
    work = tempfile.mkdtemp(prefix=t['id'] + '-', dir=work_root)
    try:
        shutil.copytree(t['folder'], work, dirs_exist_ok=True)
        if hasattr(sb, 'give'):
            sb.give(work)
        bench = Workbench(work, sb, test=t['test'], test_timeout=60, use_family=False)
        r = agent.work(brain, bench, t['task'], steps=steps, context_chars=60000)
        with open(os.path.join(work, 'test_solution.py')) as f, open(os.path.join(t['folder'], 'test_solution.py')) as g:
            same = f.read() == g.read()                     # (changing the tests doesn't count)
        code, _, _ = sb.run(t['test'], work, timeout=60)
        return code == 0 and same and r.done, r.messages, bench.specs()
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    C = lines.settings('code')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('code'))
    ap.add_argument('--attempts', type=int, default=C.get('attempts', 2))
    ap.add_argument('--steps', type=int, default=24, help='the most tool calls one attempt makes')
    ap.add_argument('--threads', type=int, default=16, help='tasks worked on at once (the brain takes them together)')
    ap.add_argument('--brain', default=os.environ.get('PHAETHON_BRAIN_URL', 'http://127.0.0.1:8000/v1'))
    a = ap.parse_args(argv)
    tasks = [json.loads(ln) for ln in open(os.path.join(a.out, 'tasks.jsonl'))]
    path = os.path.join(a.out, 'practice.jsonl')
    done = set()
    if os.path.exists(path):                                 # carrying on: the tasks it already passed stay passed
        done = {json.loads(ln)['id'] for ln in open(path)}
    todo = [t for t in tasks if t['id'] not in done]
    status = Status('code', CODE_LEARN_STAGES)
    status.stage('practice', total=len(tasks), unit='tasks')
    brain = Brain(a.brain, temperature=0.7, wait=600)
    sb = box.Sandbox('auto', ask=False)
    work_root = tempfile.mkdtemp(prefix='practice-')
    print('Practising %d tasks (%d passed already) with %s, %d at once, in a %s box' % (len(todo), len(done), brain.model, a.threads, sb.mode),
          flush=True)
    lock, t0 = threading.Lock(), time.time()
    counts = {'passed': len(done), 'tried': len(done)}

    def one(t):
        for k in range(a.attempts):
            try:
                ok, messages, specs = attempt(brain, sb, t, a.steps, work_root)
            except Exception as e:                           # one task going wrong doesn't stop the others
                print('  %s: %s' % (t['id'], str(e)[:120]), flush=True)
                continue
            conv = plain(messages) if ok else None
            if conv:
                with lock, open(path, 'a') as f:
                    f.write(json.dumps({'id': t['id'], 'try': k + 1, 'tools': specs, 'messages': conv}) + '\n')
                return True
        return False

    with cf.ThreadPoolExecutor(a.threads) as pool:
        for ok in pool.map(one, todo):
            counts['tried'] += 1
            counts['passed'] += bool(ok)
            status.update(step=counts['tried'], note='%d of %d passed (%.0f min)' % (counts['passed'], counts['tried'], (time.time() - t0) / 60))
            if counts['tried'] % 25 == 0:
                print('%d tried, %d passed (%.0f min)' % (counts['tried'], counts['passed'], (time.time() - t0) / 60), flush=True)
    shutil.rmtree(work_root, ignore_errors=True)
    rate = counts['passed'] / max(1, counts['tried'])
    status.metric('practice passed', rate, '%d%%' % round(100 * rate))
    print('passed %d of %d tasks: %s' % (counts['passed'], counts['tried'], path), flush=True)
    status.stage_done()


if __name__ == '__main__':
    main()
