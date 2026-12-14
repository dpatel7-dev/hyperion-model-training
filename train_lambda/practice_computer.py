"""Computer practice, worked by Lambda's teacher (Kimi K3.1 Pro) on a computer like the models' own (computer/), many
tasks at once. Each task is an everyday job (sort the photos, total the expenses, book the clinic, find the cheapest
umbrella...) with an exact check (computer/tasks.py). A run is kept, whole, only when its check passes and it finished
properly (it called done, then told the person what it did). Phaethon-Lambda learns from all of them; Phaethon
Code-Lambda from the terminal ones too.

    python3 train_lambda/practice_computer.py      # with the teacher up (train_lambda/kimi.py): out-lambda/computer/practice.jsonl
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
from common import lines  # noqa: E402
from common.status import Status  # noqa: E402
from computer import agent, tasks  # noqa: E402
from train_lambda import kimi  # noqa: E402
from train_lambda.practice_euclid import plain  # noqa: E402

STAGES = ['from the teacher']


def teacher_chat(most=4096):
    def chat(messages, specs):
        msg, fin = kimi.ask(messages, tools=specs, most=most, kwargs=kimi.how(False))
        return dict(msg, finish_reason=fin)
    return chat


def keep(r, ok):
    """A run worth learning from: its check passed, it called done, and its last reply is words to the person."""
    return bool(ok and r.get('done') and (r.get('answer') or '').strip())


def main(argv=None, chat=None):
    C = lines.settings('computer', 'lambda')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('computer', 'lambda'))
    ap.add_argument('--count', type=int, default=C['tasks'])
    ap.add_argument('--attempts', type=int, default=C['attempts'])
    ap.add_argument('--steps', type=int, default=C['steps'])
    ap.add_argument('--threads', type=int, default=24)
    ap.add_argument('--box', default='auto', help='the computers\' box (auto: the safest that works here)')
    ap.add_argument('--until', type=float, default=0, help='stop starting new tasks at this time (seconds since 1970)')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'practice.jsonl')
    done = set()
    if os.path.exists(path):
        done = {json.loads(ln).get('id') for ln in open(path) if ln.strip()}
    todo = [t for t in tasks.make(a.count) if t.id not in done]
    status = Status('computer', STAGES)
    status.stage('from the teacher', total=a.count, unit='tasks')
    status.update(step=len(done), about='its teacher (Kimi K3.1 Pro) does %d everyday jobs on its own computer' % a.count, force=True)
    lock, kept, tried = threading.Lock(), [len(done)], [0]
    root = tempfile.mkdtemp(prefix='computer-practice-')
    os.chmod(root, 0o755)                                    # (the box's own user has to reach its home folder)
    chat = chat or teacher_chat()

    def one(t):
        if a.until and time.time() > a.until:
            return None
        for k in range(a.attempts):
            folder = os.path.join(root, '%s-%d' % (t.id, k))
            try:
                c = t.start(folder, box=a.box, use_family=False, allow_plain=(a.box == 'plain'))   # (plain: only when asked for)
                r = agent.run(t.task, chat, c, steps=a.steps)
                ok, why = t.check(c)
                specs = c.specs()
            except Exception as e:                           # (one run that broke: the next try)
                print('  %s: %s' % (t.id, str(e)[:160]), flush=True)
                continue
            finally:
                with lock:
                    tried[0] += 1
                shutil.rmtree(folder, ignore_errors=True)
            if keep(r, ok):
                row = plain(r['messages'], t.task, specs)
                if row:
                    row.update(id=t.id, kind=t.kind, area=t.area, tries=k + 1, steps=r['steps'])
                    return row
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
                status.update(step=kept[0], note='%d jobs done right, of %d runs (%.0f min)' % (kept[0], tried[0], (time.time() - t0) / 60))
    shutil.rmtree(root, ignore_errors=True)
    print('Computer: %d jobs done right, of %d runs' % (kept[0], tried[0]), flush=True)
    status.stage_done()
    return 0 if kept[0] else 1


if __name__ == '__main__':
    sys.exit(main())
