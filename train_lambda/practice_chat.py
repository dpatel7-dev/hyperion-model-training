"""Phaethon Writer's and Phaethon Tutor's practice, from Lambda's teacher (Kimi K3.1 Pro): requests a person would
send (an email under 110 words, a story with three given words, a hint that doesn't give the answer away, a quiz
whose answer key is right...), each answered with the sub-model's instructions in front of it, and kept only when
its check passes (train_lambda/chat_tasks.py). Phaethon-Lambda learns them with the same instructions in front, so
picking Writer or Tutor in Helios switches it to what it practised.

    python3 train_lambda/practice_chat.py      # with the teacher up: out-lambda/phaethon/data/chat.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from common import submodels  # noqa: E402
from common.status import Status  # noqa: E402
from train_lambda import chat_tasks, fetch, kimi  # noqa: E402
from train_lambda.character import with_character  # noqa: E402

STAGES = ['from the teacher']


def phaethon_system():
    """Phaethon's own instructions, with its character (what every Phaethon-Lambda conversation starts with)."""
    from common.paths import repo
    repo('phaethon')
    from phaethon.agent import SYSTEM
    return with_character(SYSTEM)


def teacher(think, most):
    def ask(messages):
        return kimi.ask(messages, most=most * (3 if think else 1), kwargs=kimi.how(think))
    return ask


def one_task(t, base, ask_for, attempts=2):
    """The teacher answers one request (up to attempts times); the row to learn from when its check passes, else None."""
    conv = [{'role': 'system', 'content': submodels.system(t['sub'], base)}, {'role': 'user', 'content': t['task']}]
    for k in range(attempts):
        think = k > 0                                        # (a second try thinks first)
        try:
            msg, fin = ask_for(think)(conv)
        except Exception as e:
            print('  %s: %s' % (t['id'], str(e)[:120]), flush=True)
            continue
        said = (msg.get('content') or '').strip()
        if fin != 'stop' or not said or msg.get('tool_calls'):
            continue
        ok, why = t['check'](said)
        if not ok:
            continue
        reply = {'role': 'assistant', 'content': said}
        th = kimi.thought(msg)
        if think and th:
            reply['reasoning_content'] = th
        return {'id': t['id'], 'kind': 'sub:' + t['id'].split('-')[-1], 'sub': t['sub'], 'think': bool(think and th), 'tries': k + 1,
                'tools': [], 'messages': conv + [reply], 'teacher': 'kimi-k3.1-pro'}
    return None


def main(argv=None, ask_for=None, base=None):
    C = lines.settings('chat', 'lambda')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=fetch.local('chat'))
    ap.add_argument('--writer', type=int, default=C['writer'])
    ap.add_argument('--tutor', type=int, default=C['tutor'])
    ap.add_argument('--attempts', type=int, default=C['attempts'])
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--most', type=int, default=1536)
    ap.add_argument('--until', type=float, default=0, help='stop asking at this time (seconds since 1970)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(ln).get('id') for ln in open(a.out) if ln.strip()}
    every = chat_tasks.make(a.writer, a.tutor, a.seed)
    todo = [t for t in every if t['id'] not in done]
    base = base if base is not None else phaethon_system()
    ask_for = ask_for or (lambda think: teacher(think, a.most))
    status = Status('chat', STAGES)
    status.stage('from the teacher', total=len(every), unit='requests')
    status.update(step=len(done), about='its teacher (Kimi K3.1 Pro) writes and tutors as Phaethon Writer and Phaethon Tutor (%d requests)' % len(every),
                  force=True)
    lock, kept = threading.Lock(), [len(done)]

    def one(t):
        if a.until and time.time() > a.until:
            return None
        return one_task(t, base, ask_for, a.attempts)

    t0 = time.time()
    with open(a.out, 'a', encoding='utf-8') as f, cf.ThreadPoolExecutor(a.threads) as pool:
        for row in pool.map(one, todo):
            if not row:
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()
                kept[0] += 1
                status.update(step=kept[0], note='%d replies that passed their check (%.0f min)' % (kept[0], (time.time() - t0) / 60))
    print('Writer and Tutor: %d replies kept, of %d requests' % (kept[0], len(every)), flush=True)
    status.stage_done()
    return 0 if kept[0] else 1


if __name__ == '__main__':
    sys.exit(main())
