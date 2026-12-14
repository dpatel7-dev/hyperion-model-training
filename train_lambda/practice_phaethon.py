"""Phaethon's everyday answers, from its teacher (Kimi K3.1 Pro), with Phaethon-Lambda's written character in front
of it (train_lambda/character.py). Questions of every kind: Dolly-15k's (databricks/databricks-dolly-15k,
CC BY-SA 3.0) and the first turns of UltraChat's (HuggingFaceH4/ultrachat_200k, MIT), which are longer and harder.
About a third are answered thinking first; the teacher's thinking is kept, so Phaethon learns to think as well as
to answer. Only plain, finished answers are kept (no tool calls here: its tool practice is made on the students'
pod, train_phaethon/make_data.py).

    python3 train_lambda/practice_phaethon.py      # with the teacher up: out-lambda/phaethon/data/general.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from common.paths import repo  # noqa: E402
from common.status import PHAETHON_STAGES, Status  # noqa: E402
from train_lambda import kimi  # noqa: E402
from train_lambda.character import with_character  # noqa: E402

repo('phaethon')
from phaethon.agent import SYSTEM  # noqa: E402
from phaethon.tools import CALC, LOOK  # noqa: E402


def questions(count, seed=0):
    """count questions, half Dolly's and half UltraChat's (as many as there are), shuffled."""
    from datasets import load_dataset
    r = random.Random(seed)
    dolly = [g['instruction'] + ('\n\n' + g['context'] if g.get('context') else '')
             for g in load_dataset('databricks/databricks-dolly-15k', split='train')
             if len(g['instruction']) + len(g.get('context') or '') < 3000]
    try:
        ultra = [g['prompt'] for g in load_dataset('HuggingFaceH4/ultrachat_200k', split='train_sft[:60000]') if 20 < len(g['prompt']) < 3000]
    except Exception as e:                                    # (UltraChat unreachable: Dolly alone)
        print('UltraChat isn\'t reachable (%s): Dolly\'s questions only' % str(e)[:100], flush=True)
        ultra = []
    r.shuffle(dolly)
    r.shuffle(ultra)
    half = count // 2 if ultra else count
    qs = dolly[:count - min(half, len(ultra))] + ultra[:half]
    r.shuffle(qs)
    return qs


def main(argv=None):
    P = lines.settings('phaethon', 'lambda')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(lines.out('phaethon', 'lambda'), 'data', 'general.jsonl'))
    ap.add_argument('--count', type=int, default=P['distill'])
    ap.add_argument('--think', type=float, default=P['data'].get('think', 0.35), help='the share answered thinking first')
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--most', type=int, default=3072, help='most tokens in an answer (thinking first: three times this)')
    ap.add_argument('--until', type=float, default=0, help='stop asking at this time (seconds since 1970)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    have = sum(1 for ln in open(a.out) if ln.strip()) if os.path.exists(a.out) else 0
    qs = questions(a.count * 3 // 2, a.seed)[have:]          # (more than needed: some answers aren't kept)
    system = with_character(SYSTEM)
    tools = [LOOK, CALC]
    status = Status('phaethon', PHAETHON_STAGES)
    status.stage('from the teacher', total=a.count, unit='answers')
    status.update(step=have, about='%s · its teacher (Kimi K3.1 Pro) answers %d questions in its character' % (lines.name('phaethon', 'lambda'), a.count),
                  force=True)
    r = random.Random(a.seed + have)
    plan = [(q, r.random() < a.think) for q in qs]
    lock, kept = threading.Lock(), [have]

    def one(item):
        q, think = item
        if kept[0] >= a.count or (a.until and time.time() > a.until):
            return None
        conv = [{'role': 'system', 'content': system}, {'role': 'user', 'content': q}]
        try:
            msg, fin = kimi.ask(conv, tools=tools, most=a.most * (3 if think else 1), kwargs=kimi.how(think))
        except Exception as e:
            print('  skipped one: %s' % str(e)[:100], flush=True)
            return None
        said = (msg.get('content') or '').strip()
        if fin != 'stop' or not said or msg.get('tool_calls') or '<tool_call>' in said:
            return None
        reply = {'role': 'assistant', 'content': said}
        th = kimi.thought(msg)
        if think and th:
            reply['reasoning_content'] = th
        return {'kind': 'general', 'think': bool(think and th), 'tools': tools, 'messages': conv + [reply], 'teacher': 'kimi-k3.1-pro'}

    t0 = time.time()
    with open(a.out, 'a', encoding='utf-8') as f, cf.ThreadPoolExecutor(a.threads) as pool:
        for row in pool.map(one, plan):
            if row and kept[0] < a.count:
                with lock:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    kept[0] += 1
                    if kept[0] % 50 == 0:
                        f.flush()
                        print('%d answers (%.0f min)' % (kept[0], (time.time() - t0) / 60), flush=True)
                    status.update(step=kept[0], note='the teacher answering, in Phaethon\'s character')
    print('wrote %s (%d answers)' % (a.out, kept[0]), flush=True)
    status.stage_done()
    return 0 if kept[0] else 1


if __name__ == '__main__':
    sys.exit(main())
