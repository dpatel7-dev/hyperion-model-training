"""Phaethon-Lambda learns, on the students' pod (the studio starts this):

    practice data      its tools, really run (train_phaethon/make_data.py): plans, sums, nights, crews, cars...
    from the teacher   its teacher's everyday answers, in its character, its sub-models' practice (Writer, Tutor and
                       Research, each with its own instructions) and its computer jobs (made on the teacher's pod)
    waiting for the GPU
    learning           a LoRA on Qwen3.8-27B from both (train_code/learn.py --job phaethon), the same base as
                       Phaethon Code and Euclid, so one endpoint serves all three
    check              the retrain's questions, against Phaethon-Aether (train_lambda/check.py): it has to do at least
                       as well, or nothing is saved

    HYPERION_LINE=lambda python3 train_lambda/phaethon.py
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from common import status as S  # noqa: E402
from common.gpulock import turn  # noqa: E402
from train_lambda import fetch  # noqa: E402
from train_lambda.character import with_character  # noqa: E402


def marker(out, step):
    return os.path.join(out, '.done-' + step.replace(' ', '-'))


def openai_message(m):
    """One of Phaethon's messages in the shape the 27B's chat template reads (OpenAI's): tool calls as
    {type, function: {name, arguments}} with the arguments an object, and its thinking as reasoning_content."""
    m = {k: v for k, v in m.items() if v is not None}
    if 'reasoning' in m:
        r = m.pop('reasoning')
        if r and m.get('role') == 'assistant':
            m['reasoning_content'] = r
    if m.get('tool_calls'):
        calls = []
        for k, c in enumerate(m['tool_calls']):
            f = c.get('function') or c
            args = f.get('arguments') or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    return None
            calls.append({'id': c.get('id') or 'call_%d' % k, 'type': 'function', 'function': {'name': f.get('name'), 'arguments': args}})
        m['tool_calls'] = calls
    if 'content' not in m:
        m['content'] = ''
    return m


def convert(row):
    """A practice or teacher conversation, ready to learn from (None if it can't be read)."""
    msgs = []
    for m in row.get('messages') or []:
        m = openai_message(m)
        if m is None:
            return None
        msgs.append(m)
    if not msgs or not any(m.get('role') == 'assistant' for m in msgs):
        return None
    if msgs[0].get('role') == 'system':
        msgs[0] = dict(msgs[0], content=with_character(msgs[0].get('content')))
    tools = [t if t.get('type') == 'function' else {'type': 'function', 'function': t} for t in (row.get('tools') or [])]
    return {'kind': row.get('kind'), 'messages': msgs, 'tools': tools}


def build(out):
    """practice.jsonl: the tool practice, the teacher's answers and its sub-models' practice together. Returns how many
    of each."""
    counts = {}
    with open(os.path.join(out, 'practice.jsonl'), 'w', encoding='utf-8') as f:
        for name in ('tools.jsonl', 'general.jsonl', 'chat.jsonl'):
            p = os.path.join(out, 'data', name)
            n = 0
            for ln in open(p, encoding='utf-8') if os.path.exists(p) else []:
                if not ln.strip():
                    continue
                row = convert(json.loads(ln))
                if row:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    n += 1
            counts[name.split('.')[0]] = n
        n = 0
        for row in fetch.computer_rows('phaethon'):          # (its own computer: the teacher's checked jobs)
            row = convert(row)
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                n += 1
        counts['computer'] = n
    return counts


def run(cmd):
    print('== %s' % ' '.join(cmd[1:]), flush=True)
    return subprocess.call(cmd, cwd=HERE)


def main():
    out = os.path.join(HERE, lines.out('phaethon'))
    os.makedirs(out, exist_ok=True)
    stages = S.PHAETHON_STAGES
    status = S.Status('phaethon', stages, fresh=not os.path.exists(marker(out, 'practice data')))
    status.update(about='%s · a LoRA on %s, taught by Kimi K3.1 Pro' % (lines.name('phaethon'), lines.settings('phaethon')['base'].split('/')[-1]),
                  force=True)
    if not os.path.exists(marker(out, 'practice data')):
        if run([sys.executable, '-u', os.path.join(HERE, 'train_phaethon', 'make_data.py'), '--out', os.path.join(out, 'data')]):
            S.Status('phaethon', stages).failed('practice data stopped: press l to see why')
            return 1
        open(marker(out, 'practice data'), 'w').close()
    status = S.Status('phaethon', stages)
    status.stage('from the teacher')
    if not os.path.exists(fetch.local('phaethon')):
        fetch.teacher_data('phaethon')
    if not os.path.exists(fetch.local('chat')):
        fetch.teacher_data('chat')                           # (Writer's and Tutor's: learned too when they're there)
    if not os.path.exists(fetch.local('phaethon')):
        status.failed('the teacher\'s answers aren\'t here (train_lambda/fetch.py): nothing to learn from')
        return 1
    counts = build(out)
    status.update(note='%d tool conversations, %d of the teacher\'s answers, %d Writer and Tutor replies and %d computer jobs' % (
        counts.get('tools', 0), counts.get('general', 0), counts.get('chat', 0), counts.get('computer', 0)), force=True)
    status.stage_done()
    status.stage('waiting for the GPU')
    with turn('27b', status):
        status.stage_done()
        if not os.path.exists(marker(out, 'learning')):
            if run([sys.executable, '-u', os.path.join(HERE, 'train_code', 'learn.py'), '--job', 'phaethon', '--out', out]):
                S.Status('phaethon', stages).failed('learning stopped: press l to see why')
                return 1
            open(marker(out, 'learning'), 'w').close()
        status = S.Status('phaethon', stages)
        status.stage('check')
        if run([sys.executable, '-u', os.path.join(HERE, 'train_lambda', 'check.py'), out]):
            S.Status('phaethon', stages).failed('check: it didn\'t do as well as Phaethon-Aether (check.json). It isn\'t saved.')
            return 1
        status.stage_done()
    with open(os.path.join(out, 'check.json')) as f:
        passed = json.load(f).get('passed', '')
    S.Status('phaethon', stages).done('%s learned from its teacher; the check: %s' % (lines.name('phaethon'), passed))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        S.Status('phaethon', S.PHAETHON_STAGES).failed('%s: %s' % (type(e).__name__, e))
        raise
