"""Phaethon-Code-Nyx: Phaethon Code, trained for the first time, on its own fixes that passed the tests.

    tasks                 974 small Python problems with tests (MBPP), a folder each          (a minute)
    waiting for the GPU   until Kepler and Phaethon have finished with it
    practice              its brain (Qwen3.8-27B, this pod) works on every task, many at once;
                          the attempts whose tests pass are kept                                 (about 1-2 hours)
    learning              a LoRA on the brain, from those attempts                               (about 1-2 hours)
    ready                 the brain again, with what it learned on top                           (a few minutes)

    HYPERION_LINE=nyx python3 train_code/all.py       # (the studio's --line nyx starts this as Phaethon Code)
    python3 train_code/all.py --fresh                 # forget what's done and start again

A step that finished is remembered (out-nyx/code/.done-STEP); stopping in the middle of practice keeps every task
that passed.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import lines  # noqa: E402
from common import buildoff  # noqa: E402
from common import status as S  # noqa: E402
from common.paths import repo  # noqa: E402
from tools import code_brain  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def marker(out, stage):
    return os.path.join(out, '.done-' + stage.replace(' ', '-'))


def step(stage, script, out, status, extra=()):
    """Run one of train_code's scripts, its output shown as it goes. Returns its exit code."""
    cmd = [sys.executable, '-u', os.path.join(HERE, 'train_code', script), '--out', out] + list(extra)
    print('== %s: %s' % (stage, ' '.join(cmd[2:])), flush=True)
    code = subprocess.call(cmd, cwd=HERE)
    if code != 0:
        status = S.Status('code', S.CODE_LEARN_STAGES)
        status.failed('%s stopped (exit %d): press l to see why' % (stage, code))
    return code


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('code'))
    ap.add_argument('--fresh', action='store_true')
    a = ap.parse_args(argv)
    buildoff.ensure('code')                         # (a line that builds off another: what it starts from)
    os.makedirs(a.out, exist_ok=True)
    stages = S.CODE_LEARN_STAGES
    if a.fresh:
        for st in stages:
            if os.path.exists(marker(a.out, st)):
                os.remove(marker(a.out, st))
    first = not any(os.path.exists(marker(a.out, st)) for st in stages)
    status = S.Status('code', stages, fresh=first)
    C = lines.settings('code')
    status.update(about='%s · %s, learning from its own passed fixes' % (lines.name('code'), C['brain'].split('/')[-1]), force=True)
    if C.get('teacher'):                            # Lambda: its teacher practised on its own pod; here it only learns
        return taught(a, stages)
    where = repo('code')
    brain_env = {'MODEL': C['brain'], 'UTIL': '0.9'}       # the full-precision brain: what it learns on is what it practises with

    if not os.path.exists(marker(a.out, 'tasks')):
        if step('tasks', 'tasks.py', a.out, status):
            return 1
        open(marker(a.out, 'tasks'), 'w').close()

    if not os.path.exists(marker(a.out, 'practice')):
        status = S.Status('code', stages)
        status.stage('waiting for the GPU')
        code_brain.wait_for_gpu(status)
        status.stage_done()
        status.update(note='starting its brain to practise with (the first time it downloads it: 10-30 minutes)', force=True)
        if not code_brain.brain_alive(where):
            code, last = code_brain.start_brain(where, status, brain_env)
            if code != 0:
                status.failed('the brain didn\'t start: %s' % last)
                return code
        rc = step('practice', 'practice.py', a.out, status)
        code_brain.stop_brain(where)                      # the GPU is needed whole for learning
        if rc:
            return rc
        open(marker(a.out, 'practice'), 'w').close()

    if not os.path.exists(marker(a.out, 'learning')):
        code_brain.stop_brain(where)
        if step('learning', 'learn.py', a.out, status):
            return 1
        open(marker(a.out, 'learning'), 'w').close()

    status = S.Status('code', stages)
    status.stage('ready')
    lora = os.path.abspath(os.path.join(a.out, 'lora'))
    status.update(note='starting the brain with what it learned on top', force=True)
    code, last = code_brain.start_brain(where, status, dict(brain_env, LORA=lora))
    if code != 0:
        status.failed('the brain didn\'t start with its learning: %s' % last)
        return code
    open(marker(a.out, 'ready'), 'w').close()
    status.done('%s is ready: cd %s && python3 coder.py --check' % (lines.name('code'), where))
    print('== %s is ready: cd %s && python3 coder.py --check' % (lines.name('code'), where), flush=True)
    return 0


def taught(a, stages):
    """Lambda: the teacher's fixes that passed (practised on the teacher's pod, train_lambda/teacher.py) are already
    in OUT/practice.jsonl (train_lambda/fetch.py got them). Learn from them on its turn of the GPU, and that's all:
    the brain is served from Hugging Face, so nothing stays running here."""
    from common.gpulock import turn
    from train_lambda import fetch
    status = S.Status('code', stages)
    status.stage('from the teacher')
    data = os.path.join(a.out, 'practice.jsonl')
    if not os.path.exists(data):
        fetch.teacher_data('code')
    if not os.path.exists(data):
        status.failed('the teacher\'s practice isn\'t here (train_lambda/fetch.py): nothing to learn from')
        return 1
    extra, learn_from = fetch.computer_rows('code'), []      # (and the terminal jobs on its own computer)
    if extra:
        both = os.path.join(a.out, 'practice-and-computer.jsonl')
        with open(both, 'w', encoding='utf-8') as f:
            for ln in open(data, encoding='utf-8'):
                if ln.strip():
                    f.write(ln.rstrip('\n') + '\n')
            for row in extra:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        learn_from = ['--data', both]
    status.update(note='%d of the teacher\'s fixes that passed, and %d jobs on its own computer' % (
        sum(1 for _ in open(data)), len(extra)), force=True)
    status.stage_done()
    status.stage('waiting for the GPU')
    with turn('27b', status):
        status.stage_done()
        if not os.path.exists(marker(a.out, 'learning')):
            if step('learning', 'learn.py', a.out, status, learn_from):
                return 1
            open(marker(a.out, 'learning'), 'w').close()
    S.Status('code', stages).done('%s learned from its teacher\'s fixes that passed' % lines.name('code'))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        S.Status('code', S.CODE_LEARN_STAGES).failed('%s: %s' % (type(e).__name__, e))
        raise
