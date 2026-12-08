"""Practice for Phaethon-Code-Nyx: small Python problems, each with its tests, in a folder of its own, the way
Phaethon Code meets a real project: a file to write and tests to make pass. The problems are MBPP's (Mostly Basic
Python Problems, google-research-datasets/mbpp, CC BY 4.0): 974 of them.

    python3 train_code/tasks.py                   # out-nyx/code/tasks/0001 ... and tasks.jsonl
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import lines  # noqa: E402
from common.status import CODE_LEARN_STAGES, Status  # noqa: E402

TEST = 'python3 -m unittest -q test_solution'


def name_of(code):
    """The function the tests call: the first one the reference answer defines."""
    m = re.search(r'^def\s+(\w+)\s*\(', code, re.M)
    return m.group(1) if m else None


def task_text(row, fn):
    return ('%s\n\nWrite it in solution.py as a function called `%s` (the tests in test_solution.py call it). '
            'Make the tests pass, and don\'t change the tests.' % (row['text'].strip(), fn))


def write(row, folder):
    """One problem as a project: solution.py to write, test_solution.py with its asserts. Returns its task, or None."""
    fn = name_of(row['code'])
    asserts = [t.strip() for t in row['test_list'] if t.strip().startswith('assert')]
    if not fn or not asserts:
        return None
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'solution.py'), 'w') as f:
        f.write('# %s\n' % row['text'].strip().replace('\n', ' '))
    setup = (row.get('test_setup_code') or '').strip()
    body = '\n'.join('        ' + ln for ln in (setup.splitlines() + asserts))
    with open(os.path.join(folder, 'test_solution.py'), 'w') as f:
        f.write('import math  # noqa: F401\nimport re  # noqa: F401\nimport unittest\n\nfrom solution import *  # noqa: F401,F403\n\n\n'
                'class Solution(unittest.TestCase):\n    def test_it(self):\n%s\n\n\nif __name__ == "__main__":\n    unittest.main()\n' % body)
    return {'id': os.path.basename(folder), 'folder': folder, 'task': task_text(row, fn), 'test': TEST, 'function': fn}


def load_rows():
    from datasets import load_dataset
    rows = []
    for split in ('train', 'validation', 'test', 'prompt'):
        rows += list(load_dataset('google-research-datasets/mbpp', 'full', split=split))
    return rows


def make(rows, out):
    where = os.path.join(out, 'tasks')
    made = []
    for i, row in enumerate(rows):
        t = write(row, os.path.join(where, '%04d' % (i + 1)))
        if t:
            made.append(t)
    with open(os.path.join(out, 'tasks.jsonl'), 'w') as f:
        for t in made:
            f.write(json.dumps(t) + '\n')
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('code'))
    ap.add_argument('--most', type=int, default=None, help='only the first this many (a quick try)')
    a = ap.parse_args(argv)
    status = Status('code', CODE_LEARN_STAGES)
    status.stage('tasks', total=1, unit='set')
    rows = load_rows()[:a.most] if a.most else load_rows()
    made = make(rows, a.out)
    print('%d practice tasks in %s/tasks (from %d MBPP problems)' % (len(made), a.out, len(rows)), flush=True)
    status.update(step=1, note='%d practice tasks (MBPP)' % len(made), force=True)
    status.stage_done()


if __name__ == '__main__':
    main()
