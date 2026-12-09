"""A model's training steps, one after the other, carrying on from where it got to. A step that finished is
remembered (OUT/.done-STEP) and not run again; a stopped step starts again (and the ones that can, carry on
from their last save). Kepler's and Orion's all.py use this; the studio starts them.
"""
import collections
import os
import subprocess
import sys

from .status import Status

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def marker(out, stage):
    return os.path.join(out, '.done-' + stage.replace(' ', '-'))


def run(job, stages, steps, out, fresh=False, about=None):
    """steps: [(stage, [script, arguments...])], scripts relative to this repo. Returns an exit code."""
    os.makedirs(out, exist_ok=True)
    if fresh:
        for stage, _ in steps:
            if os.path.exists(marker(out, stage)):
                os.remove(marker(out, stage))
    first = not any(os.path.exists(marker(out, s)) for s, _ in steps)
    status = Status(job, stages, fresh=first)
    if about:
        status.update(about=about, force=True)
    for stage, argv in steps:
        if os.path.exists(marker(out, stage)):
            print('== %s: done already' % stage, flush=True)
            continue
        argv = argv() if callable(argv) else argv
        cmd = [sys.executable, '-u', os.path.join(HERE, argv[0])] + list(argv[1:])
        print('== %s: %s' % (stage, ' '.join(cmd[2:])), flush=True)
        tail = collections.deque(maxlen=15)
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if line.strip():
                tail.append(line.rstrip())
        if p.wait() != 0:
            err = next((ln for ln in reversed(tail) if 'Error' in ln or 'error' in ln), tail[-1] if tail else 'it stopped')
            Status(job, stages).failed('%s: %s' % (stage, err))
            print('== %s failed (exit %d)' % (stage, p.returncode), flush=True)
            return p.returncode
        open(marker(out, stage), 'w').close()
    Status(job, stages).done()
    print('== %s is ready: %s/' % (job.capitalize(), out), flush=True)
    return 0
