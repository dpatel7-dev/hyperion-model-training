"""Phaethon's five steps, one after the other, carrying on from where it got to.

    python3 train_phaethon/all.py                       # everything (or the rest of it, after a stop)
    python3 train_phaethon/all.py --base Qwen/Qwen3-4B  # another base
    HYPERION_LINE=nyx python3 train_phaethon/all.py     # Phaethon-Nyx (the studio's --line nyx does this)
    python3 train_phaethon/all.py --fresh               # forget what's done and start again

A step that finished is remembered (out/phaethon/.done-STEP) and not run again; the learning step carries on
from its last save. The studio (studio.py) starts this for you.
"""
import argparse
import collections
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import lines  # noqa: E402
from common import buildoff  # noqa: E402
from common.status import PHAETHON_STAGES, Status  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [('practice data', 'make_data.py', False), ('everyday answers', 'distill.py', True),
         ('learning', 'sft.py', True), ('export', 'export.py', False), ('verifier', 'verifier.py', False)]


def marker(out, stage):
    return os.path.join(out, '.done-' + stage.replace(' ', '-'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default=lines.settings('phaethon')['base'])
    ap.add_argument('--out', default=lines.out('phaethon'))
    ap.add_argument('--fresh', action='store_true')
    args = ap.parse_args(argv)
    buildoff.ensure('phaethon')                     # (a line that builds off another: what it starts from)
    os.makedirs(args.out, exist_ok=True)
    if args.fresh:
        for stage, _, _ in STEPS:
            if os.path.exists(marker(args.out, stage)):
                os.remove(marker(args.out, stage))
    first = not any(os.path.exists(marker(args.out, s)) for s, _, _ in STEPS)
    status = Status('phaethon', PHAETHON_STAGES, fresh=first and not os.path.exists(os.path.join(args.out, 'lora.pt')))
    status.update(about='%s · %s · LoRA, int8-aware%s' % (lines.name('phaethon'), args.base.split('/')[-1],
                                                          ' · taught by Phaethon Code\'s brain' if lines.settings('phaethon')['teacher'] else ''), force=True)
    for stage, script, takes_base in STEPS:
        if os.path.exists(marker(args.out, stage)):
            print('== %s: done already' % stage, flush=True)
            continue
        cmd = [sys.executable, '-u', os.path.join(HERE, script)]
        if takes_base:
            cmd += ['--base', args.base]
        cmd += {'make_data.py': ['--out', os.path.join(args.out, 'data')], 'distill.py': ['--out', os.path.join(args.out, 'data', 'general.jsonl')],
                'sft.py': ['--data', os.path.join(args.out, 'data'), '--out', args.out]}.get(script, ['--out', args.out])
        if script == 'sft.py':
            cmd += ['--resume']                  # carries on from out/phaethon/lora.pt if there is one
        print('== %s: %s' % (stage, ' '.join(cmd[1:])), flush=True)
        tail = collections.deque(maxlen=15)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")   # (a cut-off letter in a log line never stops it)
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if line.strip():
                tail.append(line.rstrip())
        if p.wait() != 0:
            err = next((ln for ln in reversed(tail) if 'Error' in ln or 'error' in ln), tail[-1] if tail else 'it stopped')
            Status('phaethon', PHAETHON_STAGES).failed('%s: %s' % (stage, err))
            print('== %s failed (exit %d)' % (stage, p.returncode), flush=True)
            return p.returncode
        open(marker(args.out, stage), 'w').close()
    print('== %s is ready: %s/' % (lines.name('phaethon'), args.out), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
