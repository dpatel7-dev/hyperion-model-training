"""Lambda's students, on the students' pod (one B300, $9.29 an hour), once the teacher stage is saved:

    1. the teacher's work comes back from Hugging Face (train_lambda/fetch.py)
    2. the studio starts all six: Kepler, Hermes and Orion learn on from the biggest models so far; Phaethon, Phaethon
       Code and Euclid take turns on the GPU for their LoRAs on the 27B (Phaethon's check last)
    3. the saver sends each to Hugging Face as it finishes; the spending guard stops the pod when nothing is left,
       or at the line's money stop ($450 for the whole run, the teacher stage counted in)

    HYPERION_LINE=lambda python3 train_lambda/students.py --spent 210      # --spent: what the teacher stage cost
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402


def main(argv=None):
    L = lines.get('lambda')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spent', type=float, required=True, help='what Lambda has cost so far (the teacher stage), in dollars')
    ap.add_argument('--price', type=float, default=L['price'])
    ap.add_argument('--most', type=float, default=L['most'])
    ap.add_argument('--no-stop-pod', action='store_true')
    a = ap.parse_args(argv)
    if a.spent >= a.most - a.price:
        raise SystemExit('Lambda has cost $%.2f of its $%.0f already: not enough left to train the students.' % (a.spent, a.most))
    os.environ['HYPERION_LINE'] = 'lambda'
    import studio
    from train_lambda import fetch
    got = fetch.teacher_data()
    print('The teacher\'s work is here for: %s' % (', '.join(got) or 'nothing'), flush=True)
    for j in studio.ORDER:
        print(studio.start(j), flush=True)
    repo = L['hf']['files']
    print(studio.start_saver(repo) or 'The saver is running.', flush=True)
    log = open(os.path.join(HERE, studio.LOGS + 'guard.log'), 'a')
    cmd = [sys.executable, '-u', 'tools/guard.py', '--most', str(a.most), '--price', str(a.price), '--repo', repo, '--spent', str(a.spent)]
    if not a.no_stop_pod:
        cmd.append('--stop-pod')
    subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    print('The guard stops everything at $%.0f in all (the teacher\'s $%.2f counted)%s.' % (a.most, a.spent, '' if a.no_stop_pod else ', and stops the pod'),
          flush=True)
    return 0


if __name__ == '__main__':
    os.environ.setdefault('HYPERION_LINE', 'lambda')      # (everything it starts follows)
    sys.exit(main())
