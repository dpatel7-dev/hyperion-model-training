"""Lambda's teacher stage, on the teacher pod (8 B300s, $74.32 an hour): Kimi K3.1 Pro comes up, then teaches five
things at once, and only what checks out is kept:

    Phaethon        everyday answers in Phaethon-Lambda's character (train_lambda/practice_phaethon.py)
    Phaethon Code   MBPP's 974 tasks, worked in Phaethon Code's own tools; fixes whose tests pass (train_code/practice.py)
    Euclid          600 printable things, made in Euclid's OpenSCAD workspace, and 240 for its sub-models (Mechanism
                    Maker, Brick Maker, Case Maker); models that measure right (train_lambda/practice_euclid.py)
    The computer    800 everyday jobs on a computer like the models' own (files, a terminal, websites), 600 research
                    questions on the web (Phaethon Research) and 240 jobs for Phaethon Code's sub-models (Backend Dev,
                    Debugger, Frontend Stylist); runs whose check passes (train_lambda/practice_computer.py)
    Writer, Tutor   1,000 requests to Phaethon Writer and Phaethon Tutor; replies whose check passes
                    (train_lambda/practice_chat.py)

Then it saves them all to Hugging Face (dpateldev7/hyperion-lambda, teacher/), stops Kimi, and stops the pod.

The money stop: it counts the pod's time from when this starts (plus --spent, what the pod cost before), and stops
teaching early enough to save and stop by the teacher's limit (lines.py: lambda teacher most, $445). Nothing
taught is lost: each answer, fix and model is written down as soon as it's kept.

    HYPERION_LINE=lambda nohup python3 train_lambda/teacher.py --spent 4 > logs/lambda-teacher.log 2>&1 &
    cat out-lambda/status/teacher.json          # how it's going
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from train_lambda import fetch, kimi  # noqa: E402

SAVE_ROOM = 0.35            # hours of the teacher pod's price kept back for saving and stopping


def state_path():
    return os.path.join(HERE, lines.out(line='lambda'), 'status', 'teacher.json')


def write(st):
    st['updated'] = time.time()
    p = state_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = '%s.%d.tmp' % (p, os.getpid())
    with open(tmp, 'w') as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, p)


def deadline(t0, spent, price, most, hours):
    """When to stop teaching: before the money stop (with room to save) and before the planned hours run out."""
    by_money = t0 + max(0.0, (most - spent) / price - SAVE_ROOM) * 3600
    by_hours = t0 + hours * 3600
    return min(by_money, by_hours)


def count(path):
    try:
        return sum(1 for ln in open(path) if ln.strip())
    except OSError:
        return 0


def prepare():
    """What the teacher's work needs besides Kimi: OpenSCAD for Euclid, the Python packages, the model repos."""
    if subprocess.call(['which', 'openscad'], stdout=subprocess.DEVNULL) != 0:
        subprocess.call('apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openscad xvfb > /dev/null',
                        shell=True)
    subprocess.call(['bash', os.path.join(HERE, 'setup.sh')], cwd=HERE)
    subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'runpod', 'hf_transfer'])     # (stopping the pod; fast downloads)


def ready_checks():
    """Everything the five need, tried while Kimi downloads (so a problem costs minutes, not hours): Euclid renders and
    checks a cube in OpenSCAD, Phaethon Code's tasks are made and its box runs a test, Phaethon's questions load, Writer
    and Tutor's checks pass their worked replies (and fail an empty one), and every computer job, research question
    and code job passes after its worked answer and not before.
    Returns a list of problems (empty: all good)."""
    problems = []
    env = dict(os.environ, HYPERION_LINE='lambda')
    sys.path.insert(0, os.path.join(HERE, 'vendor'))
    try:
        import tempfile
        from euclid.workspace import Workspace
        ws = Workspace(tempfile.mkdtemp(), 'a 20 mm cube')
        ws.write('cube.scad', 'cube(20);', why='a check')
        if not ws.check('cube.scad', {'size': [20, 20, 20], 'pieces': 1, 'on_bed': True})['passed']:
            problems.append('Euclid: OpenSCAD rendered a 20 mm cube that didn\'t pass its check')
    except Exception as e:
        problems.append('Euclid: %s' % str(e)[:200])
    r = subprocess.run([sys.executable, '-u', 'train_code/tasks.py', '--out', lines.out('code', 'lambda')], cwd=HERE, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        problems.append('Phaethon Code\'s tasks: %s' % (r.stdout + r.stderr)[-300:])
    r = subprocess.run([sys.executable, '-c', 'from train_lambda import practice_phaethon as P; print(len(P.questions(50)))'],
                       cwd=HERE, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip().isdigit() or int(r.stdout.strip()) < 25:
        problems.append('Phaethon\'s questions: %s' % (r.stdout + r.stderr)[-300:])
    r = subprocess.run([sys.executable, '-c', 'from train_lambda import chat_tasks as c; '
                        'print(len([t for t in c.make(40, 40) if not t["check"](t["ref"])[0] or t["check"]("")[0]]))'],
                       cwd=HERE, env=env, capture_output=True, text=True)
    if r.returncode != 0 or r.stdout.strip() != '0':
        problems.append('Writer and Tutor\'s checks: %s' % (r.stdout + r.stderr)[-300:])
    r = subprocess.run([sys.executable, '-c', 'import json; from computer.tasks import selftest; print(json.dumps(selftest()))'],
                       cwd=HERE, env=env, capture_output=True, text=True)
    try:
        mode, bad = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        mode, bad = None, [(r.stdout + r.stderr)[-300:]]
    if bad:
        problems.append('the computer (%s box): %s' % (mode, '; '.join(bad)[:300]))
    return problems


def stop_pod():
    pod = os.environ.get('RUNPOD_POD_ID')
    if not pod:
        return 'no RUNPOD_POD_ID: stop this machine yourself'
    for cmd in (['runpodctl', 'stop', 'pod', pod], ['runpodctl', 'pod', 'stop', pod]):
        try:
            if subprocess.run(cmd, capture_output=True, timeout=120).returncode == 0:
                return 'stopped the pod'
        except (OSError, subprocess.SubprocessError):
            pass
    try:                                                     # (an image without runpodctl: RunPod's Python library)
        import runpod
        runpod.api_key = os.environ.get('RUNPOD_API_KEY')
        runpod.stop_pod(pod)
        return 'stopped the pod'
    except Exception as e:
        return 'couldn\'t stop the pod by itself (%s): stop it on runpod.io' % str(e)[:80]


def main(argv=None):
    T = lines.get('lambda')['teacher']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spent', type=float, default=0.0, help='what this pod cost before this started, in dollars')
    ap.add_argument('--price', type=float, default=T['price'])
    ap.add_argument('--most', type=float, default=T['most'])
    ap.add_argument('--hours', type=float, default=T['hours'])
    ap.add_argument('--keep-pod', action='store_true', help='don\'t stop the pod at the end')
    ap.add_argument('--skip-prepare', action='store_true')
    a = ap.parse_args(argv)
    t0 = time.time()
    until = deadline(t0, a.spent, a.price, a.most, a.hours)
    st = {'state': 'starting', 'started': t0, 'price': a.price, 'most': a.most, 'spent_before': a.spent, 'until': until, 'note': ''}

    def spent():
        return round(a.spent + (time.time() - t0) / 3600 * a.price, 2)

    def say(state=None, note=None, **k):
        if state:
            st['state'] = state
        if note is not None:
            st['note'] = note
            print('[teacher] %s' % note, flush=True)
        st.update(k, spent=spent())
        write(st)

    say('kimi', 'starting Kimi K3.1 Pro (the first time: about 1.6 TB to download); getting the rest ready meanwhile')
    kimi.start(wait=0)                                       # (in the background: it downloads while the rest gets ready)
    if not a.skip_prepare:
        prepare()
    problems = ready_checks()
    if problems:
        say('failed', 'not ready, so Kimi is stopped before it costs more: ' + '; '.join(problems))
        kimi.stop()
        if not a.keep_pod:
            say(note='%s. Then: %s' % (st['note'], stop_pod()))     # (keep why it stopped)
        return 1
    say('kimi', 'all five are ready to be taught; waiting for Kimi K3.1 Pro to come up')
    left = max(600, int(until - time.time()))
    if not kimi.start(wait=min(left, 5400)):
        say('failed', 'Kimi K3.1 Pro didn\'t come up: nothing was taught (see logs/kimi.log)')
        kimi.stop()
        if not a.keep_pod:
            say(note='%s. Then: %s' % (st['note'], stop_pod()))     # (keep why it stopped)
        return 1
    st['how'] = kimi.probe()
    say('teaching', 'Kimi is up: teaching Phaethon, Phaethon Code, Euclid, the computer jobs and Writer and Tutor at once, until %s' % time.strftime('%H:%M', time.localtime(until)))
    env = dict(os.environ, HYPERION_LINE='lambda', PHAETHON_BRAIN_URL=kimi.URL)
    logs = os.path.join(HERE, 'logs')
    os.makedirs(logs, exist_ok=True)
    jobs = {
        'phaethon': [sys.executable, '-u', 'train_lambda/practice_phaethon.py', '--until', str(until)],
        'code': [sys.executable, '-u', 'train_code/practice.py', '--brain', kimi.URL, '--threads', '32', '--until', str(until)],
        'euclid': [sys.executable, '-u', 'train_lambda/practice_euclid.py', '--until', str(until)],
        'computer': [sys.executable, '-u', 'train_lambda/practice_computer.py', '--until', str(until)],
        'chat': [sys.executable, '-u', 'train_lambda/practice_chat.py', '--until', str(until)],
    }
    procs = {}
    for job, cmd in jobs.items():
        log = open(os.path.join(logs, 'lambda-teacher-%s.log' % job), 'a')
        procs[job] = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      start_new_session=True)
    while any(p.poll() is None for p in procs.values()):
        counts = {j: count(fetch.local(j)) for j in procs}
        say(counts=counts, running=[j for j, p in procs.items() if p.poll() is None])
        if time.time() > until + 900:                         # (a job still going 15 minutes past its time: stop it)
            for p in procs.values():
                if p.poll() is None:
                    p.terminate()
        time.sleep(30)
    counts = {j: count(fetch.local(j)) for j in procs}
    exits = {j: p.returncode for j, p in procs.items()}
    say('saving', 'taught: %s. Saving to Hugging Face.' % ', '.join('%s %d' % (j, n) for j, n in counts.items()), counts=counts, exits=exits)
    kimi.stop()
    report = {'counts': counts, 'exits': exits, 'how': st.get('how'), 'spent': spent(), 'hours': round((time.time() - t0) / 3600, 2),
              'teacher': T['model'], 'finished': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}
    try:
        sent = fetch.upload(report)
        say('saved', 'saved %s' % ', '.join(sent), sent=sent)
    except Exception as e:
        say('failed', 'couldn\'t save to Hugging Face (%s): the files are still on the pod, in out-lambda/' % str(e)[:200])
        return 1                                             # (keep the pod: its files aren't saved anywhere else)
    if not a.keep_pod:
        say('done', '%s. Then: %s' % (st['note'], stop_pod()))
    return 0 if all(counts.values()) else 1


if __name__ == '__main__':
    os.environ.setdefault('HYPERION_LINE', 'lambda')      # (everything it starts follows)
    sys.exit(main())
