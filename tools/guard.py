"""The spending guard: the studio's money stop. It runs by itself in the background, so closing the studio (or the
browser) doesn't stop it.

Every minute it adds up what this pod has cost so far: the time it has been running, times your price an hour. When
that gets near your limit (--most), it stops the training (every model keeps its last save, and carries on from it
if you start it again), saves what's there to Hugging Face, and, with --stop-pod, stops the pod so it costs nothing
more. With --stop-pod it also stops the pod as soon as everything has trained and been saved, so a finished pod
never sits there costing money overnight.

    python3 tools/guard.py --most 950 --price 7.99 --stop-pod      (the studio starts it for you)

The pod's cost is worked out here, from the time and the price you gave: RunPod's own page is the real bill. (A
stopped pod still costs a little for its disk, a few cents a day; terminate it once your models are saved.)

How it's going: out-<line>/status/guard.json (the studio and the dashboard show it), and logs/guard.log.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import studio  # noqa: E402
from common import lines  # noqa: E402
from common import status as S  # noqa: E402

EVERY = 60
SAVE_ROOM = 0.5           # hours of the pod's price kept back for saving and stopping


def path():
    return os.path.join(S.ROOT, 'guard.json')


def read():
    try:
        with open(path()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write(state):
    state['updated'] = time.time()
    state['pid'] = os.getpid()
    tmp = path() + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(state, f)
    os.replace(tmp, path())


def running():
    st = read()
    return bool(st and st.get('state') == 'watching' and studio.alive(st.get('pid')))


def first_start():
    """When this line's training first started (the earliest of its models), or None."""
    starts = [st.get('started') for st in (S.read(j) for j in studio.ORDER) if st and st.get('started')]
    return min(starts) if starts else None


def tick(state, now, every=EVERY):
    """Add the time since the last look (never more than two looks' worth: a pod that was stopped in between wasn't
    costing anything), and work out the spending."""
    last = state.get('last') or now
    state['seconds'] = state.get('seconds', 0.0) + max(0.0, min(now - last, 2 * every))
    state['last'] = now
    state['spent'] = round(state['seconds'] / 3600.0 * state['price'], 2)
    return state['spent']


GOING = ('running', 'starting')
FINISHED = ('done', 'ready')              # (Phaethon Code is "ready" once it has learned and its brain is up)


def everything_done():
    """Nothing this pod started is still going, and the saver has saved what finished. A model this pod never started
    doesn't count (a pod that only trains Phaethon Code doesn't wait for the other four), and Phaethon Code does
    (the pod used to stop while it was still to come)."""
    states = {j: studio.job_state(j)[0] for j in studio.ORDER}
    started = {j: s for j, s in states.items() if s != 'new'}
    if not started or any(s in GOING for s in started.values()):
        return False
    saver = studio.saver_state()
    return not saver or saver.get('state') in ('done', 'off')


def unfinished():
    """The models this pod started that stopped without finishing (they failed, or were stopped)."""
    states = {j: studio.job_state(j)[0] for j in studio.ORDER}
    return [j for j, s in states.items() if s not in ('new',) + GOING + FINISHED]


def done_note(spent):
    left = unfinished()
    if not left:
        return 'Everything trained and saved, at about $%.2f.' % spent
    names = ' and '.join(lines.name(j) for j in left)
    return ('Nothing was still running, at about $%.2f: what finished is saved, but %s stopped without finishing '
            '(see logs/). ' % (spent, names))


def stop_pod(state):
    pod = os.environ.get('RUNPOD_POD_ID')
    if not pod:
        state['note'] = 'Not on a RunPod pod (no RUNPOD_POD_ID): stop this machine yourself.'
        return False
    for cmd in (['runpodctl', 'stop', 'pod', pod], ['runpodctl', 'pod', 'stop', pod]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if r.returncode == 0:
                state['note'] = 'Stopped the pod (%s).' % pod
                return True
        except (OSError, subprocess.SubprocessError):
            continue
    try:                                                     # (an image without runpodctl: RunPod's Python library)
        import runpod
        runpod.api_key = os.environ.get('RUNPOD_API_KEY')
        runpod.stop_pod(pod)
        state['note'] = 'Stopped the pod (%s).' % pod
        return True
    except Exception:
        pass
    state['note'] = 'Couldn\'t stop the pod by itself: stop it on runpod.io (Pods > your pod > Stop).'
    return False


def save_everything(repo):
    """Save every model's files as they are now (finished or not), once."""
    if not studio.hf_token():
        return 'no Hugging Face token on this pod: nothing was saved there (the files are still on the pod)'
    r = subprocess.run([sys.executable, '-u', 'tools/autosave.py', '--repo', repo, '--now'], cwd=HERE, capture_output=True, text=True,
                       timeout=4 * 3600)
    return 'saved' if r.returncode == 0 else (r.stdout + r.stderr)[-300:]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--most', type=float, required=True, help='the most this pod may cost, in dollars')
    ap.add_argument('--price', type=float, required=True, help='what the pod costs an hour, in dollars')
    ap.add_argument('--stop-pod', action='store_true', help='stop the pod once everything is saved, or the money runs out')
    ap.add_argument('--repo', default=studio.LINE['hf']['files'])
    ap.add_argument('--every', type=float, default=EVERY)
    ap.add_argument('--spent', type=float, help='what this pod has cost so far, if it isn\'t starting from nothing '
                                                '(RunPod shows it); default: counted from when this line\'s training began')
    ap.add_argument('--fresh', action='store_true', help='count from now (training carried on in a new session, on a new pod)')
    a = ap.parse_args(argv)
    os.makedirs(S.ROOT, exist_ok=True)
    state = read() or {}
    if a.fresh or a.spent is not None:
        state['seconds'] = (a.spent or 0.0) / a.price * 3600.0
    elif 'seconds' not in state:                               # (the first time: count from when training started)
        began = first_start()
        state['seconds'] = max(0.0, time.time() - began) if began else 0.0
    state.update(most=a.most, price=a.price, stop_pod=a.stop_pod, state='watching', last=time.time(), note='')
    write(state)
    print('Guarding the spending: about $%.2f so far, stops at $%.2f%s.' % (
        tick(state, time.time(), a.every), a.most, ', then stops the pod' if a.stop_pod else ''), flush=True)
    calm = 0
    while True:
        spent = tick(state, time.time(), a.every)
        if spent >= a.most - a.price * SAVE_ROOM:
            state.update(state='stopping', note='About $%.2f spent: stopping the training and saving what\'s there.' % spent)
            write(state)
            print(state['note'], flush=True)
            studio.stop_all()
            studio.stop_saver()
            state['saved'] = save_everything(a.repo)
            if a.stop_pod:
                write(state)
                stop_pod(state)
            state['state'] = 'stopped'
            state['note'] = ('Stopped at about $%.2f, your limit. ' % spent) + state.get('note', '')
            write(state)
            print(state['note'], flush=True)
            return 0
        quiet = everything_done() if a.stop_pod else False
        calm = calm + 1 if quiet else 0              # two looks in a row: a job being restarted isn't "nothing running"
        if calm >= 2:
            state.update(state='done', note=done_note(spent))
            write(state)
            stop_pod(state)
            write(state)
            print(state['note'], flush=True)
            return 0
        write(state)
        time.sleep(a.every)


if __name__ == '__main__':
    sys.exit(main())
