"""Save each model to Hugging Face by itself, as soon as it finishes: the studio's "Save by itself" switch.

It runs in the background, so it carries on if you close the studio (or the browser). Every minute it looks at
each model; when one is done, its files go up to your private repo (files already saved there, unchanged, are
skipped). It stops by itself once everything that was training has finished and is saved.

    hf auth login                                  # once, on this pod (a "Write" token)
    python3 tools/autosave.py                      # (the studio starts this for you)
    python3 tools/autosave.py --repo my-models     # another repo (default: hyperion-models)

How it's going: out/status/save.json (the studio shows it), and logs/save.log.
"""
import argparse
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import studio  # noqa: E402
from common import status as S  # noqa: E402

EVERY = 60


def path():
    return os.path.join(S.ROOT, 'save.json')


def write(state):
    state['updated'] = time.time()
    state['pid'] = os.getpid()
    tmp = path() + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(state, f)
    os.replace(tmp, path())


def read():
    try:
        with open(path()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def running():
    """Is the saver going (its process alive)?"""
    st = read()
    return bool(st and st.get('state') in ('watching', 'saving') and studio.alive(st.get('pid')))


class Quiet:
    """What studio.hf_upload expects of the studio, without a screen."""

    def __init__(self):
        self.upload, self.busy, self.forget_token = None, True, False

    def say(self, text, *a, **k):
        print(text, flush=True)


def unsaved(done_jobs, repo):
    """The files of finished models that aren't saved to repo yet (or changed since)."""
    try:
        with open(os.path.join(S.ROOT, 'uploaded.json')) as f:
            every = json.load(f)
    except (OSError, ValueError):
        every = {}
    out = []
    for j in done_jobs:
        for loc, rem, to in studio.files_of(j):
            p = os.path.join(studio.HERE, loc)
            have = every.get((to or repo).split('/')[-1], {})
            if have.get(rem) != [os.path.getsize(p), int(os.path.getmtime(p))]:
                out.append((loc, rem, to))
    return out


def once(token, repo, state, everything=False):
    """One look: save whatever has finished (everything: every model's files as they are now, finished or not).
    Returns True when there's nothing left to wait for."""
    states = {j: studio.job_state(j)[0] for j in studio.SAVED}
    if everything:
        states = {j: 'done' for j in states}
    going = [j for j, s in states.items() if s in ('running', 'starting')]
    if going:
        state['seen'] = True
    # (Phaethon Code is "done" once it's learned: its card says ready, or stopped if its brain was stopped since)
    done = [j for j, s in states.items() if s == 'done' or (j == 'code' and s in ('ready', 'stopped') and (S.read('code') or {}).get('state') == 'done')]
    todo = unsaved(done, state.get('repo_id') or repo)
    state['waiting_for'] = going
    if todo:
        ui = Quiet()
        state['state'] = 'saving'
        sending = {t[1] for t in todo}
        earlier = [f for f in state.get('files', []) if f['rem'] not in sending]   # what it saved before stays shown
        t = threading.Thread(target=studio.hf_upload, args=(ui, token, repo, False, todo), daemon=True)
        t.start()
        while t.is_alive():
            if ui.upload:
                state['files'] = earlier + ui.upload['files']
                state['repo_id'] = ui.upload.get('repo')
            write(state)
            time.sleep(1)
        up = ui.upload or {}
        state['files'], state['repo_id'] = earlier + up.get('files', []), up.get('repo') or state.get('repo_id')
        if up.get('error'):
            state.update(state='failed', error=up['error'])
            write(state)
            return True
        state['saved_jobs'] = sorted(set(state.get('saved_jobs', [])) | set(done))
        print('saved %s' % ', '.join(t[1] for t in todo), flush=True)
    finished = bool((state.get('seen') or everything) and not going)       # (what was done is saved now, too)
    state['state'] = 'done' if finished else 'watching'
    write(state)
    return finished


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', default=studio.LINE['hf']['files'])
    ap.add_argument('--every', type=float, default=EVERY, help='seconds between looks')
    ap.add_argument('--until-done', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--now', action='store_true', help='save every model\'s files as they are now, once (the spending guard uses this)')
    a = ap.parse_args(argv)
    os.makedirs(S.ROOT, exist_ok=True)
    state = {'state': 'watching', 'repo': a.repo, 'files': [], 'started': time.time()}
    token = studio.hf_token()
    if not token:
        state.update(state='failed', error='No Hugging Face token on this pod: run hf auth login, or turn it on from the studio\'s menu (it asks).')
        write(state)
        print(state['error'], flush=True)
        return 1
    write(state)
    print('Saving to Hugging Face by itself (%s), as each model finishes.' % a.repo, flush=True)
    while not once(token, a.repo, state, everything=a.now):
        time.sleep(a.every)
    if state['state'] == 'failed':
        print(state.get('error'), flush=True)
        return 1
    print('Everything that trained is saved to huggingface.co/%s.' % state.get('repo_id', a.repo), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
