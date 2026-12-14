"""Finish Kepler-Aegis's trading base on a small CPU pod (it needs no GPU).

The B200 run stopped at round 1,260 of 3,200 (December 11): `trader-base` was at 1,260 of 1,600 and
`trader-base-short` hadn't started. This gets the saved files from Hugging Face, carries on from them on every core,
saves to Hugging Face every 20 minutes and at the end, then stops the pod.

    HYPERION_LINE=aegis python3 train_aegis/finish_trading_base.py --price 0.28 --most 3.5

It stops by --most (keeping 15 minutes' worth back for saving). How it's going: out-aegis/status/finish.json,
and logs/trading-base.log (the training itself).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402

FILES = ['trader-base.npz', 'trader-base-last.npz', 'trader-base-short.npz', 'trader-base-short-last.npz']
HF_USER = os.environ.get('HF_USER', 'dpateldev7')
SAVE_EVERY = 20 * 60
SAVE_ROOM = 0.25          # hours of the price kept back for the last save and stopping


def repo_id():
    return '%s/%s' % (HF_USER, lines.LINES[lines.current()]['hf']['files'])


def folder():
    return os.path.join(HERE, lines.out('kepler'))


def get(out, api=None):
    """Download whatever of FILES is saved (the run carries on from them). Returns the names it got."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get('HF_TOKEN') or None)
    have = set(api.list_repo_files(repo_id()))
    got = []
    os.makedirs(out, exist_ok=True)
    for name in FILES:
        if 'kepler/' + name in have:
            api.hf_hub_download(repo_id(), 'kepler/' + name, local_dir=os.path.dirname(out))
            got.append(name)
    return got


def save(out, api=None, note=''):
    """Upload whatever of FILES exists here, in one commit. Returns the names sent."""
    names = [n for n in FILES if os.path.exists(os.path.join(out, n))]
    if not names:
        return []
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get('HF_TOKEN') or None)
    from huggingface_hub import CommitOperationAdd
    ops = [CommitOperationAdd('kepler/' + n, os.path.join(out, n)) for n in names]
    api.create_commit(repo_id(), ops, commit_message='Kepler trading base%s' % (': ' + note if note else ''))
    return names


def generations(train):
    """Rounds per base: --generations in the options for trading_base.py, else the line's."""
    if '--generations' in train:
        return int(train[train.index('--generations') + 1])
    return lines.settings('kepler')['trader']['generations']


def where(out, gens):
    """(round, of) across both bases, from the -last files."""
    import numpy as np
    done = 0
    for n in ('trader-base-last.npz', 'trader-base-short-last.npz'):
        p = os.path.join(out, n)
        if os.path.exists(p):
            done += int(np.load(p)['t'])
    return done, 2 * gens


def write(out, st):
    d = os.path.join(os.path.dirname(out), 'status')
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, 'finish.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, os.path.join(d, 'finish.json'))


def main(argv=None, api=None, stop=None, every=SAVE_EVERY, look=30):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--price', type=float, required=True, help='what the pod costs an hour, in dollars')
    ap.add_argument('--most', type=float, required=True, help='the most this may cost, in dollars')
    ap.add_argument('--out', default=folder(), help='where Kepler\'s files are (out-aegis/kepler)')
    ap.add_argument('--keep-pod', action='store_true', help='don\'t stop the pod at the end')
    ap.add_argument('--train', nargs=argparse.REMAINDER, default=[], help='more options for trading_base.py')
    a = ap.parse_args(argv)
    t0 = time.time()
    until = t0 + max(0.0, a.most / a.price - SAVE_ROOM) * 3600
    st = {'state': 'getting', 'started': t0, 'price': a.price, 'most': a.most}

    def say(state=None, note=None, **k):
        if state:
            st['state'] = state
        if note:
            st['note'] = note
            print('[finish] %s' % note, flush=True)
        st.update(k, spent=round((time.time() - t0) / 3600 * a.price, 2))
        write(a.out, st)

    gens = generations(a.train)
    got = get(a.out, api)
    say('training', 'carrying on from %s (round %d of %d)' % (', '.join(got) or 'nothing', *where(a.out, gens)), got=got)
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    log = open(os.path.join(HERE, 'logs', 'trading-base.log'), 'a')
    p = subprocess.Popen([sys.executable, '-u', 'train_kepler/trading_base.py', '--out', a.out] + a.train, cwd=HERE, stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=dict(os.environ))
    saved, stopped = time.time(), False
    while p.poll() is None:
        time.sleep(look)
        done, of = where(a.out, gens)
        say(round=done, of=of)
        if time.time() > until:
            p.terminate()
            p.wait()
            stopped = True
            say('stopping', 'about $%.2f spent: stopping at round %d of %d (it carries on from here next time)' % (
                st['spent'], done, of))
            break
        if time.time() - saved > every:
            try:
                save(a.out, api, 'round %d of %d' % (done, of))
                say(saved_at=time.time())
            except Exception as e:                                # (a failed save is tried again next time)
                print('[finish] couldn\'t save yet: %s' % str(e)[:200], flush=True)
            saved = time.time()
    done, of = where(a.out, gens)
    finished = p.returncode == 0 and not stopped            # (trading_base.py ends by itself only once both are done)
    try:
        sent = save(a.out, api, 'finished' if finished else 'round %d of %d' % (done, of))
    except Exception as e:
        say('failed', 'couldn\'t save to Hugging Face (%s): the files are still on the pod, in %s' % (str(e)[:200], a.out))
        return 1                                                  # (keep the pod: its files aren't saved anywhere else)
    say('done' if finished else 'stopped', '%s at round %d of %d; saved %s' % (
        'finished' if finished else 'stopped', done, of, ', '.join(sent)), round=done, of=of, sent=sent)
    if not a.keep_pod:
        if stop is None:
            from tools.guard import stop_pod as stop
        note = {}
        stop(note)
        say(note='%s Then: %s' % (st['note'], note.get('note', '')))
    return 0 if finished else 1


if __name__ == '__main__':
    os.environ.setdefault('HYPERION_LINE', 'aegis')
    sys.exit(main())
