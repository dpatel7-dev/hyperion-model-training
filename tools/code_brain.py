"""Phaethon Code's brain, from the studio. Phaethon Code isn't trained: its brain (Qwen3.8-27B, about 58 GB) is
downloaded ready-made and run with vLLM. That needs the whole GPU, so this waits until Kepler and Phaethon have
finished training, then starts it with Phaethon Code's own serve.sh, and says when it's ready.

    python3 tools/code_brain.py            # (the studio runs this when you start Phaethon Code)
    python3 tools/code_brain.py --stop     # stop the brain

Once it's ready: cd ../Phaetheon-Code && python3 coder.py --check
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import status as S  # noqa: E402
from common.paths import repo  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU_JOBS = ('kepler', 'phaethon')
WAIT = 20


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def training():
    """The GPU jobs still training, by name."""
    out = []
    for job in GPU_JOBS:
        st = S.read(job, S.ROOT)
        if st and st.get('state') == 'running' and alive(st.get('pid')):
            out.append(job)
            continue
        pidfile = os.path.join(S.ROOT, job + '.pid')
        try:
            with open(pidfile) as f:
                pid = int(f.read().strip())
        except (OSError, ValueError):
            continue
        if alive(pid) and not (st and st.get('state') in ('done', 'failed')):
            out.append(job)
    return out


def gpu_used_gb():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20).stdout
        return sum(float(x) for x in out.split()) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def brain_alive(where):
    try:
        with open(os.path.join(where, 'logs', 'brain.pid')) as f:
            return alive(int(f.read().strip()))
    except (OSError, ValueError):
        return False


def wait_for_gpu(status, jobs=GPU_JOBS, most_gb=4):
    """Wait until the GPU jobs have finished and the GPU is (nearly) empty, saying why on the card."""
    said = None
    while True:
        busy = [j for j in training() if j in jobs]
        used = gpu_used_gb()
        if not busy and used < most_gb:
            return
        why = ('waiting for %s to finish training' % ' and '.join(j.capitalize() for j in busy) if busy
               else 'waiting for the GPU to empty (%.0f GB in use)' % used)
        if why != said:
            print(why, flush=True)
            said = why
        status.update(note=why, force=True)
        time.sleep(WAIT)


def start_brain(where, status, env=None):
    """bash serve.sh in Phaethon Code's folder, its output shown on the card as it goes. Returns (exit code, last line).
    serve.sh's own output goes to a file that's read as it grows: the brain it leaves running in the background
    must not hold on to anything of ours."""
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    said_file = os.path.join(HERE, 'logs', 'code-serve.log')
    last, at = '', 0
    with open(said_file, 'w') as out:
        p = subprocess.Popen(['bash', 'serve.sh'], cwd=where, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=dict(os.environ, **(env or {})))

        def read_on():
            nonlocal last, at
            with open(said_file, 'rb') as f:
                f.seek(at)
                new = f.read()
                at += len(new)
            for line in new.decode('utf-8', 'replace').replace('\r', '\n').split('\n'):
                line = line.strip()
                if line:
                    print(line, flush=True)
                    last = line
                    status.update(note=line[:200])
        while p.poll() is None:
            read_on()
            time.sleep(1)
        read_on()
    return p.wait(), last


def stop_brain(where):
    return subprocess.call(['bash', 'serve.sh', 'stop'], cwd=where)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stop', action='store_true')
    a = ap.parse_args(argv)
    where = repo('code')
    if a.stop:
        return subprocess.call(['bash', 'serve.sh', 'stop'], cwd=where)
    status = S.Status('code', S.CODE_STAGES, fresh=True)
    status.update(about='Qwen3.8-27B with vLLM · not trained, downloaded', force=True)
    if brain_alive(where):
        status.stage('ready')
        status.done('the brain is ready: cd %s && python3 coder.py --check' % where)
        print('The brain is already running.', flush=True)
        return 0
    status.stage('waiting for the GPU')
    wait_for_gpu(status)
    status.stage('starting')
    status.update(note='installing vLLM and downloading the model the first time (10-30 minutes)', force=True)
    print('== the GPU is free: starting the brain (bash serve.sh in %s)' % where, flush=True)
    code, last = start_brain(where, status)
    if code != 0:
        status.failed(last or 'serve.sh stopped')
        return code
    status.stage('ready')
    status.done('the brain is ready: cd %s && python3 coder.py --check' % where)
    print('== ready: cd %s && python3 coder.py --check' % where, flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        S.Status('code', S.CODE_STAGES).failed('%s: %s' % (type(e).__name__, e))
        raise
