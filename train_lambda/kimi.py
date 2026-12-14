"""The teacher: Kimi K3.1 Pro (2.8T, 104B active), served by vLLM across the teacher pod's 8 B300s, reachable only
from the pod. It runs while the teacher stage needs it, then stops with the pod.

    python3 train_lambda/kimi.py start      # start it in the background and wait until it answers
    python3 train_lambda/kimi.py probe      # one question each way: how to ask it to think, and not to
    python3 train_lambda/kimi.py stop

The weights are about 1.6 TB: the first start downloads them (15-30 minutes on RunPod), then loading takes 10-20.
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402

PORT = int(os.environ.get('TEACHER_PORT', '8000'))
URL = 'http://127.0.0.1:%d/v1' % PORT
LOGS = os.path.join(HERE, 'logs')
PIDFILE = os.path.join(LOGS, 'kimi.pid')
LOG = os.path.join(LOGS, 'kimi.log')
SAY = os.path.join(LOGS, 'kimi-how.json')          # (what probe found: how to switch its thinking on and off)


def settings():
    return lines.get('lambda')['teacher']


def models(timeout=5):
    try:
        with urllib.request.urlopen(URL + '/models', timeout=timeout) as r:
            return [m['id'] for m in json.load(r).get('data', [])]
    except Exception:
        return None


def running():
    try:
        pid = int(open(PIDFILE).read().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def command(T=None):
    T = T or settings()
    return ['vllm', 'serve', T['model'], '--host', '127.0.0.1', '--port', str(PORT), '--served-model-name', T['name'],
            '--tensor-parallel-size', str(T['gpus']), '--max-model-len', str(T['ctx']),
            '--max-num-seqs', str(max(64, T.get('threads', 96)))] + list(T['args'])


def start(wait=5400):
    """Start it (if it isn't up already) and wait until it answers. Returns True when it's ready."""
    if models():
        return True
    os.makedirs(LOGS, exist_ok=True)
    if not running():
        env = dict(os.environ, HF_HUB_ENABLE_HF_TRANSFER='1', VLLM_ENGINE_READY_TIMEOUT_S='5400')
        with open(LOG, 'a') as log:
            log.write('\n== %s: %s\n' % (time.strftime('%Y-%m-%d %H:%M'), ' '.join(command())))
            log.flush()
            p = subprocess.Popen(command(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True, env=env)
        with open(PIDFILE, 'w') as f:
            f.write(str(p.pid))
        print('Starting Kimi K3.1 Pro on %d GPUs (the first time it downloads about 1.6 TB)...' % settings()['gpus'], flush=True)
    if wait <= 0:                                            # (started in the background: wait for it later)
        return True
    end = time.time() + wait
    while time.time() < end:
        if models():
            print('Kimi K3.1 Pro is ready.', flush=True)
            return True
        if not running():
            print('Kimi stopped before it was ready. The end of %s:' % LOG, flush=True)
            print(''.join(open(LOG, errors='replace').readlines()[-30:]), flush=True)
            return False
        time.sleep(15)
    print('Kimi wasn\'t ready after %d minutes.' % (wait // 60), flush=True)
    return False


def stop():
    pid = running()
    if pid:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
    try:
        os.remove(PIDFILE)
    except OSError:
        pass


def ask(messages, tools=None, most=4096, temperature=0.6, kwargs=None, timeout=900):
    """One answer, as the server sends it back: the message dict, and finish_reason."""
    body = {'model': settings()['name'], 'messages': messages, 'max_tokens': most, 'temperature': temperature}
    if tools:
        body['tools'] = tools
    body.update(kwargs if kwargs is not None else how(False))
    req = urllib.request.Request(URL + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        c = json.load(r)['choices'][0]
    return c['message'], c.get('finish_reason')


# Kimi's thinking switch has been spelled several ways (K2.5: chat_template_kwargs thinking; K3's own API:
# reasoning_effort). probe() tries each and keeps the first that does what it says.
WAYS = {
    False: [{'chat_template_kwargs': {'thinking': False}}, {'reasoning_effort': 'none'},
            {'chat_template_kwargs': {'enable_thinking': False}}, {}],
    True: [{'chat_template_kwargs': {'thinking': True}}, {'reasoning_effort': 'high'},
           {'chat_template_kwargs': {'enable_thinking': True}}, {}],
}


def how(think):
    try:
        return json.load(open(SAY))[str(bool(think)).lower()]
    except (OSError, ValueError, KeyError):
        return dict(WAYS[bool(think)][0])


def thought(msg):
    return (msg.get('reasoning') or msg.get('reasoning_content') or '').strip()


def probe():
    """Find how to ask Kimi to think and not to think. Writes logs/kimi-how.json. Returns it."""
    q = [{'role': 'user', 'content': 'What is 17 times 23? Answer with the number.'}]
    found = {}
    for think in (False, True):
        for way in WAYS[think]:
            try:
                msg, fin = ask(q, most=6000 if think else 800, kwargs=way)
            except Exception as e:
                print('  %s %s: %s' % ('think' if think else 'plain', json.dumps(way), str(e)[:120]), flush=True)
                continue
            said, th = (msg.get('content') or '').strip(), thought(msg)
            ok = '391' in said and (bool(th) == think or way == {})
            print('  %s %-48s thought %5d chars, said %r%s' % ('think' if think else 'plain', json.dumps(way), len(th), said[:40],
                                                               '  <- this one' if ok else ''), flush=True)
            if ok:
                found[str(think).lower()] = way
                break
        found.setdefault(str(think).lower(), {})
    os.makedirs(LOGS, exist_ok=True)
    with open(SAY, 'w') as f:
        json.dump(found, f)
    return found


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'start'
    if what == 'start':
        sys.exit(0 if start() else 1)
    elif what == 'probe':
        print(json.dumps(probe()))
    elif what == 'stop':
        stop()
    else:
        print(__doc__)
