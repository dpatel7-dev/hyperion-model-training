"""Phaethon-Aegis's own Kimi K3, on RunPod Serverless: it only runs while there's a request, and it looks after itself.

What runs: Kimi K3 (2.8T) as Unsloth's dynamic 2-bit GGUF (about 90% as accurate as the full model, in about 660 GB:
4 B300s instead of 8, half the price), served by llama.cpp's OpenAI-style server inside this worker. Choose another
size with K3_QUANT (UD-IQ1_S: 594 GB, fits 4 B200s and is cheaper again; UD-Q8_K_XL: the whole model, 8 B300s).

How it stays up:
  - The model starts loading the moment the worker starts (RunPod starts one when a request is queued), not when the
    first request reaches it, and requests wait in RunPod's queue meanwhile: nothing is lost.
  - Up to K3_SLOTS requests run at once on one worker.
  - If the model server stops or stops answering, it's restarted and the request tried again, once. If it still
    fails, the request comes back with the reason and this worker asks RunPod to replace it (refresh_worker), so a
    broken machine never keeps answering badly.
  - Every request has a time limit and a cap on how much it may write.

A job's input is an OpenAI chat request: {"input": {"messages": [...], "tools": [...], "max_tokens": 2048, ...}}, or
{"input": {"do": "health"}}. The output is the OpenAI-style answer (choices, usage), plus "timing".

Where the weights come from (fastest first):
  1. RunPod's cached models (set the endpoint's Model to unsloth/Kimi-K3-GGUF): already on the machine, and you aren't
     billed while RunPod downloads it;
  2. a network volume with the files in /runpod-volume/k3/<QUANT>/;
  3. downloaded at start (slow: only for trying it out).
"""
import asyncio
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

REPO = os.environ.get('K3_REPO', 'unsloth/Kimi-K3-GGUF')
QUANT = os.environ.get('K3_QUANT', 'UD-IQ2_XXS')
CTX = int(os.environ.get('K3_CTX', '65536'))
SLOTS = max(1, int(os.environ.get('K3_SLOTS', '4')))
PORT = int(os.environ.get('K3_PORT', '8080'))
SERVER = os.environ.get('LLAMA_SERVER', 'llama-server')
EXTRA = os.environ.get('K3_EXTRA', '').split()
MOST_TOKENS = int(os.environ.get('K3_MOST_TOKENS', '16384'))
TIMEOUT = int(os.environ.get('K3_TIMEOUT', '900'))           # seconds one request may take
LOAD_TIMEOUT = int(os.environ.get('K3_LOAD_TIMEOUT', '2400'))  # seconds the model may take to load
FIELDS = ('messages', 'tools', 'tool_choice', 'temperature', 'top_p', 'max_tokens', 'stop', 'seed', 'response_format',
          'reasoning_effort', 'chat_template_kwargs')


def find_model(roots=None):
    """The first file of the quant's GGUF: RunPod's model cache, a network volume, or a download."""
    name = 'models--' + REPO.replace('/', '--')
    roots = roots or ['/runpod-volume/huggingface-cache/hub/%s/snapshots/*' % name, '/runpod-volume/k3', '/models']
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, QUANT))):
            first = sorted(glob.glob(os.path.join(d, '*-00001-of-*.gguf'))) or sorted(glob.glob(os.path.join(d, '*.gguf')))
            if first:
                return first[0]
    if os.environ.get('K3_NO_DOWNLOAD'):
        raise RuntimeError('No %s/%s here: set the endpoint\'s cached model to %s, or put it on a network volume' % (REPO, QUANT, REPO))
    from huggingface_hub import snapshot_download
    print('Downloading %s/%s (slow: use RunPod\'s cached models instead)...' % (REPO, QUANT), flush=True)
    where = snapshot_download(REPO, allow_patterns=['%s/*' % QUANT], local_dir='/models', token=os.environ.get('HF_TOKEN') or None)
    return find_model([where])


class Server:
    """llama.cpp's server, started, watched, and restarted when it has to be."""

    def __init__(self, model=None, port=PORT):
        self.model, self.port = model, port
        self.proc = None
        self.lock = threading.Lock()
        self.restarts = 0
        self.log = []

    def url(self, path):
        return 'http://127.0.0.1:%d%s' % (self.port, path)

    def command(self):
        return [SERVER, '-m', self.model, '--host', '127.0.0.1', '--port', str(self.port), '-ngl', '999', '-c', str(CTX * SLOTS),
                '-np', str(SLOTS), '--jinja', '--metrics'] + EXTRA

    def start(self):
        with self.lock:
            if self.alive():
                return
            if self.model is None:
                self.model = find_model()
            print('Starting the model: %s' % ' '.join(self.command()), flush=True)
            self.proc = subprocess.Popen(self.command(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
        self.wait_ready()

    def _read(self, proc):
        for ln in proc.stdout:
            self.log = (self.log + [ln.rstrip()])[-60:]
            if 'error' in ln.lower() or 'loaded' in ln.lower():
                print('[llama] ' + ln.rstrip(), flush=True)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def healthy(self, timeout=5):
        try:
            with urllib.request.urlopen(self.url('/health'), timeout=timeout) as r:
                return r.status == 200 and json.loads(r.read() or b'{}').get('status', 'ok') == 'ok'
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def wait_ready(self, timeout=LOAD_TIMEOUT):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not self.alive():
                raise RuntimeError('the model server stopped while loading: %s' % ' | '.join(self.log[-5:]))
            if self.healthy():
                print('The model is ready (%.0f s).' % (time.time() - t0), flush=True)
                return
            time.sleep(2)
        raise RuntimeError('the model took more than %d s to load' % timeout)

    def restart(self):
        with self.lock:
            self.restarts += 1
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None
        self.start()

    def chat(self, body, timeout=TIMEOUT):
        data = json.dumps(body).encode()
        req = urllib.request.Request(self.url('/v1/chat/completions'), data=data, method='POST', headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())


SERVER_ = Server()


def clean(inp):
    """Only what a chat request may carry, with its limits."""
    if not isinstance(inp.get('messages'), list) or not inp['messages']:
        raise ValueError('messages: a list like [{"role": "user", "content": "Hello"}]')
    body = {k: inp[k] for k in FIELDS if k in inp}
    body['max_tokens'] = max(1, min(int(body.get('max_tokens') or 4096), MOST_TOKENS))
    body['stream'] = False
    return body


def answer(job, server=None):
    """One request, with one restart-and-retry if the model server fails it."""
    server = server or SERVER_
    inp = job.get('input') or {}
    if inp.get('do') == 'health':
        return {'ok': server.healthy(), 'restarts': server.restarts, 'quant': QUANT, 'slots': SLOTS}
    try:
        body = clean(inp)
    except (ValueError, TypeError) as e:
        return {'error': str(e)}
    t0 = time.time()
    last = None
    for attempt in range(2):
        try:
            if not server.alive() or not server.healthy():
                server.restart() if server.proc is not None else server.start()
            out = server.chat(body)
            out['timing'] = {'seconds': round(time.time() - t0, 2), 'attempts': attempt + 1, 'quant': QUANT}
            return out
        except urllib.error.HTTPError as e:
            msg = e.read(400).decode('utf-8', 'replace')
            if e.code < 500:                                       # (the request itself is wrong: no use retrying)
                return {'error': 'the model said %d: %s' % (e.code, msg)}
            last = 'the model server said %d: %s' % (e.code, msg)
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as e:
            last = str(e)
        print('Request failed (%s); restarting the model server and trying again.' % last, flush=True)
        try:
            server.restart()
        except RuntimeError as e:
            last = str(e)
            break
    return {'error': 'the model failed twice: %s' % last, 'refresh_worker': True}


async def handler(job):
    return await asyncio.get_running_loop().run_in_executor(None, answer, job)


def main():
    import runpod
    try:
        SERVER_.start()                                            # (load now: the first request is already waiting)
    except RuntimeError as e:
        print('The model didn\'t start: %s' % e, flush=True)       # (each job will try again, then ask for a new worker)
    runpod.serverless.start({'handler': handler, 'concurrency_modifier': lambda current: SLOTS})


if __name__ == '__main__':
    sys.exit(main())
