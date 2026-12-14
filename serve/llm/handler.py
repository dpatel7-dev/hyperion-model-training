"""Hyperion's own language-model worker for RunPod Serverless, with peachytime inside. It only runs while there's a
request, it wakes up fast, and it looks after itself. One worker for every big model; LLM_PRESET says which:

    kimi-k3              Phaethon-Aegis and Phaethon-Code-Aegis: the full Kimi K3 (2.8T, its own MXFP4 weights) on
                         8 B300s, with vLLM (the Dockerfile). The default.
    kimi-k3-2bit         the same, as Unsloth's 2-bit copy (about 660 GB) on 4 B300s, with llama.cpp (Dockerfile.llama)
    phaethon-nyx         Phaethon-Nyx (8B) on one 48 GB GPU
    phaethon-code-nyx    Phaethon-Code-Nyx: its 27B brain and what it learned, on one 80 GB GPU
    phaethon-aether, phaethon-code-aether   Aether's two, once Aether is trained

How it wakes fast (peachytime): the model starts loading the moment the worker starts, before any request reaches
it. Its files come from RunPod's cached models (already on the machine), and peachytime reads them into memory with
many reads at once while the model server starts; vLLM's compiled kernels are kept on a network volume if there is
one; and only the batch sizes the worker uses get CUDA graphs. Meanwhile it already answers {"do": "peachytime"}
with how far it's got, and requests wait in RunPod's queue: nothing is lost.

How it stays up:
  - If the model server stops or stops answering, it's restarted and the request tried again, once. If it still
    fails, the request comes back with the reason and the worker asks RunPod to replace it (refresh_worker), so a
    broken machine never keeps answering badly.
  - Every request has a time limit and a cap on how much it may write. A worker with too few GPUs says so.

A job's input is an OpenAI chat request: {"input": {"messages": [...], "tools": [...], "max_tokens": 2048, ...}}, or
{"input": {"do": "peachytime", "hold": 180}} (wake it, and keep it awake a while), or {"input": {"do": "health"}}.
The answer is the OpenAI-style answer (choices, usage), plus "timing".

Settings (environment variables), all optional: LLM_PRESET, LLM_MODEL, LLM_GPUS, LLM_SLOTS (requests at once),
LLM_CTX (tokens a request may hold), LLM_ARGS (more arguments for the model server), LLM_MOST_TOKENS (the most one
answer may write), LLM_TIMEOUT (seconds a request may take), LLM_LOAD_TIMEOUT (seconds the model may take to load),
HF_TOKEN (for private models), HF_USER (whose models: dpateldev7).
"""
import asyncio
import glob
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
for up in (HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))):
    if os.path.isdir(os.path.join(up, 'peachytime')) and up not in sys.path:
        sys.path.insert(0, up)
import peachytime  # noqa: E402

USER = os.environ.get('HF_USER', 'dpateldev7')
K3 = ['--trust-remote-code', '--load-format', 'fastsafetensors', '--kv-cache-dtype', 'fp8', '--enable-prefix-caching',
      '--gpu-memory-utilization', '0.95', '--enable-auto-tool-choice', '--tool-call-parser', 'kimi_k3', '--reasoning-parser', 'kimi_k3']
QWEN = ['--enable-auto-tool-choice', '--tool-call-parser', 'hermes', '--reasoning-parser', 'qwen3']
PRESETS = {
    'kimi-k3': {'engine': 'vllm', 'model': 'moonshotai/Kimi-K3', 'name': 'kimi-k3', 'gpus': 8, 'slots': 8, 'ctx': 262144,
                'args': K3, 'env': {'VLLM_ENGINE_READY_TIMEOUT_S': '3600'}, 'about': 'Kimi K3 (2.8T)'},
    'kimi-k3-2bit': {'engine': 'llama', 'model': 'unsloth/Kimi-K3-GGUF', 'quant': 'UD-IQ2_XXS', 'name': 'kimi-k3', 'gpus': 4,
                     'slots': 4, 'ctx': 65536, 'args': [], 'about': 'Kimi K3 (Unsloth\'s 2-bit copy)'},
    'phaethon-nyx': {'engine': 'vllm', 'model': USER + '/phaethon-nyx', 'name': 'phaethon-nyx', 'gpus': 1, 'slots': 8,
                     'ctx': 16384, 'args': QWEN, 'about': 'Phaethon-Nyx (8B)'},
    'phaethon-code-nyx': {'engine': 'vllm', 'model': 'Qwen/Qwen3.8-27B-FP8', 'name': 'phaethon-code-brain', 'gpus': 1, 'slots': 4,
                          'ctx': 32768, 'args': QWEN + ['--enable-lora', '--max-lora-rank', '32'],
                          'lora': {'phaethon-code': USER + '/phaethon-code-nyx'}, 'about': 'Phaethon-Code-Nyx (27B + what it learned)'},
    'phaethon-aether': {'engine': 'vllm', 'model': USER + '/phaethon-aether', 'name': 'phaethon-aether', 'gpus': 1, 'slots': 8,
                        'ctx': 32768, 'args': QWEN, 'about': 'Phaethon-Aether (8B)'},
    'phaethon-code-aether': {'engine': 'vllm', 'model': 'Qwen/Qwen3.8-27B-FP8', 'name': 'phaethon-code-brain', 'gpus': 1, 'slots': 4,
                             'ctx': 32768, 'args': QWEN + ['--enable-lora', '--max-lora-rank', '32'],
                             'lora': {'phaethon-code': USER + '/phaethon-code-aether'}, 'about': 'Phaethon-Code-Aether (27B + what it learned)'},
    # Lambda (December 2026): Max mode is Kimi K3.1 Pro itself, on 8 B300s, only while it answers; the three everyday
    # models are LoRAs on one 27B, so one worker serves them all (served names: phaethon-lambda, phaethon-code-lambda,
    # euclid-lambda)
    'kimi-k3.1-pro': {'engine': 'vllm', 'model': 'moonshotai/Kimi-K3.1-Pro', 'name': 'lambda-max', 'gpus': 8, 'slots': 8, 'ctx': 262144,
                      'args': K3, 'env': {'VLLM_ENGINE_READY_TIMEOUT_S': '3600'}, 'about': 'Lambda Max: Kimi K3.1 Pro (2.8T)'},
    'lambda-27b': {'engine': 'vllm', 'model': 'Qwen/Qwen3.8-27B', 'name': 'lambda-27b', 'gpus': 1, 'slots': 4, 'ctx': 32768,
                   'args': ['--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder', '--reasoning-parser', 'qwen3',
                            '--enable-lora', '--max-lora-rank', '64', '--max-loras', '3'],
                   'lora': {'phaethon-lambda': USER + '/phaethon-lambda', 'phaethon-code-lambda': USER + '/phaethon-code-lambda',
                            'euclid-lambda': USER + '/euclid-lambda'},
                   'about': 'Lambda\'s everyday models: Phaethon, Phaethon Code and Euclid (27B + what each learned)'},
}
PRESET_NAME = os.environ.get('LLM_PRESET', 'kimi-k3')
if PRESET_NAME not in PRESETS:
    raise SystemExit('LLM_PRESET: one of %s' % ', '.join(PRESETS))
P = dict(PRESETS[PRESET_NAME])
MODEL = os.environ.get('LLM_MODEL', P['model'])
QUANT = os.environ.get('LLM_QUANT', os.environ.get('K3_QUANT', P.get('quant', '')))
GPUS = int(os.environ.get('LLM_GPUS', P['gpus']))
SLOTS = max(1, int(os.environ.get('LLM_SLOTS', P['slots'])))
CTX = int(os.environ.get('LLM_CTX', P['ctx']))
PORT = int(os.environ.get('LLM_PORT', '8080'))
EXTRA = shlex.split(os.environ.get('LLM_ARGS', ''))
MOST_TOKENS = int(os.environ.get('LLM_MOST_TOKENS', '16384'))
TIMEOUT = int(os.environ.get('LLM_TIMEOUT', '900'))              # seconds one request may take
LOAD_TIMEOUT = int(os.environ.get('LLM_LOAD_TIMEOUT', '3000'))   # seconds the model may take to load
VLLM = os.environ.get('LLM_VLLM', 'vllm')
LLAMA = os.environ.get('LLAMA_SERVER', 'llama-server')
FIELDS = ('messages', 'tools', 'tool_choice', 'temperature', 'top_p', 'max_tokens', 'stop', 'seed', 'response_format',
          'reasoning_effort', 'chat_template_kwargs', 'model')

PEACH = peachytime.Peach(P['about'])
HOLDS = peachytime.Holds()


def gpus_here():
    """How many GPUs this worker has (None if it can't tell)."""
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=20).stdout
        return sum(1 for ln in out.splitlines() if ln.startswith('GPU '))
    except (OSError, subprocess.SubprocessError):
        return None


def find_gguf(roots=None):
    """The first file of the quant's GGUF: RunPod's model cache, a network volume, or a download."""
    snap = peachytime.snapshot_dir(MODEL)
    roots = roots or ([snap] if snap else []) + ['/runpod-volume/k3', '/models']
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, QUANT))):
            first = sorted(glob.glob(os.path.join(d, '*-00001-of-*.gguf'))) or sorted(glob.glob(os.path.join(d, '*.gguf')))
            if first:
                return first[0]
    if os.environ.get('LLM_NO_DOWNLOAD') or os.environ.get('K3_NO_DOWNLOAD'):
        raise RuntimeError('No %s/%s here: set the endpoint\'s cached model to %s, or put it on a network volume' % (MODEL, QUANT, MODEL))
    from huggingface_hub import snapshot_download
    PEACH.stage('downloading the model (slow: use RunPod\'s cached models instead)')
    where = snapshot_download(MODEL, allow_patterns=['%s/*' % QUANT], local_dir='/models', token=os.environ.get('HF_TOKEN') or None)
    return find_gguf([where])


def fetch_lora(repo):
    """A LoRA (what a model learned) from Hugging Face, to a folder here: vLLM loads it from there."""
    snap = peachytime.snapshot_dir(repo)
    if snap:
        return snap
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, token=os.environ.get('HF_TOKEN') or None, local_dir=os.path.join('/tmp/lora', repo.replace('/', '--')))


class Server:
    """The model server (vLLM or llama.cpp's), started, watched, and restarted when it has to be. It loads in the
    background from the moment the worker starts; anything that needs it waits until it's ready."""

    def __init__(self, port=PORT, engine=None):
        self.port = port
        self.engine = engine or P['engine']
        self.proc = None
        self.lock = threading.RLock()
        self.state = 'off'                      # off, loading, ready, failed
        self.why = ''
        self.ready_evt = threading.Event()
        self.restarts = 0
        self.log = []
        self.files = []                         # what peachytime reads into memory
        self.env = {}
        self.model_arg = None
        self.stop_reading = threading.Event()

    def url(self, path):
        return 'http://127.0.0.1:%d%s' % (self.port, path)

    def prepare(self):
        """Find the model's files, and peachytime's settings, once."""
        if self.model_arg is not None:
            return
        PEACH.stage('finding the model')
        have = gpus_here()
        if have is not None and have < GPUS:
            raise RuntimeError('this worker has %d GPU%s; %s needs %d. Set the endpoint to %d GPUs per worker.' % (
                have, '' if have == 1 else 's', P['about'], GPUS, GPUS))
        if self.engine == 'llama':
            self.model_arg = find_gguf()
            self.files = [(f, os.path.getsize(f)) for f in sorted(glob.glob(os.path.join(os.path.dirname(self.model_arg), '*.gguf')))]
            return
        snap = peachytime.snapshot_dir(MODEL)
        self.model_arg = snap or MODEL
        self.files = peachytime.weight_files(snap) if snap else []
        env, args = peachytime.vllm_settings(SLOTS, keep=peachytime.keep_dir(), local=bool(snap))
        self.env = dict(P.get('env', {}), **env)
        self.peachy_args = args
        self.loras = []
        for name, repo in P.get('lora', {}).items():
            PEACH.stage('fetching what %s learned' % name)
            self.loras.append('%s=%s' % (name, fetch_lora(repo)))

    def command(self):
        if self.engine == 'llama':
            return [LLAMA, '-m', self.model_arg, '--host', '127.0.0.1', '--port', str(self.port), '-ngl', '999',
                    '-c', str(CTX * SLOTS), '-np', str(SLOTS), '--jinja', '--metrics', '--alias', P['name']] + P['args'] + EXTRA
        cmd = [VLLM, 'serve', self.model_arg, '--host', '127.0.0.1', '--port', str(self.port), '--served-model-name', P['name'],
               '--tensor-parallel-size', str(GPUS), '--max-model-len', str(CTX)] + P['args'] + getattr(self, 'peachy_args', [])
        if getattr(self, 'loras', None):
            cmd += ['--lora-modules'] + self.loras
        return cmd + EXTRA

    def start(self):
        """Start the model server (reading its files into memory alongside), and wait until it answers."""
        with self.lock:
            if self.state == 'loading' or (self.state == 'ready' and self.alive()):
                evt = self.ready_evt
            else:
                evt = self.ready_evt = threading.Event()
                self.state, self.why = 'loading', ''
                PEACH.loading()
                try:
                    self.prepare()
                    self.stop_reading.clear()
                    reader = None
                    if self.files:
                        reader = threading.Thread(target=peachytime.prefetch, args=(self.files, PEACH), kwargs={'stop': self.stop_reading},
                                                  daemon=True)
                        reader.start()
                    print('Starting the model: %s' % ' '.join(self.command()), flush=True)
                    self.proc = subprocess.Popen(self.command(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                                 errors='replace', env=dict(os.environ, **self.env))
                    threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
                    threading.Thread(target=self._watch, args=(self.proc, evt, reader), daemon=True).start()
                except (RuntimeError, OSError, ValueError) as e:
                    self._failed(str(e), evt)
        self.wait(evt)

    def _watch(self, proc, evt, reader=None):
        t0 = time.time()
        moved = False
        while time.time() - t0 < LOAD_TIMEOUT:
            if proc.poll() is not None:
                return self._failed('the model server stopped while loading: %s' % ' | '.join(self.log[-5:]), evt)
            if self.healthy():
                with self.lock:
                    if self.proc is proc:
                        self.state = 'ready'
                self.stop_reading.set()
                PEACH.ready()
                print('The model is ready (%.0f s).' % (time.time() - t0), flush=True)
                evt.set()
                return
            if not moved and (reader is None or not reader.is_alive()):
                PEACH.stage('loading into the GPUs')               # (the files are in memory: the server takes them from here)
                moved = True
            time.sleep(1)
        self._failed('the model took more than %d s to load' % LOAD_TIMEOUT, evt)

    def _failed(self, why, evt):
        with self.lock:
            self.state, self.why = 'failed', why
        self.stop_reading.set()
        PEACH.fail(why)
        print('The model didn\'t start: %s' % why, flush=True)
        evt.set()

    def wait(self, evt=None, timeout=LOAD_TIMEOUT):
        (evt or self.ready_evt).wait(timeout)
        if self.state != 'ready':
            raise RuntimeError(self.why or 'the model is still loading')

    def _read(self, proc):
        for ln in proc.stdout:
            self.log = (self.log + [ln.rstrip()])[-60:]
            low = ln.lower()
            if 'error' in low or 'loaded' in low or 'loading' in low or 'took' in low:
                print('[model] ' + ln.rstrip(), flush=True)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def healthy(self, timeout=5):
        try:
            with urllib.request.urlopen(self.url('/health'), timeout=timeout) as r:
                return r.status == 200 and json.loads(r.read() or b'{}').get('status', 'ok') == 'ok'
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def ensure(self):
        """Ready to answer: wait if it's loading, start it if it isn't running."""
        if self.state == 'loading':
            return self.wait()
        if self.state == 'ready' and self.alive() and self.healthy():
            return
        if self.state == 'ready' or self.proc is not None:
            return self.restart()
        return self.start()

    def restart(self):
        with self.lock:
            self.restarts += 1
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc, self.state = None, 'off'
        self.start()

    def chat(self, body, timeout=TIMEOUT):
        data = json.dumps(body).encode()
        req = urllib.request.Request(self.url('/v1/chat/completions'), data=data, method='POST', headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())


SERVER = Server()


def clean(inp):
    """Only what a chat request may carry, with its limits."""
    if not isinstance(inp.get('messages'), list) or not inp['messages']:
        raise ValueError('messages: a list like [{"role": "user", "content": "Hello"}]')
    body = {k: inp[k] for k in FIELDS if k in inp}
    names = [P['name']] + list(P.get('lora', {}))
    if body.get('model') not in names:
        body['model'] = names[-1] if P.get('lora') else P['name']
    body['max_tokens'] = max(1, min(int(body.get('max_tokens') or 4096), MOST_TOKENS))
    body['stream'] = False
    return body


def status(server):
    out = PEACH.report()
    out.update(preset=PRESET_NAME, model=MODEL, engine=server.engine, slots=SLOTS, gpus=GPUS, restarts=server.restarts,
               holding=HOLDS.held)
    return out


def answer(job, server=None):
    """One request, with one restart-and-retry if the model server fails it."""
    server = server or SERVER
    inp = job.get('input') or {}
    if inp.get('do') == 'health':
        out = status(server)
        out['ok'] = server.state == 'ready' and server.healthy()
        return out
    if inp.get('do') == 'peachytime':
        if server.state == 'off':
            threading.Thread(target=_boot, args=(server,), daemon=True).start()
        held = HOLDS.hold(inp.get('hold') or 0, ready=lambda: server.state in ('ready', 'failed'), wait_for_ready=LOAD_TIMEOUT)
        out = status(server)
        out.update(held)
        return out
    try:
        body = clean(inp)
    except (ValueError, TypeError) as e:
        return {'error': str(e)}
    t0 = time.time()
    last = None
    for attempt in range(2):
        try:
            server.ensure()
            out = server.chat(body)
            HOLDS.served()
            out['timing'] = {'seconds': round(time.time() - t0, 2), 'attempts': attempt + 1, 'preset': PRESET_NAME,
                             'ready_after': PEACH.report().get('ready_after')}
            return out
        except urllib.error.HTTPError as e:
            msg = e.read(400).decode('utf-8', 'replace')
            if e.code < 500:                                       # (the request itself is wrong: no use retrying)
                return {'error': 'the model said %d: %s' % (e.code, msg)}
            last = 'the model server said %d: %s' % (e.code, msg)
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as e:
            last = str(e)
            if 'GPUs per worker' in last:                          # (the endpoint's settings, not this machine)
                return {'error': last}
        print('Request failed (%s); restarting the model server and trying again.' % last, flush=True)
        try:
            server.restart()
        except RuntimeError as e:
            last = str(e)
            break
    return {'error': 'the model failed twice: %s' % last, 'refresh_worker': True}


def _boot(server):
    try:
        server.ensure()
    except RuntimeError:
        pass                                                       # (said already; each job will try again)


async def handler(job):
    return await asyncio.get_running_loop().run_in_executor(None, answer, job)


def main():
    import runpod
    # Load now, in the background (a request is already waiting): the worker takes jobs straight away, so it can say
    # how far it's got, and RunPod doesn't count the loading against the time a worker may take to start.
    threading.Thread(target=_boot, args=(SERVER,), daemon=True).start()
    runpod.serverless.start({'handler': handler, 'concurrency_modifier': lambda current: SLOTS + 2})


if __name__ == '__main__':
    sys.exit(main())
