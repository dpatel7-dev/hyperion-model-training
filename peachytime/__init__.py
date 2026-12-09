"""peachytime: Hyperion's model preloader. It makes a sleeping model wake up fast, and it's the same for every model.

Every endpoint only runs while someone's asking (RunPod Serverless, no workers kept running), so a request after a
quiet spell has to wait for a worker to start and its model to load. peachytime makes that wait short, two ways.

Inside a worker, the moment it starts:
  1. It finds the model's files on the machine: RunPod's cached models (already on the machine's disk), a network
     volume, or a download.
  2. It reads them into memory with many big reads at once (as fast as the disk goes) while the model server starts,
     so the server finds its weights already in memory instead of waiting on the disk, one file at a time.
  3. It keeps what can be kept between starts on a network volume, if the endpoint has one (vLLM's compiled kernels
     and CUDA graphs), so the next start skips the compiling.
  4. It only prepares the batch sizes the worker will really use (fewer CUDA graphs to capture: a quicker start).
  5. It says how far it's got to anyone who asks, {"do": "peachytime"}: the stage, how much, and for how long.

Outside (the Aegis gateway, Helios, your own programs): wake a model *before* the request is sent, when someone opens
a session, so it's loading while they type. A wake is one small job:

    {"input": {"do": "peachytime", "hold": 180}}

It waits for the model, then keeps the worker awake for up to "hold" seconds, or until a real request has been
answered (then the endpoint's own idle timeout takes over), whichever comes first. "hold": 0 only asks how it's going.
A held worker is billed like a working one, so holds are short and the gateway counts them in its monthly limit.

    python3 -m peachytime status            how the worker on this machine is getting on
    python3 -m peachytime read FOLDER       read FOLDER's model files into memory now (and say how fast)
"""
import fnmatch
import json
import os
import threading
import time

FILE = os.environ.get('PEACHY_FILE', '/tmp/peachytime.json')
WEIGHTS = ('*.safetensors', '*.gguf', '*.bin', '*.pt', '*.npz', '*.pth')
CACHE_ROOTS = ('/runpod-volume/huggingface-cache', os.path.expanduser('~/.cache/huggingface'))
MOST_HOLD = 4 * 3600                    # seconds: the longest a wake may keep a worker awake (the owner's "keep awake")


class Peach:
    """How far a worker has got with waking up: the stage, how much of it is done, since when. Thread-safe, and
    written to a small file too (PEACHY_FILE), for anything else on the machine that wants to know."""

    def __init__(self, what='', path=FILE):
        self.lock = threading.Lock()
        self.path = path
        self.born = time.time()
        self.s = {'what': what, 'stage': 'starting', 'done': 0, 'total': None, 'ready': False, 'error': None,
                  'stage_since': self.born, 'ready_after': None, 'stages': []}

    def stage(self, name, total=None):
        with self.lock:
            now = time.time()
            if self.s['stages']:
                self.s['stages'][-1]['seconds'] = round(now - self.s['stage_since'], 1)
            self.s.update(stage=name, done=0, total=total, stage_since=now, error=None)
            self.s['stages'].append({'stage': name})
        self.write()

    def add(self, n):
        with self.lock:
            self.s['done'] += n
            due = time.time() - getattr(self, '_wrote', 0) > 2 or (self.s['total'] and self.s['done'] >= self.s['total'])
        if due:
            self._wrote = time.time()
            self.write()

    def ready(self):
        with self.lock:
            now = time.time()
            if self.s['stages']:
                self.s['stages'][-1]['seconds'] = round(now - self.s['stage_since'], 1)
            self.s.update(stage='ready', ready=True, error=None, ready_after=round(now - self.born, 1), stage_since=now)
        self.write()

    def fail(self, why):
        with self.lock:
            self.s.update(stage='failed', ready=False, error=str(why)[:400])
        self.write()

    def loading(self):
        with self.lock:
            self.s.update(ready=False)

    def report(self):
        with self.lock:
            s = dict(self.s)
        out = {'what': s['what'], 'ready': s['ready'], 'stage': s['stage'], 'seconds': round(time.time() - self.born, 1),
               'stage_seconds': round(time.time() - s['stage_since'], 1), 'stages': list(s['stages'])}
        if s['total']:
            out['progress'] = round(min(1.0, s['done'] / s['total']), 3)
            out['gb'] = [round(s['done'] / 1e9, 1), round(s['total'] / 1e9, 1)]
        if s['ready_after'] is not None:
            out['ready_after'] = s['ready_after']
        if s['error']:
            out['error'] = s['error']
        return out

    def write(self):
        try:
            tmp = self.path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(self.report(), f)
            os.replace(tmp, self.path)
        except OSError:
            pass


def snapshot_dir(repo, roots=None):
    """Where a Hugging Face model already is on this machine (RunPod's cached models land in
    /runpod-volume/huggingface-cache/hub/), or None."""
    name = 'models--' + repo.replace('/', '--')
    for root in roots or CACHE_ROOTS:
        snaps = os.path.join(root, 'hub', name, 'snapshots')
        try:
            found = sorted((os.path.join(snaps, d) for d in os.listdir(snaps)), key=os.path.getmtime, reverse=True)
        except OSError:
            continue
        for d in found:
            if os.path.isdir(d):
                with os.scandir(d) as it:
                    if any(it):
                        return d
    return None


def weight_files(folder, patterns=WEIGHTS, under=None):
    """Every weight file in folder (and its subfolders, or only under `under`), each real file once (a Hugging Face
    snapshot's files are links to its blobs), biggest first, as (path, bytes)."""
    seen, out = set(), []
    top = os.path.join(folder, under) if under else folder
    for root, _, names in os.walk(top, followlinks=True):
        for n in sorted(names):
            if not any(fnmatch.fnmatch(n, p) for p in patterns):
                continue
            real = os.path.realpath(os.path.join(root, n))
            if real in seen or not os.path.isfile(real):
                continue
            seen.add(real)
            out.append((real, os.path.getsize(real)))
    return sorted(out, key=lambda x: -x[1])


def memory_available():
    """Bytes of memory free for the page cache (MemAvailable), or None if this machine doesn't say."""
    try:
        with open('/proc/meminfo') as f:
            for ln in f:
                if ln.startswith('MemAvailable:'):
                    return int(ln.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def prefetch(files, peach=None, threads=None, chunk=1 << 30, block=16 << 20, share=0.8, stop=None):
    """Read files into memory (the page cache) with many big reads at once. Only as much as `share` of the memory
    that's free fits: more would push out what it read first. Returns the bytes read. stop: an Event to give up."""
    room = memory_available()
    budget = int(room * share) if room else None
    picked, total = [], 0
    for path, size in files:
        if budget is not None and total + size > budget:
            continue
        picked.append((path, size))
        total += size
    pieces = [(p, off, min(chunk, size - off)) for p, size in picked for off in range(0, size, chunk)]
    if peach:
        peach.stage('reading the weights into memory', total=total)
    if not pieces:
        return 0
    threads = threads or min(32, max(4, 2 * (os.cpu_count() or 2)))
    lock = threading.Lock()
    todo = list(reversed(pieces))
    got = [0]

    def worker():
        buf = bytearray(block)
        view = memoryview(buf)
        while not (stop and stop.is_set()):
            with lock:
                if not todo:
                    return
                path, off, length = todo.pop()
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                if hasattr(os, 'posix_fadvise'):
                    os.posix_fadvise(fd, off, length, os.POSIX_FADV_WILLNEED)
                end = off + length
                while off < end and not (stop and stop.is_set()):
                    n = os.preadv(fd, [view[:min(block, end - off)]], off) if hasattr(os, 'preadv') else \
                        len(os.pread(fd, min(block, end - off), off))
                    if n <= 0:
                        break
                    off += n
                    with lock:
                        got[0] += n
                    if peach:
                        peach.add(n)
            except OSError:
                pass
            finally:
                os.close(fd)

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(min(threads, len(pieces)))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return got[0]


def keep_dir(root='/runpod-volume', name='peachytime'):
    """A folder that's still there next time a worker starts (a network volume), or None. PEACHY_KEEP picks one
    (empty: never). RunPod's cached models are mounted at the same place but can't be written to, so a folder only
    counts if this worker can write to it."""
    if 'PEACHY_KEEP' in os.environ:
        d = os.environ['PEACHY_KEEP']
        if not d:
            return None
    else:
        if not os.path.ismount(root):
            return None
        d = os.path.join(root, name)
    try:
        os.makedirs(d, exist_ok=True)
        probe = os.path.join(d, '.peachy-%d' % os.getpid())
        with open(probe, 'w') as f:
            f.write('ok')
        os.remove(probe)
        return d
    except OSError:
        return None


def graph_sizes(slots):
    """The batch sizes worth preparing CUDA graphs for, up to `slots` requests at once: 1, 2, 4, 8, ... and slots."""
    sizes, n = [], 1
    while n < slots:
        sizes.append(n)
        n *= 2
    return sizes + [max(1, slots)]


def vllm_settings(slots, keep=None, local=False):
    """(environment, arguments) that make vLLM start faster: its compile cache kept on a network volume, the weights
    read ahead, no Hugging Face checks when everything is already here, and CUDA graphs only for the sizes used.
    PEACHY_GRAPHS=0 leaves the CUDA graphs to vLLM (if a vLLM version doesn't take the setting)."""
    env = {'SAFETENSORS_LOAD_STRATEGY': 'prefetch'}
    if keep:
        env['VLLM_CACHE_ROOT'] = os.path.join(keep, 'vllm')
    if local:
        env['HF_HUB_OFFLINE'] = '1'
    args = ['--max-num-seqs', str(max(1, slots))]
    if os.environ.get('PEACHY_GRAPHS', '1') != '0':
        args += ['--compilation-config', json.dumps({'cudagraph_capture_sizes': graph_sizes(slots)})]
    return env, args


class Holds:
    """Wakes that keep a worker awake. A hold waits for the model, then for `seconds`, and ends early once a real
    request has been answered after it began (the endpoint's idle timeout keeps the worker warm from there)."""

    def __init__(self, grace=5.0):
        self.last_served = 0.0
        self.grace = grace
        self.held = 0

    def served(self):
        self.last_served = time.time()

    def hold(self, seconds, ready=lambda: True, wait_for_ready=3600, tick=1.0):
        seconds = max(0, min(int(seconds or 0), MOST_HOLD))
        if not seconds:
            return {'held': 0, 'why': 'asked'}
        t0 = time.time()
        while not ready() and time.time() - t0 < wait_for_ready:
            time.sleep(tick)
        began = time.time()
        self.held += 1
        try:
            while time.time() - began < seconds:
                if self.last_served > began and time.time() - self.last_served >= self.grace:
                    return {'held': round(time.time() - began, 1), 'why': 'a request was answered'}
                time.sleep(tick)
            return {'held': round(time.time() - began, 1), 'why': 'time'}
        finally:
            self.held -= 1


def wake_input(hold=180):
    """The job that wakes a model: {"do": "peachytime", "hold": seconds}."""
    return {'do': 'peachytime', 'hold': max(0, min(int(hold), MOST_HOLD))}
