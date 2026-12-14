"""How a training run is going, in a small file the studio reads (out/status/JOB.json).

    s = Status('phaethon', stages=PHAETHON_STAGES)
    s.stage('learning', total=1280, unit='steps')
    s.update(step=410, loss=0.61)                 # written at most every 2 seconds (force=True: now)
    s.point('loss', 0.61)                         # a point on the little graph
    s.metric('exactly right', 0.62, '62%')        # the number that matters most, shown big
    s.done('one answer right 71%, best of 4 right 83%')
    s.failed('out of GPU memory')

Several processes can write the same job one after another (Phaethon's five steps): each keeps what the ones
before it wrote (the stages done, the graphs).
"""
import json
import os
import time

from . import lines

ROOT = os.environ.get('HYPERION_STATUS') or os.path.join(lines.out(), 'status')       # out/status, or out-nyx/status for Nyx
KEPLER_STAGES = ['learning', 'trading base'] + (['quant'] if lines.settings('kepler').get('quant') else [])     # Aegis: the quant
ORION_STAGES = ['routes', 'crews'] + (['solver'] if lines.settings('orion').get('solver') else [])        # Aegis: the solver
HERMES_STAGES = list(lines.settings('hermes')['skills'])        # the line's skills (Nyx adds ev and building)
CODE_STAGES = ['waiting for the GPU', 'starting', 'ready']
CODE_LEARN_STAGES = ['tasks', 'waiting for the GPU', 'practice', 'learning', 'ready']        # Phaethon-Code-Nyx: it learns
PHAETHON_STAGES = ['practice data', 'everyday answers', 'learning', 'export', 'verifier']
# Lambda: a teacher (Kimi K3.1 Pro) answers and practises on its own pod first (train_lambda/teacher.py), so on the
# students' pod the three big ones only learn, one at a time on the GPU
TAUGHT = bool(lines.get().get('teacher'))
if TAUGHT:
    CODE_LEARN_STAGES = ['from the teacher', 'waiting for the GPU', 'learning']
    PHAETHON_STAGES = ['practice data', 'from the teacher', 'waiting for the GPU', 'learning', 'check']
EUCLID_STAGES = ['from the teacher', 'waiting for the GPU', 'learning']
EVERY = 2.0


def path(job, root=None):
    return os.path.join(root or ROOT, job + '.json')


def read(job, root=None):
    try:
        with open(path(job, root), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class Status:
    def __init__(self, job, stages=None, root=None, fresh=False):
        self.job, self.root = job, root or ROOT
        old = None if fresh else read(job, self.root)
        now = time.time()
        self.s = old or {'job': job, 'started': now, 'history': {}, 'done_stages': [], 'metric': None, 'summary': None}
        self.s.update(stages=stages or self.s.get('stages') or [job], state='running', error=None, updated=now, pid=os.getpid())
        self._last = 0.0
        self.write(force=True)

    def stage(self, name, total=None, unit=None):
        st = self.s['stages']
        if name not in st:
            st.append(name)
        k = st.index(name)
        for earlier in st[:k]:
            if earlier not in self.s['done_stages']:
                self.s['done_stages'].append(earlier)
        self.s.update(stage=name, stage_index=k, step=0, total=total, unit=unit, stage_started=time.time(), loss=None, note=None)
        self.write(force=True)

    def update(self, force=False, **fields):
        self.s.update(fields)
        self.write(force)

    def point(self, key, value, most=80):
        h = self.s['history'].setdefault(key, [])
        h.append(float(value))
        del h[:-most]

    def metric(self, name, value, show=None):
        self.s['metric'] = {'name': name, 'value': float(value), 'show': show or ('%.3g' % value)}
        self.point(name, value)
        self.write(force=True)

    def stage_done(self):
        if self.s.get('stage') and self.s['stage'] not in self.s['done_stages']:
            self.s['done_stages'].append(self.s['stage'])
        self.write(force=True)

    def done(self, summary=None, last=True):
        self.stage_done()
        if summary:
            self.s['summary'] = summary
        if last:
            self.s['state'] = 'done'
        self.write(force=True)

    def failed(self, error):
        self.s.update(state='failed', error=str(error)[-400:])
        self.write(force=True)

    def write(self, force=False):
        now = time.time()
        if not force and now - self._last < EVERY:
            return
        self._last = now
        self.s['updated'] = now
        os.makedirs(self.root, exist_ok=True)
        # each process writes its own temporary file: two steps of one job running at once (Kepler-Aegis's trading
        # base and its quant, December 11) used to share one, and the second os.replace crashed the first
        tmp = '%s.%d.tmp' % (path(self.job, self.root), os.getpid())
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.s, f)
        os.replace(tmp, path(self.job, self.root))
