#!/usr/bin/env python3
"""Hyperion's training studio: start, watch and save Kepler, Phaethon, Orion and Hermes, and start Phaethon Code's
brain, all on one screen.

    python3 studio.py                  # open it (Primal, the first line)
    python3 studio.py --line nyx       # the Nyx line: bigger models, on an H200
    python3 studio.py --price 2.19     # what the pod costs an hour, so it can show what you've spent so far

Keys:  m  menu    ← →  choose    s  start (or carry on)    a  start all    x  stop    l  its log
       u  save the finished models to Hugging Face (private)    q  close the studio (training keeps going)

Training runs on its own, in the background: close the studio (or the browser) and it carries on; open the
studio again to see where it's got to. Logs are in logs/, the models in out/ (Nyx's in out-nyx/).
"""
import argparse
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _line_asked(argv):
    for i, a in enumerate(argv):
        if a == '--line' and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith('--line='):
            return a.split('=', 1)[1]
    return None


if __name__ == '__main__' and _line_asked(sys.argv[1:]):
    os.environ['HYPERION_LINE'] = _line_asked(sys.argv[1:]).strip().lower()     # (everything it starts follows)
from common import lines  # noqa: E402
from common import status as S  # noqa: E402

# ── colours ────────────────────────────────────────────────────────────────────────────────────────
PAPER, CARD, INK, DIM, FAINT, TRACK = '#14151c', '#1d1f2a', '#ececf3', '#9497ab', '#5d6075', '#2c2f3d'
COPPER, AMBER, MINT, SKY, RED, GREEN = '#f08a3c', '#f2c14e', '#3fc9a0', '#4ab6f0', '#ff6b6b', '#4fd18b'
LINE = lines.get()
NYX = lines.current() != 'primal'
LOGS = 'logs/' if not NYX else 'logs/%s-' % lines.current()
LEARNS_CODE = bool(LINE['code'].get('learn'))
CLUSTER = list(LINE.get('cluster', []))          # Aegis: Phaethon and Phaethon Code train on GPU clusters (train_aegis/)
TAUGHT = bool(LINE.get('teacher'))               # Lambda: Kimi K3.1 Pro taught on its own pod first (train_lambda/)
BIG = TAUGHT and LINE['phaethon'].get('learner') == '27b'      # Lambda's Phaethon: a LoRA on the 27B, like Phaethon Code's


def _o(job, name):
    return os.path.join(lines.out(job), name)


JOBS = {
    'kepler': {'name': lines.name('kepler'), 'color': '#8c8cff', 'for': lines.ABOUT['kepler']['for'], 'log': LOGS + 'kepler.log',
               'files': [(_o('kepler', 'kepler.hyp.npz'), 'kepler/kepler.hyp.npz'),
                         (_o('kepler', 'trader-base.npz'), 'kepler/trader-base.npz'),
                         (_o('kepler', 'trader-base-short.npz'), 'kepler/trader-base-short.npz'),
                         (_o('kepler', 'quant.pt'), 'kepler/quant.pt'), (_o('kepler', 'quant-report.json'), 'kepler/quant-report.json')]},
    'phaethon': {'name': lines.name('phaethon'), 'color': '#f2709a', 'for': lines.ABOUT['phaethon']['for'], 'log': LOGS + 'phaethon.log',
                 'files': [(_o('phaethon', 'phaethon.hyp.npz'), 'phaethon/phaethon.hyp.npz'), (_o('phaethon', 'tokenizer.json'), 'phaethon/tokenizer.json'),
                           (_o('phaethon', 'verifier.npz'), 'phaethon/verifier.npz'), (_o('phaethon', 'report.json'), 'phaethon/report.json'),
                           (_o('phaethon', 'lora.pt'), 'phaethon/lora.pt')],
                 # Nyx: its Hugging Face copy, in a repo of its own (vLLM serves it from there, on RunPod's API)
                 'folders': [(_o('phaethon', 'hf'), '', 'phaethon')] if LINE['phaethon'].get('hf_copy') else []},
    'orion': {'name': lines.name('orion'), 'color': '#5fd3c6', 'for': lines.ABOUT['orion']['for'], 'log': LOGS + 'orion.log',
              'files': [(_o('orion', 'orion.npz'), 'orion/orion.npz'), (_o('orion', 'crew.npz'), 'orion/crew.npz'),
                        (_o('orion', 'solver.pt'), 'orion/solver.pt')]},
    'hermes': {'name': lines.name('hermes'), 'color': '#ffb36b', 'for': lines.ABOUT['hermes']['for'], 'log': LOGS + 'hermes.log',
               'files': [(_o('hermes', 'hermes-%s.npz' % k), 'hermes/hermes-%s.npz' % k) for k in S.HERMES_STAGES]},
    'code': {'name': lines.name('code'), 'color': '#c3e88d', 'log': LOGS + 'code.log',
             'for': 'the coder: learns from its own passed fixes' if LEARNS_CODE else 'the coder: not trained, downloaded',
             'files': [(_o('code', 'practice.jsonl'), 'code/practice.jsonl')] if LEARNS_CODE else [],
             'folders': [(_o('code', 'lora'), '', 'code')] if LEARNS_CODE else []},
}
if BIG:                                          # Lambda's Phaethon: its LoRA in a repo of its own, and its check
    JOBS['phaethon']['files'] = [(_o('phaethon', 'check.json'), 'phaethon/check.json')]
    JOBS['phaethon']['folders'] = [(_o('phaethon', 'lora'), '', 'phaethon')]
if 'euclid' in LINE:                             # Lambda: Euclid, the sixth model (3D models in OpenSCAD)
    JOBS['euclid'] = {'name': lines.name('euclid'), 'color': lines.ABOUT['euclid']['color'], 'for': lines.ABOUT['euclid']['for'],
                      'log': LOGS + 'euclid.log', 'files': [(_o('euclid', 'practice.jsonl'), 'euclid/practice.jsonl')],
                      'folders': [(_o('euclid', 'lora'), '', 'euclid')]}
ORDER = ['kepler', 'phaethon', 'orion', 'hermes', 'code'] + (['euclid'] if 'euclid' in JOBS else [])
TRAINING = [j for j in ['kepler', 'phaethon', 'orion', 'hermes'] + (['euclid'] if 'euclid' in JOBS else []) if j not in CLUSTER]
SAVED = TRAINING + (['code'] if LEARNS_CODE and 'code' not in CLUSTER else [])          # the models that make files to save
if CLUSTER:
    HINT = {'kepler': 'About 14-20 hours on this GPU: the 160M calculator, its trading base, then the quant across 48 markets.',
            'phaethon': 'The full Kimi K3, on your own RunPod endpoint (serve/llm): nothing to train here (train_aegis/README.md).',
            'orion': 'Routes and crews on the CPU\'s cores (company days up to 250 jobs), then the solver on the GPU: about 20-30 hours.',
            'hermes': 'Seven skills, pilots 512 wide, each flown on 24,000 worlds at once on the GPU: about 10-15 hours.',
            'code': 'The same Kimi K3 endpoint as Phaethon-Aegis: nothing to train here (train_aegis/README.md).'}
elif TAUGHT:
    HINT = {'kepler': 'Starts from the biggest Kepler so far (160M): about 3-4 hours on the GPU, its trading base, then the quant.',
            'phaethon': 'Its tool practice, then a LoRA on the 27B from its teacher\'s answers (its turn on the GPU), then its check.',
            'orion': 'Starts from the biggest Orion so far: routes and crews on the CPU\'s cores, then the route solver.',
            'hermes': 'Starts from the widest pilots so far, flown on thousands of worlds at once on the GPU: about 3-4 hours.',
            'code': 'A LoRA on the 27B from its teacher\'s fixes that passed (its turn on the GPU): about 1-2 hours.',
            'euclid': 'A LoRA on the 27B from its teacher\'s 3D models that checked out (its turn on the GPU): about an hour.'}
elif LINE.get('builds_off') or os.environ.get('HYPERION_FROM'):
    HINT = {'kepler': 'Starts from the earlier line\'s Kepler: about 2 hours on this GPU, then its trading base.',
            'phaethon': 'Starts from what the earlier Phaethon learned: about 5-6 hours (teacher, learning, checks).',
            'orion': 'Starts from the earlier Orion: about 3-4 hours on the CPU\'s cores (company days up to 250 jobs).',
            'hermes': 'Starts from the earlier pilots: about 3-4 hours, 4,000 worlds at once on the GPU.',
            'code': 'Starts from what the earlier Phaethon Code learned: about 4 hours, once Phaethon is done.'}
elif NYX:
    HINT = {'kepler': 'About 3 hours on this GPU (bfloat16), then about half an hour for its trading base.',
            'phaethon': 'About 7-8 hours: its teacher answers first, then it learns (Qwen3-8B), then its checks.',
            'orion': 'About 4-5 hours on the CPU\'s cores (company-sized days too): it runs alongside the others.',
            'hermes': 'About 7 hours for its seven skills (cars and buildings are new), on wider worlds, on the CPU\'s cores.',
            'code': 'Practises on 974 tasks, then learns from the fixes that passed: about 4 hours, once Phaethon is done.'}
else:
    HINT = {'kepler': 'About 2-3 hours on this GPU, then a couple of minutes for its trading base.',
            'phaethon': 'About 4-5 hours, in five steps.',
            'orion': 'About an hour, on the CPU\'s cores: it runs alongside the others.',
            'hermes': 'About an hour for its five skills, on the CPU\'s cores: it runs alongside the others.',
            'code': 'Not trained: its 58 GB brain is downloaded and started once the GPU is free.'}


def files_of(job):
    """(local path, path in the repo, which repo: None for the line's own) of each of a model's files there is now."""
    out = []
    for t in JOBS[job]['files']:
        if os.path.exists(os.path.join(HERE, t[0])):
            out.append((t[0], t[1], t[2] if len(t) > 2 else None))
    for folder, prefix, which in JOBS[job].get('folders', []):
        d = os.path.join(HERE, folder)
        for root, _, names in sorted(os.walk(d)) if os.path.isdir(d) else []:
            for n in sorted(names):
                p = os.path.join(root, n)
                out.append((os.path.relpath(p, HERE), prefix + os.path.relpath(p, d).replace(os.sep, '/'), LINE['hf'].get(which)))
    return out


CODE_DISK_GB = 75


def _rgb(h):
    h = h.lstrip('#')
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _to256(r, g, b):
    if max(r, g, b) - min(r, g, b) < 32:
        gray = round((r + g + b) / 3)
        return 16 if gray < 8 else 231 if gray > 248 else 232 + min(23, round((gray - 8) / 247 * 24))
    q = lambda v: 0 if v < 48 else 1 if v < 115 else min(5, (v - 35) // 40)    # noqa: E731
    return 16 + 36 * q(r) + 6 * q(g) + q(b)


TRUE = os.environ.get('COLORTERM', '').lower() in ('truecolor', '24bit') or os.environ.get('STUDIO_COLOR') == 'truecolor'


def sgr(fg, bg, bold):
    def one(c, base):
        r, g, b = _rgb(c)
        return '%d;2;%d;%d;%d' % (base, r, g, b) if TRUE else '%d;5;%d' % (base, _to256(r, g, b))
    return '\x1b[0;%s;%s%sm' % (one(fg, 38), one(bg, 48), ';1' if bold else '')


# ── a screen of cells ──────────────────────────────────────────────────────────────────────────────
class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.limit = None                        # while drawing inside a card: nothing past its right edge
        self.bottom = None                       # ... or below its bottom
        self.cells = [[(' ', INK, PAPER, False) for _ in range(w)] for _ in range(h)]

    def put(self, x, y, text, fg=INK, bg=None, bold=False):
        if not 0 <= y < self.h or (self.bottom is not None and y >= self.bottom):
            return x
        for ch in text:
            if self.limit is not None and x >= self.limit:
                break
            if 0 <= x < self.w:
                self.cells[y][x] = (ch, fg, bg or self.cells[y][x][2], bold)
            x += 1
        return x

    def fill(self, x, y, w, h, bg):
        for yy in range(max(0, y), min(self.h, y + h)):
            for xx in range(max(0, x), min(self.w, x + w)):
                self.cells[yy][xx] = (' ', INK, bg, False)

    def box(self, x, y, w, h, color, bg=CARD, title=None, right=None):
        """A rounded card: its own paper, a coloured edge, a title in the top line."""
        self.fill(x, y, w, h, bg)
        self.put(x, y, '╭' + '─' * (w - 2) + '╮', color, bg)
        for yy in range(y + 1, y + h - 1):
            self.put(x, yy, '│', color, bg)
            self.put(x + w - 1, yy, '│', color, bg)
        self.put(x, y + h - 1, '╰' + '─' * (w - 2) + '╯', color, bg)
        if title:
            self.put(x + 2, y, ' %s ' % title, color, bg, True)
        if right:
            text, fg = right
            self.put(x + w - 3 - len(text), y, ' %s ' % text, fg, bg, True)

    def text_lines(self):
        return [''.join(c[0] for c in row) for row in self.cells]

    def ansi_lines(self):
        out = []
        for row in self.cells:
            parts, last = [], None
            for ch, fg, bg, bold in row:
                a = (fg, bg, bold)
                if a != last:
                    parts.append(sgr(fg, bg, bold))
                    last = a
                parts.append(ch)
            out.append(''.join(parts) + '\x1b[0m')
        return out


# ── little pieces ──────────────────────────────────────────────────────────────────────────────────
BLOCKS = ' ▏▎▍▌▋▊▉█'
SPARK = '▁▂▃▄▅▆▇█'


def bar(c, x, y, w, frac, color):
    frac = max(0.0, min(1.0, frac or 0.0))
    full = frac * w
    n = int(full)
    c.put(x, y, '█' * n, color, TRACK)
    if n < w:
        c.put(x + n, y, BLOCKS[int((full - n) * 8)], color, TRACK)
        c.put(x + n + 1, y, ' ' * (w - n - 1), color, TRACK)


def spark(values, width):
    v = list(values)[-width:]
    if not v:
        return ''
    lo, hi = min(v), max(v)
    return ''.join(SPARK[int((x - lo) / (hi - lo) * 7) if hi > lo else 3] for x in v)


def nice_time(sec):
    if sec is None or sec != sec or sec < 0:
        return '—'
    sec = int(sec)
    if sec < 60:
        return '%d s' % sec
    if sec < 3600:
        return '%d min' % (sec // 60)
    return '%d h %02d min' % (sec // 3600, sec % 3600 // 60)


def num(n):
    return '{:,}'.format(int(n)) if n is not None else '—'


def size(path):
    try:
        b = os.path.getsize(path)
    except OSError:
        return None
    for unit in ('B', 'KB', 'MB', 'GB'):
        if b < 1024 or unit == 'GB':
            return ('%.1f %s' % (b, unit)) if unit in ('GB',) else '%d %s' % (b, unit)
        b /= 1024


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


# ── what's going on ────────────────────────────────────────────────────────────────────────────────
def job_state(job, root=None):
    """(state word, the status dict). States: new, starting, running, stopped, failed, done."""
    st = S.read(job, root)
    pidfile = os.path.join(root or S.ROOT, job + '.pid')
    pid = None
    if os.path.exists(pidfile):
        try:
            pid = int(open(pidfile).read().strip() or 0)
        except ValueError:
            pid = None
    running = alive(pid) or (st and alive(st.get('pid')))
    if st is None:
        if pid and not running:                         # started, and gone before it could say anything
            return 'failed', {'error': 'it stopped before it began: press l to see why'}
        return ('starting' if running else 'new'), {}
    if st.get('state') == 'done':
        if job == 'code' and not TAUGHT:               # Phaethon Code: "done" means its brain came up; is it still there?
            return ('ready' if code_brain_alive() else 'stopped'), st
        return 'done', st
    if st.get('state') == 'failed':                   # (a new run sets it back to running when it starts)
        return 'failed', st
    if running:
        return 'running', st
    return 'stopped', st


def code_folder():
    for name in ('Phaetheon-Code', 'phaetheon-code'):
        p = os.path.join(os.path.dirname(HERE), name)
        if os.path.isdir(p):
            return p
    return None


def code_brain_alive():
    where = code_folder()
    try:
        with open(os.path.join(where, 'logs', 'brain.pid')) as f:
            return alive(int(f.read().strip()))
    except (OSError, ValueError, TypeError):
        return False


def eta(st):
    step, total, t0 = st.get('step') or 0, st.get('total'), st.get('stage_started')
    step0 = st.get('step0') or 0
    if not total or not t0 or step - step0 <= 0:
        return None
    rate = (step - step0) / max(1e-6, time.time() - t0)
    return (total - step) / rate


class Gpu:
    """nvidia-smi every few seconds, in the background."""

    def __init__(self):
        self.info = None
        self.ok = shutil.which('nvidia-smi') is not None
        if self.ok:
            threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try:
                out = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
                                      '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
                f = [x.strip() for x in out.splitlines()[0].split(',')]
                self.info = {'name': f[0], 'util': float(f[1]), 'used': float(f[2]) / 1024, 'total': float(f[3]) / 1024,
                             'temp': float(f[4]), 'watts': float(f[5]) if f[5] not in ('', '[N/A]') else None}
            except Exception:
                self.info = None
            time.sleep(3)


# ── drawing ────────────────────────────────────────────────────────────────────────────────────────
PILL = {'new': ('○ not started', FAINT), 'starting': ('◌ starting', AMBER), 'running': ('● training', GREEN),
        'stopped': ('■ stopped', AMBER), 'failed': ('✗ stopped with an error', RED), 'done': ('✓ done', GREEN),
        'ready': ('● ready', GREEN)}


def draw_card(c, x, y, w, h, job, state, st, selected):
    J = JOBS[job]
    color = J['color']
    text, fg = PILL[state]
    if state == 'running' and st.get('stage') and len(st.get('stages') or []) > 1:
        text = '● %s' % st['stage']
    if job == 'code' and state == 'running' and st.get('stage') == 'waiting for the GPU':
        text, fg = '◌ waiting for the GPU', AMBER
    c.box(x, y, w, h, color if selected else FAINT, title=('▸ ' if selected else '') + J['name'], right=(text, fg))
    ix, iw = x + 2, w - 4
    c.limit, c.bottom = ix + iw, y + h - 1
    try:
        _card_body(c, ix, iw, y, h, job, state, st, color)
    finally:
        c.limit = c.bottom = None


def _card_body(c, ix, iw, y, h, job, state, st, color):
    J = JOBS[job]
    yy = y + 1
    about = st.get('about') or J['for']
    c.put(ix, yy, about[:iw], DIM)
    yy += 1
    stages = st.get('stages') or []
    if len(stages) > 1 and job != 'code':                  # a job's steps, as a row of dots
        done_set = set(st.get('done_stages') or [])
        full = sum(len(n) + 4 for n in stages) <= iw
        xx = ix
        for name in stages:
            done_, now_ = name in done_set, name == st.get('stage') and name not in done_set
            mark, col = ('●', color) if done_ else ('◐', AMBER) if now_ else ('○', FAINT)
            c.put(xx, yy, mark, col)
            xx += 2
            if full or now_:
                xx = c.put(xx, yy, name, INK if (done_ or now_) else FAINT) + 2
        yy += 1
    if state == 'new':
        c.put(ix, yy + 1, 'Press ', DIM)
        c.put(ix + 6, yy + 1, ' s ', PAPER, color, True)
        c.put(ix + 10, yy + 1, 'to start %s.' % J['name'], DIM)
        lines = textwrap.wrap(HINT[job], max(10, iw))[:3]
        for k, line in enumerate(lines):
            c.put(ix, yy + 3 + k, line, FAINT)
        if job == 'code':
            free = disk_free_gb()
            if free < CODE_DISK_GB:
                c.put(ix, yy + 3 + len(lines), ('Needs %d GB of free disk (this has %d).' % (CODE_DISK_GB, free))[:iw], RED)
        return
    if job == 'code':
        return _code_body(c, ix, iw, yy, y, h, state, st)
    total, step = st.get('total'), st.get('step') or 0
    frac = (step / total) if total else (1.0 if state == 'done' else 0.0)
    if state == 'done':
        frac = 1.0
    label = '%s · %s of %s %s' % (st.get('stage') or '', num(step), num(total), st.get('unit') or '') if total else (st.get('stage') or '')
    c.put(ix, yy, label[:iw], INK, bold=True)
    yy += 1
    bar(c, ix, yy, iw - 6, frac, color)
    c.put(ix + iw - 5, yy, '%4d%%' % round(100 * frac), color, bold=True)
    yy += 2 if h >= 11 else 1
    m = st.get('metric')
    if m:
        c.put(ix, yy, m['name'], DIM)
        xx = c.put(ix + len(m['name']) + 1, yy, m['show'], color, bold=True)
        c.put(xx + 2, yy, spark(st.get('history', {}).get(m['name'], []), max(0, ix + iw - xx - 2)), color)
        yy += 1
    if st.get('loss') is not None or st.get('history', {}).get('loss'):
        lv = st.get('loss')
        c.put(ix, yy, 'loss', DIM)
        xx = c.put(ix + 5, yy, '%.3f' % lv if lv is not None else '—', INK, bold=True)
        c.put(xx + 2, yy, spark(st.get('history', {}).get('loss', []), max(0, ix + iw - xx - 2)), SKY)
        yy += 1
    if state == 'running':
        left = eta(st)
        line = 'about %s left in this step' % nice_time(left) if len(stages) > 1 else 'about %s left' % nice_time(left)
        c.put(ix, yy, line if left else 'working it out…', AMBER)
    elif state == 'stopped':
        c.put(ix, yy, '■ stopped · press s to carry on', AMBER)
    elif state == 'failed':
        c.put(ix, yy, ('✗ ' + (st.get('error') or 'it stopped'))[:iw], RED)
        c.put(ix, yy + 1, 'Press l to see the log, s to try again.'[:iw], DIM)
        return
    elif state == 'done':
        c.put(ix, yy, ('✓ ' + (st.get('summary') or 'finished'))[:iw], GREEN, bold=True)
    yy += 1
    note = st.get('note')
    if note and yy < y + h - 1:
        c.put(ix, yy, note[:iw], FAINT)


def _code_body(c, ix, iw, yy, y, h, state, st):
    """Phaethon Code's card: it isn't trained, so no progress bar: what it's waiting for, then how to use it."""
    where = code_folder() or '../Phaetheon-Code'
    if state == 'ready':
        c.put(ix, yy, 'The brain is running on this pod.', GREEN, bold=True)
        c.put(ix, yy + 2, 'In a terminal:', DIM)
        c.put(ix, yy + 3, 'cd %s' % where, INK)
        c.put(ix, yy + 4, 'python3 coder.py --check', INK)
        c.put(ix, yy + 6, 'x stops it (and frees the GPU).', FAINT)
        return
    if state == 'running':
        stage = st.get('stage')
        c.put(ix, yy, (stage or '')[:1].upper() + (stage or '')[1:], INK, bold=True)
        tips = {'waiting for the GPU': 'It starts by itself when Kepler and Phaethon finish training.',
                'starting': 'The first time: installing vLLM, then downloading the model (58 GB), 10-30 min.'}
        for k, line in enumerate(textwrap.wrap(tips.get(stage, ''), max(10, iw))[:2]):
            c.put(ix, yy + 1 + k, line, DIM)
        note = st.get('note')
        if note:
            for k, line in enumerate(textwrap.wrap(note, max(10, iw))[:2]):
                c.put(ix, yy + 4 + k, line, FAINT)
        return
    if state == 'stopped':
        c.put(ix, yy, '■ the brain isn\'t running', AMBER)
        c.put(ix, yy + 1, 'Press s to start it again.', DIM)
        return
    if state == 'failed':
        for k, line in enumerate(textwrap.wrap('✗ ' + (st.get('error') or 'it stopped'), max(10, iw))[:3]):
            c.put(ix, yy + k, line, RED)
        c.put(ix, yy + 4, 'Press l to see the log, s to try again.'[:iw], DIM)


def disk_free_gb():
    try:
        return shutil.disk_usage('/workspace' if os.path.isdir('/workspace') else HERE).free / 1e9
    except OSError:
        return 0.0


def draw_main(c, ui):
    w, h = c.w, c.h
    # the header: a little chip, the name, and what this pod is up to
    c.put(2, 1, '▗▄▖', COPPER)
    c.put(2, 2, '▝▀▘', AMBER)
    xx = c.put(6, 1, 'hyperion', COPPER, bold=True)
    xx = c.put(xx + 1, 1, '· model training studio ·', INK)
    c.put(xx + 1, 1, LINE['name'], '#b9a3ff' if NYX else MINT, bold=True)
    c.put(6, 2, ('Kepler, Phaethon, Orion, Hermes and Phaethon Code, %s: bigger, and trained longer' % LINE['name']) if NYX else
          'Kepler, Phaethon, Orion and Hermes, trained the way the chip computes (int8) · and Phaethon Code', DIM)
    g = ui.gpu.info
    starts = [st.get('started') for st in (S.read(j) for j in ORDER) if st and st.get('started')]
    right = []
    if g:
        right.append((g['name'].replace('NVIDIA ', ''), MINT))
    if starts:
        hours = (time.time() - min(starts)) / 3600
        right.append(('running %s' % nice_time(hours * 3600), INK))
        guard = guard_state()
        if guard and guard.get('spent') is not None:
            right.append(('≈ $%.2f so far · stops at $%.0f' % (guard['spent'], guard.get('most', 0)), AMBER))
        elif ui.price:
            right.append(('≈ $%.2f so far' % (hours * ui.price), AMBER))
    width = sum(len(t) for t, _ in right) + 3 * max(0, len(right) - 1)
    x = w - 2 - width
    for k, (text, col) in enumerate(right):
        if k:
            x = c.put(x, 1, ' · ', FAINT)
        x = c.put(x, 1, text, col, bold=col == AMBER)
    # the cards: side by side if there's room, else in rows
    top = 4
    states = {j: job_state(j) for j in ORDER}
    cols = 3 if w >= 120 else 2 if w >= 80 else 1
    rows = -(-len(ORDER) // cols)
    def room_for(ch, log=True):
        return top + rows * (ch + 1) + 5 + 4 + (4 if log else 0) + 4 <= h
    ch = 11 if room_for(11) else 10 if room_for(10) or room_for(10, False) else max(6, (h - 10) // rows - 1)
    cw = (w - 4 - 2 * (cols - 1)) // cols
    for k, j in enumerate(ORDER):
        r, col = divmod(k, cols)
        draw_card(c, 2 + col * (cw + 2), top + r * (ch + 1), cw, ch, j, *states[j], ui.sel == k)
    y = top + rows * (ch + 1)
    # the machine
    c.box(2, y, w - 4, 4, MINT, title='This pod')
    yy, x = y + 1, 4
    if g:
        x = c.put(x, yy, 'GPU ', DIM)
        bar(c, x, yy, 14, g['util'] / 100, MINT)
        x = c.put(x + 15, yy, '%3d%%' % g['util'], MINT, bold=True)
        x = c.put(x + 3, yy, 'memory ', DIM)
        bar(c, x, yy, 14, g['used'] / max(1, g['total']), SKY)
        x = c.put(x + 15, yy, '%.0f of %.0f GB' % (g['used'], g['total']), SKY, bold=True)
        x = c.put(x + 3, yy, '%d°C' % g['temp'], AMBER if g['temp'] < 80 else RED, bold=True)
        if g.get('watts'):
            c.put(x + 3, yy, '%d W' % g['watts'], DIM)
    else:
        c.limit = w - 4
        c.put(x, yy, 'No GPU here (nvidia-smi isn\'t answering): fine for looking, not for training.', DIM)
        c.limit = None
    x = c.put(4, yy + 1, 'disk ', DIM)
    free_gb = disk_free_gb()
    x = c.put(x, yy + 1, '%.0f GB free' % free_gb, GREEN if free_gb > 10 else RED, bold=True)
    c.limit = w - 4
    c.put(x + 3, yy + 1, 'logs in logs/ · models in %s/ · close the studio any time: training carries on' % lines.out(), FAINT)
    c.limit = None
    y += 5
    # ready to save, or saving
    ready = [(t[0], t[1]) for j in ORDER for t in files_of(j)]
    auto = saver_state() if ui.autosave else None
    if ui.upload and y + 4 < h - 2:
        y = draw_upload(c, ui, y)
    elif auto and auto.get('files') and auto.get('state') != 'off' and y + 4 < h - 2:
        y = draw_upload(c, ui, y, auto)
    elif ui.autosave and y + 3 < h - 2:
        c.box(2, y, w - 4, 3, AMBER, title='Saving by itself', right=('on', GREEN))
        c.limit = w - 4
        if auto and auto.get('state') == 'failed':
            c.put(4, y + 1, '✗ ' + (auto.get('error') or 'it stopped'), RED, bold=True)
        elif saver_running():
            c.put(4, y + 1, 'Each model goes to huggingface.co/%s as soon as it finishes. Nothing has finished yet.'
                  % (auto.get('repo_id') or ui.repo), DIM)
        else:
            c.put(4, y + 1, 'The saver isn\'t running: it starts with "Start everything" (or m → Save by itself).', AMBER)
        c.limit = None
        y += 4
    elif y + 3 < h - 2:
        c.box(2, y, w - 4, 3, AMBER, title='Ready to save')
        if ready:
            text = ' · '.join('%s %s' % (os.path.basename(l_), size(os.path.join(HERE, l_))) for l_, _ in ready)
            xx = c.put(4, y + 1, ' u ', PAPER, AMBER, True)
            c.put(xx + 1, y + 1, ('to Hugging Face: ' + text)[:w - xx - 6], INK)
        else:
            c.put(4, y + 1, 'Nothing yet: the models appear here as they finish.', DIM)
        y += 4
    # the latest lines of the chosen one's log, in whatever room is left
    room = h - 4 - y
    if room >= 4:
        job = ORDER[ui.sel]
        c.box(2, y, w - 4, room, FAINT, bg=PAPER, title='%s · latest from its log' % JOBS[job]['name'], right=('l: all of it', FAINT))
        c.limit = w - 4
        for k, line in enumerate(log_tail(job, room - 2)):
            c.put(4, y + 1 + k, line, RED if ('Error' in line or 'Traceback' in line) else GREEN if line.startswith('==') else DIM)
        c.limit = None
    draw_keys(c, ui)


def draw_upload(c, ui, y, up=None):
    """The saving to Hugging Face, file by file, inside the studio (the studio's own, or the saver's). Returns the
    next free row."""
    up = up or ui.upload
    auto = up is not ui.upload
    w, h = c.w, c.h
    files = up['files']
    room = max(1, min(len(files), h - 4 - y - 3))
    sent = sum(1 for f in files if f['state'] in ('done', 'same'))
    if up.get('error'):
        right = ('✗ stopped', RED)
    elif up.get('finished') or (auto and up.get('state') in ('done', 'watching')):
        right = ('✓ all saved' if up.get('state') != 'watching' else '✓ saved · watching for more', GREEN)
    else:
        right = ('%d of %d' % (sent, len(files)), SKY)
    c.box(2, y, w - 4, room + 2 + (1 if up.get('error') or up.get('finished') else 0), SKY,
          title='%s · %s' % ('Saving by itself' if auto else 'Saving to Hugging Face', up.get('repo_id') or up.get('repo') or '…'),
          right=right)
    now = next((k for k, f in enumerate(files) if f['state'] == 'sending'), 0)
    first = max(0, min(now - room // 2, len(files) - room))
    c.limit = w - 4
    spin = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[int(time.time() * 8) % 10]
    for k, f in enumerate(files[first:first + room]):
        yy = y + 1 + k
        mark, col = {'done': ('✓', GREEN), 'same': ('=', DIM), 'sending': (spin, SKY), 'failed': ('✗', RED)}.get(f['state'], ('·', FAINT))
        c.put(4, yy, mark, col, bold=True)
        x = c.put(6, yy, f['rem'], INK if f['state'] != 'waiting' else DIM)
        x = c.put(x + 2, yy, f['size'], DIM)
        if f['state'] == 'sending':
            c.put(x + 2, yy, 'sending… %s' % nice_time(time.time() - f['t0']), SKY)
        elif f['state'] == 'done':
            c.put(x + 2, yy, 'saved in %s' % nice_time(f['secs']), FAINT)
        elif f['state'] == 'same':
            c.put(x + 2, yy, 'already saved, unchanged', FAINT)
    yy = y + 1 + room
    if up.get('error'):
        c.put(4, yy, up['error'], RED, bold=True)
    elif up.get('finished'):
        c.put(4, yy, 'Everything is on huggingface.co/%s (private). Press u again after more finish.' % up['repo'], GREEN, bold=True)
    c.limit = None
    return yy + 2 if (up.get('error') or up.get('finished')) else yy + 1


def log_tail(job, n):
    try:
        with open(os.path.join(HERE, JOBS[job]['log']), 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 200000))
            lines = f.read().decode('utf-8', 'replace').replace('\r', '\n').splitlines()
    except OSError:
        return ['(nothing yet: start %s with s)' % JOBS[job]['name']]
    return [ln for ln in lines if ln.strip()][-n:]


def draw_keys(c, ui):
    y = c.h - 2
    if ui.ask:
        c.fill(0, y - 1, c.w, 3, CARD)
        x = c.put(2, y, ui.ask['prompt'], AMBER, CARD, True)
        shown = ui.ask['text'] if not ui.ask.get('secret') else '•' * len(ui.ask['text'])
        c.put(x + 1, y, shown + '▏', INK, CARD)
        return
    if ui.msg and time.time() - ui.msg[2] < 8:
        c.put(2, y - 1, ui.msg[0][:c.w - 4], ui.msg[1], bold=True)
    keys = [('m', 'menu'), ('←→', 'choose'), ('s', 'start'), ('a', 'start all'), ('x', 'stop'), ('l', 'log'),
            ('u', 'save to Hugging Face'), ('q', 'close')]
    x = 2
    for k, what in keys:
        if x + len(k) + len(what) + 4 > c.w:
            break
        x = c.put(x, y, ' %s ' % k, PAPER, COPPER if k in ('s', 'a', 'm') else SKY if k == 'u' else DIM, True)
        x = c.put(x + 1, y, what, INK) + 2


def menu_items(ui):
    """[(what, label, a few words more)]: what the menu offers now."""
    job = ORDER[ui.sel]
    name = JOBS[job]['name']
    state = job_state(job)[0]
    if job == 'code':
        one = ('stop1', 'Stop Phaethon Code\'s brain', 'frees the GPU') if state in ('running', 'starting', 'ready') else \
              ('start1', 'Start Phaethon Code\'s brain', 'when the GPU is free')
    elif state in ('running', 'starting'):
        one = ('stop1', 'Stop %s' % name, 'it carries on from its last save next time')
    else:
        one = ('start1', ('Carry on with %s' if state in ('stopped', 'failed') else 'Start %s') % name,
               'done already' if state == 'done' else '')
    base = 'Qwen3-4B (bigger)' if ui.base and '4B' in ui.base else 'Qwen3-1.7B'
    return [('all', 'Start everything', 'every model; Phaethon Code waits for the GPU'),
            ('scratch', 'Start everything from scratch', 'puts what\'s there aside and trains it all again'),
            one,
            ('stopall', 'Stop everything', 'training carries on from its last save next time'),
            ('log', 'Show %s\'s log' % name, ''),
            ('save', 'Save to Hugging Face now', 'every finished model, to a private repo'),
            ('autosave', 'Save by itself as models finish: %s' % ('on' if ui.autosave else 'off'),
             'to Hugging Face, in the background, even with the studio closed'),
            ('price', 'What the pod costs an hour: %s' % ('$%.2f' % ui.price if ui.price else 'not set'), 'for the "so far" figure'),
            ('base', 'Phaethon\'s base: %s' % base, 'Enter switches it (before Phaethon starts)'),
            ('repo', 'Hugging Face repo: %s' % ui.repo, 'where Save puts things'),
            ('help', 'What the keys do', ''),
            ('quit', 'Close the studio', 'training carries on')]


def draw_menu(c, ui):
    items = menu_items(ui)
    ui.menu = min(ui.menu, len(items) - 1)
    w = min(c.w - 4, 76)
    h = min(c.h - 2, len(items) + 4)
    x, y = (c.w - w) // 2, max(1, (c.h - h) // 2)
    c.fill(x, y, w, h, CARD)
    c.box(x, y, w, h, COPPER, bg=CARD, title='Menu', right=('↑↓ choose · Enter · Esc', DIM))
    first = max(0, ui.menu - (h - 5))
    c.limit = x + w - 2
    for k, (_, label, more) in enumerate(items[first:first + h - 4]):
        yy = y + 2 + k
        on = first + k == ui.menu
        if on:
            c.fill(x + 1, yy, w - 2, 1, TRACK)
        xx = c.put(x + 2, yy, ('▸ ' if on else '  ') + label, INK if on else DIM, TRACK if on else CARD, on)
        if more:
            c.put(xx + 2, yy, more, FAINT, TRACK if on else CARD)
    c.limit = None


HELP = [('m', 'the menu: everything below, and the settings'),
        ('← → (or 1-5)', 'choose a card'),
        ('s', 'start the chosen one (after a stop, it carries on from its last save)'),
        ('a', 'start everything (Phaethon Code waits until the GPU is free)'),
        ('x', 'stop the chosen one (it asks first)'),
        ('l', 'the chosen one\'s whole log (l again to go back)'),
        ('u', 'save every finished model to Hugging Face now (only what changed)'),
        ('m → Save by itself', 'each model goes to Hugging Face as soon as it finishes'),
        ('q', 'close the studio: training carries on; open it again with python3 studio.py')]


def draw_help(c, ui):
    w = min(c.w - 4, 90)
    h = min(c.h - 2, len(HELP) + 5)
    x, y = (c.w - w) // 2, max(1, (c.h - h) // 2)
    c.fill(x, y, w, h, CARD)
    c.box(x, y, w, h, SKY, bg=CARD, title='The keys', right=('any key: back', DIM))
    c.limit = x + w - 2
    for k, (key, what) in enumerate(HELP[:h - 4]):
        xx = c.put(x + 2, y + 2 + k, ' %s ' % key, PAPER, SKY, True)
        c.put(max(xx + 2, x + 18), y + 2 + k, what, INK, CARD)
    c.limit = None


def draw_log(c, ui):
    job = ORDER[ui.sel]
    J = JOBS[job]
    c.box(1, 0, c.w - 2, c.h - 1, J['color'], title='%s · %s' % (J['name'], J['log']), right=('l: back', DIM))
    lines = log_tail(job, c.h - 3)
    room = c.h - 3
    for k, line in enumerate(lines[-room:]):
        col = RED if ('Error' in line or 'Traceback' in line) else GREEN if line.startswith('==') else INK
        c.put(3, 1 + k, line[:c.w - 6], col, CARD)


def render(ui, w, h):
    c = Canvas(w, h)
    (draw_log if ui.view == 'log' else draw_main)(c, ui)
    if ui.view == 'menu':
        draw_menu(c, ui)
    elif ui.view == 'help':
        draw_help(c, ui)
    return c


# ── doing things ───────────────────────────────────────────────────────────────────────────────────
def start(job, base=None):
    """Start (or carry on) a job in the background, on its own: closing the studio doesn't stop it."""
    state, _ = job_state(job)
    if state in ('running', 'starting'):
        return '%s is already going.' % JOBS[job]['name']
    if job in CLUSTER:
        return '%s is Kimi K3 as it is, on its own RunPod endpoint: nothing to train here (train_aegis/README.md).' % JOBS[job]['name']
    if job == 'kepler':
        cmd = [sys.executable, '-u', 'train_kepler/all.py']
        again = os.path.exists(os.path.join(HERE, _o('kepler', 'last.pt')))
    elif job == 'orion':
        cmd = [sys.executable, '-u', 'train_orion/all.py']
        again = os.path.exists(os.path.join(HERE, _o('orion', 'orion.npz')))
    elif job == 'hermes':
        cmd = [sys.executable, '-u', 'train_hermes/all.py']
        again = os.path.exists(os.path.join(HERE, lines.out('hermes')))
    elif job == 'euclid':
        cmd = [sys.executable, '-u', 'train_lambda/euclid.py']
        again = os.path.exists(os.path.join(HERE, _o('euclid', 'practice.jsonl')))
    elif job == 'phaethon' and BIG:
        cmd = [sys.executable, '-u', 'train_lambda/phaethon.py']
        again = os.path.exists(os.path.join(HERE, _o('phaethon', 'practice.jsonl')))
    elif job == 'code':
        if state == 'ready':
            return 'Phaethon Code\'s brain is already running.'
        if code_folder() is None:
            return 'Phaethon Code isn\'t here: run bash setup.sh (it gets it).'
        cmd = [sys.executable, '-u', 'train_code/all.py' if LEARNS_CODE else 'tools/code_brain.py']
        again = LEARNS_CODE and os.path.exists(os.path.join(HERE, _o('code', 'practice.jsonl')))
    else:
        cmd = [sys.executable, '-u', 'train_phaethon/all.py'] + (['--base', base] if base else [])
        again = os.path.exists(os.path.join(HERE, _o('phaethon', 'lora.pt')))
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    os.makedirs(os.path.join(HERE, S.ROOT), exist_ok=True)
    log = open(os.path.join(HERE, JOBS[job]['log']), 'a')
    log.write('\n== %s: %s\n' % (time.strftime('%Y-%m-%d %H:%M'), ' '.join(cmd[2:])))
    log.flush()
    p = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    with open(os.path.join(HERE, S.ROOT, job + '.pid'), 'w') as f:
        f.write(str(p.pid))
    return '%s started%s.' % (JOBS[job]['name'], ' (carrying on)' if again else '')


def stop(job):
    pidfile = os.path.join(HERE, S.ROOT, job + '.pid')
    said = '%s isn\'t running.' % JOBS[job]['name']
    try:
        with open(pidfile) as f:
            pid = int(f.read().strip())
        os.killpg(pid, signal.SIGTERM)
        said = '%s stopped. Press s to carry on later.' % JOBS[job]['name']
    except (OSError, ValueError):
        pass
    if job == 'code' and code_folder():                # the brain runs on its own: stop it too
        subprocess.run(['bash', 'serve.sh', 'stop'], cwd=code_folder(), capture_output=True, timeout=60)
        said = 'Phaethon Code\'s brain stopped: the GPU is free.'
    return said


def saver_state():
    try:
        with open(os.path.join(HERE, S.ROOT, 'save.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def saver_running():
    st = saver_state()
    return bool(st and st.get('state') in ('watching', 'saving') and alive(st.get('pid')))


def start_saver(repo):
    """The saver that sends each model to Hugging Face as it finishes (tools/autosave.py), in the background."""
    if saver_running():
        return ''
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    log = open(os.path.join(HERE, 'logs', 'save.log'), 'a')
    log.write('\n== %s: saving by itself to %s\n' % (time.strftime('%Y-%m-%d %H:%M'), repo))
    log.flush()
    subprocess.Popen([sys.executable, '-u', 'tools/autosave.py', '--repo', repo], cwd=HERE, stdout=log,
                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    return 'Saving by itself: each model goes to Hugging Face as it finishes.'


def stop_saver():
    st = saver_state()
    if st and alive(st.get('pid')):
        try:
            os.killpg(int(st['pid']), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    if st:
        st['state'] = 'off'
        try:
            with open(os.path.join(HERE, S.ROOT, 'save.json'), 'w') as f:
                json.dump(st, f)
        except OSError:
            pass


def guard_state():
    try:
        with open(os.path.join(HERE, S.ROOT, 'guard.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def start_guard(most, price, stop_pod=False, repo=None):
    """The spending guard (tools/guard.py): stops the training, saves it, and (if asked) stops the pod at `most` dollars."""
    if not most or not price:
        return ''
    st = guard_state()
    if st and st.get('state') == 'watching' and alive(st.get('pid')):
        return ''
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    log = open(os.path.join(HERE, LOGS + 'guard.log'), 'a')
    log.write('\n== %s: guarding $%.2f\n' % (time.strftime('%Y-%m-%d %H:%M'), most))
    log.flush()
    cmd = [sys.executable, '-u', 'tools/guard.py', '--most', str(most), '--price', str(price)] + (['--stop-pod'] if stop_pod else []) + \
        (['--repo', repo] if repo else [])
    subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    return 'It stops itself at $%.0f%s.' % (most, ', and stops the pod' if stop_pod else '')


def stop_all():
    for j in ORDER:
        if job_state(j)[0] in ('running', 'starting', 'ready'):
            stop(j)
    return 'Everything stopped. Start it again any time: training carries on from its last save.'


def start_over(base=None):
    """Stop the training, put what it made so far aside (out/old-TIME/), and start every model again."""
    for j in TRAINING:
        if job_state(j)[0] in ('running', 'starting'):
            stop(j)
    end = time.time() + 20
    while time.time() < end and any(job_state(j)[0] in ('running', 'starting') for j in TRAINING):
        time.sleep(0.5)
    old = os.path.join(HERE, lines.out(), 'old-' + time.strftime('%Y%m%d-%H%M%S'))
    moved = []
    for j in SAVED:
        src = os.path.join(HERE, lines.out(j))
        if os.path.exists(src):
            os.makedirs(old, exist_ok=True)
            shutil.move(src, os.path.join(old, j))
            moved.append(j)
        for ext in ('.json', '.pid'):
            try:
                os.remove(os.path.join(HERE, S.ROOT, j + ext))
            except OSError:
                pass
    said = ' '.join(start(j, base) for j in ORDER)
    if moved:
        said = 'Started over (the old run is in %s/%s: delete it to free the disk). ' % (lines.out(), os.path.basename(old)) + said
    return said


def quiet_hf():
    """Hugging Face's library, without its progress bars and messages (they'd draw over the studio)."""
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
    os.environ.setdefault('HF_HUB_VERBOSITY', 'error')
    import huggingface_hub
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
        huggingface_hub.utils.logging.set_verbosity_error()
    except Exception:
        pass
    return huggingface_hub


def hf_token():
    try:
        return quiet_hf().get_token()
    except Exception:
        return None


def keep_token(token):
    """Remember the token for next time, the way `hf auth login` does (but without printing anything)."""
    from huggingface_hub import constants
    path = constants.HF_TOKEN_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(token)
    os.chmod(path, 0o600)


def human(b):
    for unit in ('B', 'KB', 'MB', 'GB'):
        if b < 1024 or unit == 'GB':
            return ('%.1f %s' % (b, unit)) if unit == 'GB' else '%d %s' % (b, unit)
        b /= 1024


def hf_upload(ui, token, repo, new_token=False, only=None):
    """Every finished file to a private Hugging Face model repo, one at a time (skipping what's saved there already,
    unchanged), shown in the studio as it goes."""
    record = os.path.join(HERE, S.ROOT, 'uploaded.json')
    files = only if only is not None else [t for j in ORDER for t in files_of(j)]
    up = {'repo': repo, 'files': [{'loc': t[0], 'rem': t[1], 'to': t[2] if len(t) > 2 and t[2] else repo,
                                   'size': human(os.path.getsize(os.path.join(HERE, t[0]))), 'state': 'waiting'} for t in files],
          'started': time.time()}
    ui.upload = up
    try:
        hub = quiet_hf()
        api = hub.HfApi(token=token)
        me = api.whoami()['name']
        if new_token:
            keep_token(token)

        def full(r):
            return r if '/' in r else '%s/%s' % (me, r)
        up['repo'] = full(repo)
        for r in sorted({full(f['to']) for f in up['files']} | {full(repo)}):
            api.create_repo(r, private=True, exist_ok=True, repo_type='model')
        try:
            with open(record) as f:
                every = json.load(f)
        except (OSError, ValueError):
            every = {}
        for f in up['files']:
            path = os.path.join(HERE, f['loc'])
            mark = [os.path.getsize(path), int(os.path.getmtime(path))]
            key = f['to'].split('/')[-1]
            if every.get(key, {}).get(f['rem']) == mark:
                f['state'] = 'same'
                continue
            f['state'], f['t0'] = 'sending', time.time()
            api.upload_file(path_or_fileobj=path, path_in_repo=f['rem'], repo_id=full(f['to']),
                            commit_message='%s, from the training studio (%s)' % (f['rem'], LINE['name']))
            f['state'], f['secs'] = 'done', time.time() - f['t0']
            every.setdefault(key, {})[f['rem']] = mark
            with open(record, 'w') as fh:
                json.dump(every, fh)
        up['finished'] = True
        ui.say('✓ Saved to huggingface.co/%s (private).' % repo, GREEN, sticky=True)
    except Exception as e:                       # a wrong token, no network...: say so, plainly
        for f in up['files']:
            if f['state'] == 'sending':
                f['state'] = 'failed'
        text = (str(e).splitlines() or ['it stopped'])[0][:160]
        if '401' in text or '403' in text or 'Invalid' in text or 'token' in text.lower():
            text = 'Hugging Face said no to the token: it needs to be a "Write" token. Press u to try another.'
            if new_token is False:
                ui.forget_token = True
        up['error'] = '✗ Couldn\'t save: %s' % text
    finally:
        ui.busy = False


class UI:
    def __init__(self, price=None, base=None, repo=None):
        self.sel, self.view, self.ask, self.msg = 0, 'main', None, None
        self.price, self.base, self.busy = price, base, False
        self.repo = repo or LINE['hf']['files']
        self.menu, self.upload, self.forget_token = 0, None, False
        self.most, self.stop_pod = LINE.get('most'), False
        self.autosave = False
        self.term = sys.stdout
        self.gpu = Gpu()
        self.prev = []

    def say(self, text, color=INK, sticky=False):
        self.msg = (text, color, time.time() + (3600 if sticky else 0))

    def key(self, k):
        if self.ask:
            return self.typing(k)
        if self.view == 'menu':
            return self.menu_key(k)
        if self.view == 'help':
            self.view = 'main'
            return None
        job = ORDER[self.sel]
        if k in ('q', '\x03'):
            return 'quit'
        if k == 'm':
            self.view, self.menu = 'menu', 0
        elif k == '?':
            self.view = 'help'
        elif k in tuple(str(n) for n in range(1, len(ORDER) + 1)):
            self.sel = min(int(k), len(ORDER)) - 1
        elif k in ('\x1b[C', '\t'):
            self.sel = (self.sel + 1) % len(ORDER)
        elif k == '\x1b[D':
            self.sel = (self.sel - 1) % len(ORDER)
        elif k in ('s', '\r', '\n'):
            self.say((start(job, self.base) + ' ' + start_guard(self.most, self.price, self.stop_pod, self.repo)).strip(), GREEN)
        elif k == 'a':
            self.start_all()
        elif k == 'x':
            if job_state(job)[0] in ('running', 'starting', 'ready'):
                self.ask = {'prompt': 'Stop %s? It can carry on later from its last save. (y / n)' % JOBS[job]['name'], 'text': '', 'then': 'stop', 'job': job, 'yn': True}
        elif k == 'l':
            self.view = 'main' if self.view == 'log' else 'log'
        elif k == '\x1b' and self.view == 'log':
            self.view = 'main'
        elif k == 'u':
            self.save()

    def menu_key(self, k):
        items = menu_items(self)
        if k in ('\x1b', 'm', 'q'):
            self.view = 'main'
        elif k in ('\x1b[A', 'k'):
            self.menu = (self.menu - 1) % len(items)
        elif k in ('\x1b[B', 'j', '\t'):
            self.menu = (self.menu + 1) % len(items)
        elif k in ('\r', '\n', ' '):
            self.view = 'main'
            return self.choose(items[self.menu][0])
        return None

    def choose(self, what):
        job = ORDER[self.sel]
        if what == 'all':
            self.start_all()
        elif what == 'scratch':
            self.ask = {'prompt': 'Train everything again from the start? What\'s running stops, and what\'s been made moves to out/old-… (y / n)',
                        'text': '', 'then': 'scratch', 'yn': True}
        elif what == 'start1':
            self.say((start(job, self.base) + ' ' + start_guard(self.most, self.price, self.stop_pod, self.repo)).strip(), GREEN)
        elif what == 'stop1':
            self.ask = {'prompt': 'Stop %s? (y / n)' % JOBS[job]['name'], 'text': '', 'then': 'stop', 'job': job, 'yn': True}
        elif what == 'stopall':
            self.ask = {'prompt': 'Stop everything? Training carries on from its last save next time. (y / n)', 'text': '', 'then': 'stopall', 'yn': True}
        elif what == 'log':
            self.view = 'log'
        elif what == 'save':
            self.save()
        elif what == 'autosave':
            self.switch_autosave()
        elif what == 'price':
            self.ask = {'prompt': 'What the pod costs an hour, in dollars (RunPod shows it):', 'text': '', 'then': 'price'}
        elif what == 'base':
            self.base = None if self.base and '4B' in self.base else 'Qwen/Qwen3-4B'
            self.keep()
            self.say('Phaethon will start from %s.' % (self.base or 'Qwen/Qwen3-1.7B'), GREEN)
        elif what == 'repo':
            self.ask = {'prompt': 'The Hugging Face repo to save into (yours, private):', 'text': '', 'then': 'set_repo'}
        elif what == 'help':
            self.view = 'help'
        elif what == 'quit':
            return 'quit'
        return None

    def start_all(self):
        said = ' '.join(start(j, self.base) for j in ORDER)
        if self.autosave:
            said += ' ' + start_saver(self.repo)
        said += ' ' + start_guard(self.most, self.price, self.stop_pod, self.repo)
        self.say(said.strip(), GREEN)

    def switch_autosave(self):
        if self.autosave:
            self.autosave = False
            stop_saver()
            self.keep()
            return self.say('Saving by itself: off. Press u to save when you like.', AMBER)
        if hf_token():
            self.autosave = True
            self.keep()
            return self.say(start_saver(self.repo) or 'Saving by itself: on.', GREEN)
        self.ask = {'prompt': 'Paste a Hugging Face "Write" token (huggingface.co → Settings → Access Tokens):', 'text': '',
                    'then': 'token_auto', 'secret': True}

    def _token_then_autosave(self, token):
        try:
            quiet_hf().HfApi(token=token).whoami()
            keep_token(token)
        except Exception:
            return self.say('✗ Hugging Face said no to that token: it needs to be a "Write" token.', RED, sticky=True)
        self.autosave = True
        self.keep()
        self.say(start_saver(self.repo) or 'Saving by itself: on.', GREEN, sticky=True)

    def keep(self):
        """The settings, for next time."""
        try:
            os.makedirs(os.path.join(HERE, S.ROOT), exist_ok=True)
            with open(os.path.join(HERE, S.ROOT, 'studio.json'), 'w') as f:
                json.dump({'price': self.price, 'base': self.base, 'repo': self.repo, 'autosave': self.autosave, 'most': self.most,
                           'stop_pod': self.stop_pod, 'from': os.environ.get('HYPERION_FROM') or None}, f)
        except OSError:
            pass

    def save(self):
        if self.busy:
            return
        st = saver_state()
        if self.autosave and st and st.get('state') == 'saving' and alive(st.get('pid')):
            return self.say('It\'s saving by itself right now: wait for it to finish.', AMBER)
        if not any(files_of(j) for j in ORDER):
            return self.say('Nothing to save yet: the models appear as they finish.', AMBER)
        token = None if self.forget_token else hf_token()
        if token:
            self.go_save(token, False)
        else:
            self.ask = {'prompt': 'Paste a Hugging Face "Write" token (huggingface.co → Settings → Access Tokens):', 'text': '', 'then': 'token', 'secret': True}

    def go_save(self, token, new):
        self.busy, self.forget_token = True, False
        self.upload = None
        threading.Thread(target=hf_upload, args=(self, token, self.repo, new), daemon=True).start()

    def typing(self, k):
        a = self.ask
        if a.get('yn'):
            self.ask = None
            if k.lower() == 'y':
                if a['then'] == 'stop':
                    self.say(stop(a['job']), AMBER)
                elif a['then'] == 'stopall':
                    self.say(stop_all(), AMBER)
                elif a['then'] == 'scratch':
                    self.say(start_over(self.base) + (' ' + start_saver(self.repo) if self.autosave else ''), GREEN, sticky=True)
            return
        if k == '\x1b':
            self.ask = None
        elif k in ('\x7f', '\x08'):
            a['text'] = a['text'][:-1]
        elif k in ('\r', '\n'):
            self.ask = None
            if a['then'] == 'token':
                token = a['text'].strip()
                if token:
                    self.go_save(token, True)
            elif a['then'] == 'token_auto':
                token = a['text'].strip()
                if token:
                    self.say('Checking the token with Hugging Face…', SKY)
                    threading.Thread(target=self._token_then_autosave, args=(token,), daemon=True).start()
            elif a['then'] == 'price':
                try:
                    self.price = float(a['text'].strip().lstrip('$'))
                    self.keep()
                except ValueError:
                    self.say('That isn\'t a number: the price stays as it was.', AMBER)
            elif a['then'] == 'set_repo':
                if a['text'].strip():
                    self.repo = a['text'].strip()
                    self.keep()
        elif k.isprintable():
            a['text'] += k

    def paint(self):
        w, h = shutil.get_terminal_size((100, 32))
        lines = render(self, max(60, w), max(24, h)).ansi_lines()
        out = []
        for i, line in enumerate(lines):
            if i >= len(self.prev) or self.prev[i] != line:
                out.append('\x1b[%d;1H%s' % (i + 1, line))
        self.prev = lines
        self.term.write(''.join(out))
        self.term.flush()


def read_key(fd, wait):
    r, _, _ = select.select([fd], [], [], wait)
    if not r:
        return None
    data = os.read(fd, 64).decode('utf-8', 'replace')
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--price', type=float, help='what the pod costs an hour, in dollars (RunPod shows it)')
    ap.add_argument('--line', default=lines.current(), choices=sorted(lines.LINES), help='which line to train (primal, or nyx)')
    ap.add_argument('--base', help='Phaethon\'s base model (default: the line\'s, %s)' % LINE['phaethon']['base'])
    ap.add_argument('--autosave', action='store_true', help='save each model to Hugging Face by itself as it finishes '
                                                            '(run hf auth login first)')
    ap.add_argument('--most', type=float, help='the most this pod may cost, in dollars: then it stops the training, saves it, '
                                               'and (with --stop-pod) stops the pod (Aegis: %s)' % LINE.get('most', 'none'))
    ap.add_argument('--stop-pod', action='store_true', help='stop the pod by itself once everything is trained and saved '
                                                            '(or the money runs out), so it never sits there costing money')
    ap.add_argument('--from', dest='frm', choices=sorted(lines.LINES), help='start every model from that line\'s saved models '
                                                                          '(an Aether update: --from aether)')
    args = ap.parse_args(argv)
    os.chdir(HERE)
    if LINE.get('lts'):
        print('%s is %s %s kept exactly as it is: there\'s nothing to train. Tag it with: python3 tools/lts.py --line %s' % (
            LINE['name'], lines.LINES[LINE['lts']['of']]['name'], LINE['lts']['version'], LINE['lts']['of']))
        return 1
    keep = os.path.join(S.ROOT, 'studio.json')
    saved = {}
    try:
        saved = json.load(open(keep))
    except (OSError, ValueError):
        pass
    price = args.price if args.price is not None else saved.get('price')
    base = args.base or saved.get('base')
    frm = args.frm or saved.get('from')
    if frm:
        os.environ['HYPERION_FROM'] = frm                     # (every model this studio starts builds off that line)
    ui = UI(price, base, saved.get('repo'))
    ui.autosave = bool(args.autosave or saved.get('autosave'))
    ui.most = args.most if args.most is not None else saved.get('most', LINE.get('most'))
    ui.stop_pod = bool(args.stop_pod or saved.get('stop_pod'))
    if ui.most and not price:
        print('To stop at $%.0f, the studio needs the pod\'s price an hour: add --price (RunPod shows it on your pod).' % ui.most)
    if ui.most and price and any(job_state(j)[0] in ('running', 'starting') for j in TRAINING):
        start_guard(ui.most, price, ui.stop_pod, ui.repo)     # (training's already going: make sure the guard is too)
    if args.autosave and not hf_token():
        print('To save by itself, give this pod your Hugging Face token first: hf auth login')
        return 1
    if ui.autosave and any(job_state(j)[0] in ('running', 'starting') for j in TRAINING):
        start_saver(ui.repo)                     # (training's already going: make sure the saver is too)
    os.makedirs(S.ROOT, exist_ok=True)
    ui.keep()
    if not sys.stdin.isatty():
        c = render(ui, 110, 34)
        print('\n'.join(c.text_lines()))
        return
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    # The studio draws on the terminal through its own handle; anything else that prints (a library's progress
    # bar, a warning) goes to logs/studio.log instead of over the screen.
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    term = os.fdopen(os.dup(1), 'w', encoding='utf-8', errors='replace')
    saved_fds = (os.dup(1), os.dup(2))
    side = os.open(os.path.join(HERE, 'logs', 'studio.log'), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(side, 1)
    os.dup2(side, 2)
    ui.term = term
    term.write('\x1b[?1049h\x1b[?25l\x1b[2J')
    signal.signal(signal.SIGWINCH, lambda *a: setattr(ui, 'prev', []))
    try:
        tty.setcbreak(fd)
        while True:
            ui.paint()
            k = read_key(fd, 1.0)
            if k and ui.key(k) == 'quit':
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        term.write('\x1b[0m\x1b[2J\x1b[?25h\x1b[?1049l')
        term.flush()
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_fds[0], 1)
        os.dup2(saved_fds[1], 2)
    print('The studio is closed. Training carries on; open it again with: python3 studio.py')


if __name__ == '__main__':
    main()
