#!/usr/bin/env python3
"""Hyperion's training studio: start, watch and save Kepler, Phaethon and Orion, all on one screen.

    python3 studio.py                  # open it
    python3 studio.py --price 2.19     # what the pod costs an hour, so it can show what you've spent so far

Keys:  ← →  choose    s  start (or carry on)    a  start all    x  stop    l  its log
       u  save the finished models to Hugging Face (private)    q  close the studio (training keeps going)

Training runs on its own, in the background: close the studio (or the browser) and it carries on; open the
studio again to see where it's got to. Logs are in logs/, the models in out/.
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
from common import status as S  # noqa: E402

# ── colours ────────────────────────────────────────────────────────────────────────────────────────
PAPER, CARD, INK, DIM, FAINT, TRACK = '#14151c', '#1d1f2a', '#ececf3', '#9497ab', '#5d6075', '#2c2f3d'
COPPER, AMBER, MINT, SKY, RED, GREEN = '#f08a3c', '#f2c14e', '#3fc9a0', '#4ab6f0', '#ff6b6b', '#4fd18b'
JOBS = {
    'kepler': {'name': 'Kepler', 'color': '#8c8cff', 'for': 'numbers you can trust, and a quant', 'log': 'logs/kepler.log',
               'files': [('out/kepler/kepler.hyp.npz', 'kepler/kepler.hyp.npz'),
                         ('out/kepler/trader-base.npz', 'kepler/trader-base.npz'),
                         ('out/kepler/trader-base-short.npz', 'kepler/trader-base-short.npz')]},
    'phaethon': {'name': 'Phaethon', 'color': '#f2709a', 'for': 'the one you talk to', 'log': 'logs/phaethon.log',
                 'files': [('out/phaethon/phaethon.hyp.npz', 'phaethon/phaethon.hyp.npz'), ('out/phaethon/tokenizer.json', 'phaethon/tokenizer.json'),
                           ('out/phaethon/verifier.npz', 'phaethon/verifier.npz'), ('out/phaethon/report.json', 'phaethon/report.json'),
                           ('out/phaethon/lora.pt', 'phaethon/lora.pt')]},
    'orion': {'name': 'Orion', 'color': '#5fd3c6', 'for': 'plans: deliveries, and crews\' jobs', 'log': 'logs/orion.log',
              'files': [('out/orion/orion.npz', 'orion/orion.npz'), ('out/orion/crew.npz', 'orion/crew.npz')]},
}
ORDER = ['kepler', 'phaethon', 'orion']
HINT = {'kepler': 'About 2-3 hours on this GPU, then a couple of minutes for its trading base.',
        'phaethon': 'About 4-5 hours, in five steps.',
        'orion': 'About an hour, on the CPU\'s cores: it can run alongside the other two.'}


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
        return 'done', st
    if st.get('state') == 'failed':                   # (a new run sets it back to running when it starts)
        return 'failed', st
    if running:
        return 'running', st
    return 'stopped', st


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
        'stopped': ('■ stopped', AMBER), 'failed': ('✗ stopped with an error', RED), 'done': ('✓ done', GREEN)}


def draw_card(c, x, y, w, h, job, state, st, selected):
    J = JOBS[job]
    color = J['color']
    text, fg = PILL[state]
    if state == 'running' and st.get('stage') and len(st.get('stages') or []) > 1:
        text = '● %s' % st['stage']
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
    if len(stages) > 1:                                    # a job's steps, as a row of dots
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
        for k, line in enumerate(textwrap.wrap(HINT[job], max(10, iw))[:3]):
            c.put(ix, yy + 3 + k, line, FAINT)
        return
    total, step = st.get('total'), st.get('step') or 0
    frac = (step / total) if total else (1.0 if state == 'done' else 0.0)
    if state == 'done':
        frac = 1.0
    label = '%s · %s of %s %s' % (st.get('stage') or '', num(step), num(total), st.get('unit') or '') if total else (st.get('stage') or '')
    c.put(ix, yy, label[:iw], INK, bold=True)
    yy += 1
    bar(c, ix, yy, iw - 6, frac, color)
    c.put(ix + iw - 5, yy, '%4d%%' % round(100 * frac), color, bold=True)
    yy += 2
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


def draw_main(c, ui):
    w, h = c.w, c.h
    # the header: a little chip, the name, and what this pod is up to
    c.put(2, 1, '▗▄▖', COPPER)
    c.put(2, 2, '▝▀▘', AMBER)
    xx = c.put(6, 1, 'hyperion', COPPER, bold=True)
    c.put(xx + 1, 1, '· model training studio', INK)
    c.put(6, 2, 'Kepler, Phaethon and Orion, trained the way the chip computes (int8)', DIM)
    g = ui.gpu.info
    starts = [st.get('started') for st in (S.read(j) for j in ORDER) if st and st.get('started')]
    right = []
    if g:
        right.append((g['name'].replace('NVIDIA ', ''), MINT))
    if starts:
        hours = (time.time() - min(starts)) / 3600
        right.append(('running %s' % nice_time(hours * 3600), INK))
        if ui.price:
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
    cols = len(ORDER) if w >= 40 * len(ORDER) else 2 if w >= 96 else 1
    rows = -(-len(ORDER) // cols)
    ch = 11 if h >= top + rows * 12 + 8 else max(6, (h - 10) // rows - 1)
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
    du = shutil.disk_usage('/workspace' if os.path.isdir('/workspace') else HERE)
    x = c.put(4, yy + 1, 'disk ', DIM)
    free_gb = du.free / 1e9
    x = c.put(x, yy + 1, '%.0f GB free' % free_gb, GREEN if free_gb > 10 else RED, bold=True)
    c.limit = w - 4
    c.put(x + 3, yy + 1, 'logs in logs/ · models in out/ · close the studio any time: training carries on', FAINT)
    c.limit = None
    y += 5
    # ready to save
    ready = [(loc, rem) for j in ORDER for loc, rem in JOBS[j]['files'] if os.path.exists(os.path.join(HERE, loc))]
    if y + 3 < h - 2:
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
    keys = [('←→', 'choose'), ('s', 'start'), ('a', 'start all'), ('x', 'stop'), ('l', 'log'), ('u', 'save to Hugging Face'), ('q', 'close')]
    x = 2
    for k, what in keys:
        if x + len(k) + len(what) + 4 > c.w:
            break
        x = c.put(x, y, ' %s ' % k, PAPER, COPPER if k in ('s', 'a') else SKY if k == 'u' else DIM, True)
        x = c.put(x + 1, y, what, INK) + 2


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
    return c


# ── doing things ───────────────────────────────────────────────────────────────────────────────────
def start(job, base=None):
    """Start (or carry on) a job in the background, on its own: closing the studio doesn't stop it."""
    state, _ = job_state(job)
    if state in ('running', 'starting'):
        return '%s is already going.' % JOBS[job]['name']
    if job == 'kepler':
        cmd = [sys.executable, '-u', 'train_kepler/all.py']
        again = os.path.exists(os.path.join(HERE, 'out/kepler/last.pt'))
    elif job == 'orion':
        cmd = [sys.executable, '-u', 'train_orion/all.py']
        again = os.path.exists(os.path.join(HERE, 'out/orion/orion.npz'))
    else:
        cmd = [sys.executable, '-u', 'train_phaethon/all.py'] + (['--base', base] if base else [])
        again = os.path.exists(os.path.join(HERE, 'out/phaethon/lora.pt'))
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
    try:
        pid = int(open(pidfile).read().strip())
        os.killpg(pid, signal.SIGTERM)
        return '%s stopped. Press s to carry on later.' % JOBS[job]['name']
    except (OSError, ValueError):
        return '%s isn\'t running.' % JOBS[job]['name']


def hf_upload(ui, token, repo):
    """Every finished file to a private Hugging Face model repo, one at a time, saying how it's going."""
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        if '/' not in repo:
            repo = '%s/%s' % (api.whoami()['name'], repo)
        api.create_repo(repo, private=True, exist_ok=True, repo_type='model')
        files = [(loc, rem) for j in ORDER for loc, rem in JOBS[j]['files'] if os.path.exists(os.path.join(HERE, loc))]
        for k, (loc, rem) in enumerate(files):
            ui.say('Saving %s (%d of %d) to %s…' % (rem, k + 1, len(files), repo), SKY, sticky=True)
            api.upload_file(path_or_fileobj=os.path.join(HERE, loc), path_in_repo=rem, repo_id=repo,
                            commit_message='%s, from the training studio' % rem)
        ui.say('✓ Saved %d files to huggingface.co/%s (private). You can terminate the pod now.' % (len(files), repo), GREEN, sticky=True)
    except Exception as e:                       # a wrong token, no network...: say so, plainly
        text = str(e).splitlines()[0][:160]
        if '401' in text or '403' in text:
            text = 'Hugging Face said no: the token needs to be a "Write" token.'
        ui.say('✗ Couldn\'t save: %s' % text, RED, sticky=True)
    finally:
        ui.busy = False


class UI:
    def __init__(self, price=None, base=None):
        self.sel, self.view, self.ask, self.msg = 0, 'main', None, None
        self.price, self.base, self.busy = price, base, False
        self.gpu = Gpu()
        self.prev = []

    def say(self, text, color=INK, sticky=False):
        self.msg = (text, color, time.time() + (3600 if sticky else 0))

    def key(self, k):
        if self.ask:
            return self.typing(k)
        job = ORDER[self.sel]
        if k in ('q', '\x03'):
            return 'quit'
        if k in ('1', '2', '3'):
            self.sel = min(int(k), len(ORDER)) - 1
        elif k in ('\x1b[C', '\t'):
            self.sel = (self.sel + 1) % len(ORDER)
        elif k == '\x1b[D':
            self.sel = (self.sel - 1) % len(ORDER)
        elif k in ('s', '\r', '\n'):
            self.say(start(job, self.base), GREEN)
        elif k == 'a':
            self.say(' '.join(start(j, self.base) for j in ORDER), GREEN)
        elif k == 'x':
            if job_state(job)[0] in ('running', 'starting'):
                self.ask = {'prompt': 'Stop %s? It can carry on later from its last save. (y / n)' % JOBS[job]['name'], 'text': '', 'then': 'stop', 'job': job, 'yn': True}
        elif k == 'l':
            self.view = 'main' if self.view == 'log' else 'log'
        elif k == '\x1b' and self.view == 'log':
            self.view = 'main'
        elif k == 'u':
            self.save()

    def save(self):
        if self.busy:
            return
        if not any(os.path.exists(os.path.join(HERE, loc)) for j in ORDER for loc, _ in JOBS[j]['files']):
            return self.say('Nothing to save yet: the models appear as they finish.', AMBER)
        token = None
        try:
            from huggingface_hub import get_token
            token = get_token()
        except Exception:
            pass
        if token:
            self.ask = {'prompt': 'Save to which Hugging Face repo? (Enter: hyperion-models, private)', 'text': '', 'then': 'repo', 'token': token}
        else:
            self.ask = {'prompt': 'Paste a Hugging Face "Write" token (huggingface.co → Settings → Access Tokens):', 'text': '', 'then': 'token', 'secret': True}

    def typing(self, k):
        a = self.ask
        if a.get('yn'):
            self.ask = None
            if k.lower() == 'y':
                self.say(stop(a['job']), AMBER)
            return
        if k == '\x1b':
            self.ask = None
        elif k in ('\x7f', '\x08'):
            a['text'] = a['text'][:-1]
        elif k in ('\r', '\n'):
            self.ask = None
            if a['then'] == 'token':
                token = a['text'].strip()
                try:
                    from huggingface_hub import login
                    login(token=token, add_to_git_credential=False)
                except Exception:
                    pass
                self.ask = {'prompt': 'Save to which Hugging Face repo? (Enter: hyperion-models, private)', 'text': '', 'then': 'repo', 'token': token}
            elif a['then'] == 'repo':
                self.busy = True
                threading.Thread(target=hf_upload, args=(self, a['token'], a['text'].strip() or 'hyperion-models'), daemon=True).start()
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
        sys.stdout.write(''.join(out))
        sys.stdout.flush()


def read_key(fd, wait):
    r, _, _ = select.select([fd], [], [], wait)
    if not r:
        return None
    data = os.read(fd, 64).decode('utf-8', 'replace')
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--price', type=float, help='what the pod costs an hour, in dollars (RunPod shows it)')
    ap.add_argument('--base', help='Phaethon\'s base model (default Qwen/Qwen3-1.7B; Qwen/Qwen3-4B for the bigger one)')
    args = ap.parse_args(argv)
    os.chdir(HERE)
    keep = os.path.join(S.ROOT, 'studio.json')
    saved = {}
    try:
        saved = json.load(open(keep))
    except (OSError, ValueError):
        pass
    price = args.price if args.price is not None else saved.get('price')
    base = args.base or saved.get('base')
    os.makedirs(S.ROOT, exist_ok=True)
    json.dump({'price': price, 'base': base}, open(keep, 'w'))
    if not sys.stdin.isatty():
        c = render(UI(price, base), 110, 34)
        print('\n'.join(c.text_lines()))
        return
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    ui = UI(price, base)
    sys.stdout.write('\x1b[?1049h\x1b[?25l\x1b[2J')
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
        sys.stdout.write('\x1b[0m\x1b[2J\x1b[?25h\x1b[?1049l')
        sys.stdout.flush()
    print('The studio is closed. Training carries on; open it again with: python3 studio.py')


if __name__ == '__main__':
    main()
