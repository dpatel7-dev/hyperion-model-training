"""Euclid's workspace: a folder where it writes OpenSCAD, renders it, measures it and checks it, and where every
step it takes is written down so you can see what it did.

A session folder looks like this:

    files/        the .scad files, as they are now
    versions/     every version of every file it wrote (001-stand.scad, 002-stand.scad, ...)
    renders/      what OpenSCAD made: STL models and PNG pictures, each named after the version it came from
    record.json   every step, in order: what it wrote, rendered, measured and checked, and what it said
    index.html    the same, as a page to open in a browser (euclid/report.py writes it after every step)

It's a safe box: file names are plain (no folders, no "..", only .scad), and a file may only include, use,
import or read other files from this workspace. OpenSCAD runs with this folder as its working folder, a time
limit, and a cap on how much it can print.
"""
import json
import os
import re
import shutil
import subprocess
import time

from . import stl

NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.scad$')
MOST_BYTES = 200_000            # the most a .scad file may be
RENDER_SECONDS = 180            # the most one render may take
VIEWS = {                        # OpenSCAD --camera rotations (degrees about x, y, z), looking at the middle
    'iso': (55, 0, 25), 'front': (90, 0, 0), 'right': (90, 0, 90), 'top': (0, 0, 0), 'back': (90, 0, 180),
}
# what a file may pull in from outside itself: only files in this workspace, by plain name
_PULLS = re.compile(r'''\b(include|use)\s*<\s*([^>]*)>|\b(import|surface)\s*\(\s*(?:file\s*=\s*)?["']([^"']*)["']''')


class Problem(Exception):
    """Something Euclid asked for that the workspace won't do (said so in words it can act on)."""


def openscad():
    """The OpenSCAD program: EUCLID_OPENSCAD, or openscad on the PATH (None if it isn't installed)."""
    exe = os.environ.get('EUCLID_OPENSCAD') or shutil.which('openscad') or shutil.which('openscad-nightly')
    return exe if exe and os.path.exists(exe) else None


class Workspace:
    def __init__(self, root, task=None):
        self.root = os.path.abspath(root)
        for d in ('files', 'versions', 'renders'):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)
        self.path = os.path.join(self.root, 'record.json')
        if os.path.exists(self.path):
            with open(self.path, encoding='utf-8') as f:
                self.record = json.load(f)
        else:
            self.record = {'task': task or '', 'started': time.time(), 'steps': [], 'versions': {}}
            self.save()
        self.on_step = None                  # called after each step (the report and the command line use it)

    # ── the record: every step, in order ──────────────────────────────────────────────────────────────────
    def step(self, kind, **detail):
        s = dict(detail, n=len(self.record['steps']) + 1, kind=kind, at=round(time.time() - self.record['started'], 2))
        self.record['steps'].append(s)
        self.save()
        if self.on_step:
            self.on_step(s)
        return s

    def save(self):
        tmp = self.path + '.%d.tmp' % os.getpid()
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.record, f, indent=1)
        os.replace(tmp, self.path)

    # ── files ─────────────────────────────────────────────────────────────────────────────────────────────
    def _file(self, name):
        if not isinstance(name, str) or not NAME.match(name):
            raise Problem('file names are plain, like stand.scad: letters, digits, - and _, ending in .scad (no folders)')
        return os.path.join(self.root, 'files', name)

    def files(self):
        return sorted(f for f in os.listdir(os.path.join(self.root, 'files')) if NAME.match(f))

    def read(self, name):
        p = self._file(name)
        if not os.path.exists(p):
            raise Problem('there\'s no %s yet. Files here: %s' % (name, ', '.join(self.files()) or 'none'))
        with open(p, encoding='utf-8') as f:
            return f.read()

    def check_source(self, text):
        """Problems with what a file pulls in from outside (an empty list if it's fine)."""
        bad = []
        for m in _PULLS.finditer(text):
            what = (m.group(2) if m.group(1) else m.group(4) or '').strip()
            word = m.group(1) or m.group(3)
            if word in ('include', 'use'):
                if not NAME.match(what):
                    bad.append('%s <%s>: only files in this workspace, by plain name (like %s <parts.scad>)' % (word, what, word))
            elif not re.match(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.(stl|svg|dxf|png|dat)$', what):
                bad.append('%s("%s"): only a file in this workspace, by plain name' % (word, what))
        return bad

    def write(self, name, text, why=''):
        p = self._file(name)
        if not isinstance(text, str):
            raise Problem('the file\'s text has to be a string')
        if len(text.encode('utf-8')) > MOST_BYTES:
            raise Problem('that file is too big (%d KB; the most is %d KB)' % (len(text.encode('utf-8')) // 1000, MOST_BYTES // 1000))
        bad = self.check_source(text)
        if bad:
            raise Problem('; '.join(bad))
        with open(p, 'w', encoding='utf-8') as f:
            f.write(text)
        v = self.record['versions'].get(name, 0) + 1
        self.record['versions'][name] = v
        kept = os.path.join(self.root, 'versions', '%03d-%s' % (v, name))
        shutil.copyfile(p, kept)
        lines = text.count('\n') + 1
        self.step('write', file=name, version=v, kept=os.path.relpath(kept, self.root), lines=lines, why=why)
        return 'Wrote %s (version %d, %d lines).' % (name, v, lines)

    def version(self, name):
        return self.record['versions'].get(name, 0)

    # ── OpenSCAD ──────────────────────────────────────────────────────────────────────────────────────────
    def _run(self, args, out):
        exe = openscad()
        if not exe:
            raise Problem('OpenSCAD isn\'t installed on this computer, so nothing can be rendered (install it from openscad.org, '
                          'or set EUCLID_OPENSCAD to where it is)')
        cmd = [exe] + args
        if out.endswith('.png') and not os.environ.get('DISPLAY') and shutil.which('xvfb-run'):
            cmd = ['xvfb-run', '-a'] + cmd       # (pictures need a screen; xvfb-run lends it one)
        try:
            p = subprocess.run(cmd, cwd=os.path.join(self.root, 'files'), capture_output=True, text=True, timeout=RENDER_SECONDS,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise Problem('OpenSCAD took longer than %d seconds: make it simpler (lower $fn, fewer minkowski() and hull() calls)'
                          % RENDER_SECONDS)
        said = (p.stderr or '')[-6000:]
        errors = [ln.strip() for ln in said.splitlines() if 'ERROR' in ln][:12]
        warnings = [ln.strip() for ln in said.splitlines() if 'WARNING' in ln][:12]
        made = os.path.exists(out) and os.path.getsize(out) > 0
        return made, errors, warnings, p.returncode

    def render(self, name, kind='stl', view='iso'):
        """Render a file: kind 'stl' (the model, measured) or 'png' (a picture from one view, or 'all' views)."""
        self._file(name)
        v = self.version(name)
        if not v:
            raise Problem('write %s first' % name)
        base = os.path.join(self.root, 'renders', '%s-v%d' % (name[:-5], v))
        src = os.path.join(self.root, 'files', name)
        if kind == 'stl':
            out = base + '.stl'
            made, errors, warnings, code = self._run(['-o', out, src], out)
            m = stl.measure_file(out) if made else None
            s = self.step('render', file=name, version=v, made='stl', ok=bool(made and not errors), out=os.path.relpath(out, self.root) if made else None,
                          errors=errors, warnings=warnings, measure=m)
            if not made or errors:
                return 'OpenSCAD couldn\'t make the model:\n' + '\n'.join(errors or ['(it made nothing; exit code %d)' % code])
            text = 'Rendered %s version %d: %s' % (name, v, stl.describe(m))
            return text + ('\nWarnings:\n' + '\n'.join(warnings) if warnings else '')
        if kind == 'png':
            views = list(VIEWS) if view == 'all' else [view]
            if any(w not in VIEWS for w in views):
                raise Problem('views: %s, or all' % ', '.join(VIEWS))
            made_any, said = [], []
            for w in views:
                out = '%s-%s.png' % (base, w)
                rx, ry, rz = VIEWS[w]
                made, errors, warnings, code = self._run(['-o', out, '--imgsize=900,700', '--viewall', '--autocenter', '--projection=p',
                                                          '--colorscheme=Tomorrow', '--camera=0,0,0,%d,%d,%d,0' % (rx, ry, rz), src], out)
                if made:
                    made_any.append(os.path.relpath(out, self.root))
                said += errors
            self.step('picture', file=name, version=v, views=views, images=made_any, errors=said)
            if not made_any:
                return 'OpenSCAD couldn\'t draw a picture:\n' + '\n'.join(said or ['(nothing was made)'])
            return 'Drew %s version %d from %s: %s' % (name, v, ', '.join(views), ', '.join(made_any))
        raise Problem('kind is stl or png')

    def last_measure(self, name):
        for s in reversed(self.record['steps']):
            if s['kind'] == 'render' and s.get('file') == name and s.get('version') == self.version(name) and s.get('measure'):
                return s['measure']
        return None

    def check(self, name, expect):
        """Does the current version do what was asked? expect: size [x, y, z] (mm; any order unless exact_axes),
        tolerance (mm, default 0.5), watertight (default true), pieces, on_bed (lowest point at z = 0), volume_min,
        volume_max (mm³). Renders it first if this version hasn't been."""
        m = self.last_measure(name)
        if m is None:
            self.render(name, 'stl')
            m = self.last_measure(name)
        if m is None:
            return self.step('check', file=name, version=self.version(name), passed=False, results=[['renders', False, 'it didn\'t render']])
        expect = dict(expect or {})
        tol = float(expect.get('tolerance', 0.5))
        results = []
        if 'size' in expect:
            want = [float(x) for x in expect['size']]
            got = m['size'] if expect.get('exact_axes') else sorted(m['size'])
            want_c = want if expect.get('exact_axes') else sorted(want)
            ok = all(abs(g - w) <= tol for g, w in zip(got, want_c))
            results.append(['size', ok, 'is %s mm, wanted %s (±%g)' % (' × '.join('%g' % x for x in m['size']), ' × '.join('%g' % x for x in want), tol)])
        if expect.get('watertight', True):
            results.append(['watertight', m['watertight'], 'closed, no holes' if m['watertight'] else '%d open edges, %d pinched' % (m['open_edges'], m['pinched_edges'])])
        if 'pieces' in expect:
            results.append(['pieces', m['pieces'] == int(expect['pieces']), '%d piece(s), wanted %d' % (m['pieces'], int(expect['pieces']))])
        if expect.get('on_bed'):
            results.append(['on_bed', abs(m['min'][2]) <= 0.01, 'lowest point at z = %g' % m['min'][2]])
        if 'volume_min' in expect:
            results.append(['volume_min', m['volume'] >= float(expect['volume_min']), '%g mm³, at least %g wanted' % (m['volume'], float(expect['volume_min']))])
        if 'volume_max' in expect:
            results.append(['volume_max', m['volume'] <= float(expect['volume_max']), '%g mm³, at most %g wanted' % (m['volume'], float(expect['volume_max']))])
        passed = all(r[1] for r in results)
        return self.step('check', file=name, version=self.version(name), passed=passed, results=results, expect=expect)
