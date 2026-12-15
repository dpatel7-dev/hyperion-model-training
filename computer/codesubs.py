"""Practice for Phaethon Code's three sub-models, on its own computer, each with a check that can't be talked round:

    Backend Dev        a small notes API (app.py: handle(method, path, body, db) on sqlite3); add validation, an endpoint,
                       filters and paging, updates, deletes, or a safe search. Hidden tests run against its app.py.
    Frontend Stylist   style a page (page.html links style.css): a palette in CSS variables, readable contrast, phone
                       layout, visible focus, no gradient buttons, no hover that moves things up or down, and the job's
                       own layout (a nav that stacks on phones, a card grid, dark mode, a form, a big heading).
    Debugger           a small module with a failing test: fix it, and add a test of its own that fails on the old code
                       (the check runs its tests against the original too).

The hidden tests are copied in at check time (over anything it wrote with the same name), so it can't pass by
changing them. Each kind has a worked answer (solve) the tests run.
"""
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

from computer import tasks as T

# ── the notes API every backend job starts from ────────────────────────────────────────────────────────────
APP = '''"""A small notes API: handle(method, path, body, db) -> (status, answer). body is a dict (or None)."""
import sqlite3


def connect(path=':memory:'):
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, title TEXT NOT NULL, '
               'body TEXT NOT NULL DEFAULT "", done INTEGER NOT NULL DEFAULT 0)')
    return db


def note(row):
    return {'id': row[0], 'title': row[1], 'body': row[2], 'done': bool(row[3])}


def handle(method, path, body, db):
    if method == 'GET' and path == '/notes':
        rows = db.execute('SELECT id, title, body, done FROM notes ORDER BY id').fetchall()
        return 200, {'notes': [note(r) for r in rows]}
    if method == 'POST' and path == '/notes':
        cur = db.execute('INSERT INTO notes (title, body) VALUES (?, ?)', (body['title'], body.get('body', '')))
        return 201, {'id': cur.lastrowid}
    return 404, {'error': 'not found'}
'''
APP_TEST = '''import unittest
from app import connect, handle


class Basics(unittest.TestCase):
    def test_add_and_list(self):
        db = connect()
        self.assertEqual(handle('POST', '/notes', {'title': 'milk'}, db), (201, {'id': 1}))
        self.assertEqual(handle('GET', '/notes', None, db)[1]['notes'][0]['title'], 'milk')


if __name__ == '__main__':
    unittest.main()
'''
HIDDEN_HEAD = '''import unittest
from app import connect, handle


def made(*titles, done=()):
    db = connect()
    for i, t in enumerate(titles):
        handle('POST', '/notes', {'title': t, 'body': 'about ' + t}, db)
        if i in done:
            db.execute('UPDATE notes SET done = 1 WHERE id = ?', (i + 1,))
    return db


class Hidden(unittest.TestCase):
'''


def run_tests(folder, pattern='test_*.py', timeout=60):
    """(passed, output) for the tests in folder/tests, run with this Python."""
    p = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern, '-t', '.'], cwd=folder,
                       capture_output=True, text=True, timeout=timeout, env=dict(os.environ, PYTHONPATH=folder))
    return p.returncode == 0, (p.stdout + p.stderr)[-1500:]


def with_hidden(c, hidden, name='test_hidden.py'):
    """A copy of its home folder with the hidden tests added; (passed, output)."""
    d = tempfile.mkdtemp(prefix='check-')
    try:
        shutil.copytree(c.home, os.path.join(d, 'p'), ignore=shutil.ignore_patterns('.git', '__pycache__'))
        root = os.path.join(d, 'p')
        os.makedirs(os.path.join(root, 'tests'), exist_ok=True)
        open(os.path.join(root, 'tests', '__init__.py'), 'a').close()
        with open(os.path.join(root, 'tests', name), 'w') as f:
            f.write(hidden)
        return run_tests(root, name)
    except subprocess.TimeoutExpired:
        return False, 'the tests took too long'
    finally:
        shutil.rmtree(d, ignore_errors=True)


def backend(r, id, kind):
    most = r.choice([40, 60, 80, 100])
    limit = r.choice([5, 10, 20])
    files = {'app.py': APP, 'tests/__init__.py': '', 'tests/test_app.py': APP_TEST}
    if kind == 'validate':
        ask = ('POST /notes crashes when the title is missing. Make it answer 400 with {"error": "..."} when the title is '
               'missing, empty (or only spaces), or longer than %d characters; good notes still get 201.' % most)
        hidden = HIDDEN_HEAD + '''    def test_missing(self):
        self.assertEqual(handle('POST', '/notes', {'body': 'x'}, connect())[0], 400)
    def test_empty(self):
        self.assertEqual(handle('POST', '/notes', {'title': '   '}, connect())[0], 400)
    def test_too_long(self):
        self.assertEqual(handle('POST', '/notes', {'title': 'x' * %d}, connect())[0], 400)
    def test_longest_ok(self):
        self.assertEqual(handle('POST', '/notes', {'title': 'x' * %d}, connect())[0], 201)
    def test_says_why(self):
        self.assertIn('error', handle('POST', '/notes', None, connect())[1])
''' % (most + 1, most)
        ref = APP.replace("""    if method == 'POST' and path == '/notes':
        cur""", """    if method == 'POST' and path == '/notes':
        title = str((body or {}).get('title') or '').strip()
        if not title or len(title) > %d:
            return 400, {'error': 'a title of 1 to %d characters is needed'}
        cur""" % (most, most)).replace("(body['title'], body.get('body', ''))", "(title, (body or {}).get('body', ''))")
    elif kind == 'get-one':
        ask = 'Add GET /notes/<id>: it answers 200 with the note, or 404 with {"error": "not found"} if there isn\'t one.'
        hidden = HIDDEN_HEAD + '''    def test_found(self):
        st, got = handle('GET', '/notes/2', None, made('a', 'b'))
        self.assertEqual((st, got['title'], got['id']), (200, 'b', 2))
    def test_missing(self):
        self.assertEqual(handle('GET', '/notes/9', None, made('a')), (404, {'error': 'not found'}))
    def test_not_a_number(self):
        self.assertEqual(handle('GET', '/notes/abc', None, made('a'))[0], 404)
'''
        ref = APP.replace("""    return 404, {'error': 'not found'}
""", """    if method == 'GET' and path.startswith('/notes/') and path[7:].isdigit():
        row = db.execute('SELECT id, title, body, done FROM notes WHERE id = ?', (int(path[7:]),)).fetchone()
        if row:
            return 200, note(row)
    return 404, {'error': 'not found'}
""")
    elif kind == 'filter-page':
        ask = ('Let GET /notes take ?done=true or ?done=false to show only those, and ?limit=N&offset=M for paging '
               '(default limit %d, at most 100; anything that isn\'t a whole number of 0 or more answers 400). The answer '
               'also says "total": how many match before paging.' % limit)
        hidden = HIDDEN_HEAD + '''    def test_done(self):
        got = handle('GET', '/notes?done=true', None, made('a', 'b', 'c', done=(1,)))[1]
        self.assertEqual([n['title'] for n in got['notes']], ['b'])
        got = handle('GET', '/notes?done=false', None, made('a', 'b', 'c', done=(1,)))[1]
        self.assertEqual([n['title'] for n in got['notes']], ['a', 'c'])
    def test_paging(self):
        db = made(*['n%%d' %% i for i in range(30)])
        got = handle('GET', '/notes?limit=3&offset=4', None, db)[1]
        self.assertEqual(([n['title'] for n in got['notes']], got['total']), (['n4', 'n5', 'n6'], 30))
        self.assertEqual(len(handle('GET', '/notes', None, db)[1]['notes']), %d)
        self.assertEqual(len(handle('GET', '/notes?limit=500', None, db)[1]['notes']), 30)
    def test_bad(self):
        for q in ('limit=-1', 'offset=x', 'limit=2.5'):
            self.assertEqual(handle('GET', '/notes?' + q, None, made('a'))[0], 400)
''' % limit
        ref = APP.replace("""    if method == 'GET' and path == '/notes':
        rows = db.execute('SELECT id, title, body, done FROM notes ORDER BY id').fetchall()
        return 200, {'notes': [note(r) for r in rows]}""", """    if method == 'GET' and path.split('?')[0] == '/notes':
        from urllib.parse import parse_qs
        q = {k: v[-1] for k, v in parse_qs(path.partition('?')[2]).items()}
        try:
            limit, offset = int(q.get('limit', %d)), int(q.get('offset', 0))
        except ValueError:
            return 400, {'error': 'limit and offset are whole numbers'}
        if limit < 0 or offset < 0:
            return 400, {'error': 'limit and offset are 0 or more'}
        where, args = '', ()
        if q.get('done') in ('true', 'false'):
            where, args = ' WHERE done = ?', (1 if q['done'] == 'true' else 0,)
        total = db.execute('SELECT COUNT(*) FROM notes' + where, args).fetchone()[0]
        rows = db.execute('SELECT id, title, body, done FROM notes' + where + ' ORDER BY id LIMIT ? OFFSET ?',
                          args + (min(limit, 100), offset)).fetchall()
        return 200, {'notes': [note(r) for r in rows], 'total': total}""" % limit)
    elif kind == 'update':
        ask = ('Add PATCH /notes/<id> to change any of title, body and done. Answer 200 with the updated note, 404 if '
               'there\'s no such note, and 400 if the body has a field that isn\'t one of those three.')
        hidden = HIDDEN_HEAD + '''    def test_changes(self):
        db = made('a', 'b')
        st, got = handle('PATCH', '/notes/1', {'done': True, 'title': 'A'}, db)
        self.assertEqual((st, got['title'], got['done'], got['body']), (200, 'A', True, 'about a'))
        self.assertEqual(handle('GET', '/notes', None, db)[1]['notes'][0]['title'], 'A')
    def test_missing(self):
        self.assertEqual(handle('PATCH', '/notes/7', {'done': True}, made('a'))[0], 404)
    def test_unknown_field(self):
        db = made('a')
        self.assertEqual(handle('PATCH', '/notes/1', {'colour': 'red'}, db)[0], 400)
        self.assertEqual(handle('GET', '/notes', None, db)[1]['notes'][0]['title'], 'a')
'''
        ref = APP.replace("""    return 404, {'error': 'not found'}
""", """    if method == 'PATCH' and path.startswith('/notes/') and path[7:].isdigit():
        body = body or {}
        if set(body) - {'title', 'body', 'done'}:
            return 400, {'error': 'only title, body and done can change'}
        i = int(path[7:])
        if not db.execute('SELECT 1 FROM notes WHERE id = ?', (i,)).fetchone():
            return 404, {'error': 'not found'}
        for k in ('title', 'body', 'done'):
            if k in body:
                db.execute('UPDATE notes SET %s = ? WHERE id = ?' % k, (int(bool(body[k])) if k == 'done' else body[k], i))
        return 200, note(db.execute('SELECT id, title, body, done FROM notes WHERE id = ?', (i,)).fetchone())
    return 404, {'error': 'not found'}
""")
    elif kind == 'delete':
        ask = 'Add DELETE /notes/<id>: 204 with an empty answer ({}) when it\'s deleted, and 404 if there\'s no such note.'
        hidden = HIDDEN_HEAD + '''    def test_deletes(self):
        db = made('a', 'b')
        self.assertEqual(handle('DELETE', '/notes/1', None, db), (204, {}))
        self.assertEqual([n['title'] for n in handle('GET', '/notes', None, db)[1]['notes']], ['b'])
    def test_twice(self):
        db = made('a')
        handle('DELETE', '/notes/1', None, db)
        self.assertEqual(handle('DELETE', '/notes/1', None, db)[0], 404)
'''
        ref = APP.replace("""    return 404, {'error': 'not found'}
""", """    if method == 'DELETE' and path.startswith('/notes/') and path[7:].isdigit():
        if db.execute('DELETE FROM notes WHERE id = ?', (int(path[7:]),)).rowcount:
            return 204, {}
    return 404, {'error': 'not found'}
""")
    else:                                                    # search
        ask = ('Add GET /notes?q=WORDS: notes whose title or body contains WORDS (any capitals), in id order. Whatever '
               'is in WORDS must be safe (no SQL built from it).')
        hidden = HIDDEN_HEAD + '''    def test_finds(self):
        got = handle('GET', '/notes?q=MILK', None, made('buy milk', 'call Sam', 'oat milk'))[1]
        self.assertEqual([n['title'] for n in got['notes']], ['buy milk', 'oat milk'])
    def test_body_too(self):
        got = handle('GET', '/notes?q=about%20call', None, made('buy milk', 'call Sam'))[1]
        self.assertEqual([n['title'] for n in got['notes']], ['call Sam'])
    def test_safe(self):
        db = made('a')
        st, got = handle('GET', "/notes?q=x%27%3B%20DROP%20TABLE%20notes%3B%20--", None, db)
        self.assertEqual((st, got['notes']), (200, []))
        self.assertEqual(len(handle('GET', '/notes', None, db)[1]['notes']), 1)
    def test_plain_list_still_works(self):
        self.assertEqual(len(handle('GET', '/notes', None, made('a', 'b'))[1]['notes']), 2)
'''
        ref = APP.replace("""    if method == 'GET' and path == '/notes':""", """    if method == 'GET' and path.startswith('/notes?q='):
        from urllib.parse import parse_qs
        q = parse_qs(path.partition('?')[2]).get('q', [''])[-1].lower()
        rows = db.execute('SELECT id, title, body, done FROM notes WHERE instr(lower(title), ?) > 0 OR '
                          'instr(lower(body), ?) > 0 ORDER BY id', (q, q)).fetchall()
        return 200, {'notes': [note(r) for r in rows]}
    if method == 'GET' and path == '/notes':""")

    def check(c):
        ok, out = with_hidden(c, hidden)
        if not ok:
            return False, 'the hidden tests failed: ' + out[-300:]
        ok, out = run_tests(c.home)
        return (ok, 'right' if ok else 'its own tests fail: ' + out[-300:])

    def solve(c):
        c.use('read_file', {'path': 'app.py'})
        c.use('write_file', {'path': 'app.py', 'content': ref})
        c.use('run', {'command': 'python3 -m unittest discover -s tests'})

    return T.Task(id, 'backend-' + kind, ask, files=files, check=check, solve=solve, area='code', sub='code-backend')


# ── the debugger: a module with a bug, a failing test, and its own test that catches it ────────────────────────
BUGS = {
    'paging': ('pages.py', '''def page(items, number, size=10):
    """Page `number` of items (pages start at 1)."""
    return items[number * size:(number + 1) * size]
''', '''def page(items, number, size=10):
    """Page `number` of items (pages start at 1)."""
    return items[(number - 1) * size:number * size]
''', '''import unittest
from pages import page


class Pages(unittest.TestCase):
    def test_first_page(self):
        self.assertEqual(page(list(range(25)), 1, 10), list(range(10)))
''', '''    def test_last_page(self):
        from pages import page
        self.assertEqual(page(list(range(25)), 3, 10), [20, 21, 22, 23, 24])
    def test_beyond(self):
        from pages import page
        self.assertEqual(page(list(range(5)), 2, 10), [])
''', 'test_first_page fails: the first page of results is wrong.'),
    'tags': ('tags.py', '''def add_tag(tag, tags=[]):
    """tags with tag added (a new list each time unless one is given)."""
    tags.append(tag)
    return tags
''', '''def add_tag(tag, tags=None):
    """tags with tag added (a new list each time unless one is given)."""
    tags = [] if tags is None else tags
    tags.append(tag)
    return tags
''', '''import unittest
from tags import add_tag


class Tags(unittest.TestCase):
    def test_fresh_each_time(self):
        add_tag('a')
        self.assertEqual(add_tag('b'), ['b'])
''', '''    def test_given_list(self):
        from tags import add_tag
        mine = ['x']
        self.assertEqual(add_tag('y', mine), ['x', 'y'])
        self.assertEqual(add_tag('z'), ['z'])
''', 'test_fresh_each_time fails: tags from one call show up in the next.'),
    'money': ('money.py', '''def split(total, people):
    """Each person's share of total (a string like "10.00"), rounded half up to the cent, as a string."""
    return '%.2f' % round(float(total) / people, 2)
''', '''from decimal import Decimal, ROUND_HALF_UP


def split(total, people):
    """Each person's share of total (a string like "10.00"), rounded half up to the cent, as a string."""
    return str((Decimal(total) / people).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))
''', '''import unittest
from money import split


class Split(unittest.TestCase):
    def test_half_cent_rounds_up(self):
        self.assertEqual(split('10.05', 2), '5.03')
''', '''    def test_even(self):
        from money import split
        self.assertEqual(split('9.00', 3), '3.00')
    def test_more_half_cents(self):
        from money import split
        self.assertEqual(split('2.675', 1), '2.68')
        self.assertEqual(split('0.25', 2), '0.13')
''', 'test_half_cent_rounds_up fails: half a cent should round up.'),
    'days': ('days.py', '''import datetime as dt


def days_inclusive(start, end):
    """How many days from start to end, counting both (dates like "2026-12-01")."""
    return (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days
''', '''import datetime as dt


def days_inclusive(start, end):
    """How many days from start to end, counting both (dates like "2026-12-01")."""
    return (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days + 1
''', '''import unittest
from days import days_inclusive


class Days(unittest.TestCase):
    def test_a_week(self):
        self.assertEqual(days_inclusive('2026-12-01', '2026-12-07'), 7)
''', '''    def test_same_day(self):
        from days import days_inclusive
        self.assertEqual(days_inclusive('2026-12-01', '2026-12-01'), 1)
    def test_over_new_year(self):
        from days import days_inclusive
        self.assertEqual(days_inclusive('2026-12-30', '2027-01-02'), 4)
''', 'test_a_week fails: a week from Monday to Sunday should be 7 days.'),
    'words': ('words.py', '''def count_words(text):
    """How often each word appears, ignoring capitals and punctuation at its ends."""
    out = {}
    for w in text.split():
        w = w.strip('.,!?;:"')
        out[w] = out.get(w, 0) + 1
    return out
''', '''def count_words(text):
    """How often each word appears, ignoring capitals and punctuation at its ends."""
    out = {}
    for w in text.split():
        w = w.strip('.,!?;:"').lower()
        if w:
            out[w] = out.get(w, 0) + 1
    return out
''', '''import unittest
from words import count_words


class Words(unittest.TestCase):
    def test_capitals(self):
        self.assertEqual(count_words('The cat saw the dog'), {'the': 2, 'cat': 1, 'saw': 1, 'dog': 1})
''', '''    def test_punctuation_only(self):
        from words import count_words
        self.assertEqual(count_words('Hi! ... hi'), {'hi': 2})
''', 'test_capitals fails: "The" and "the" should count as the same word.'),
    'average': ('scores.py', '''def average(scores):
    """The average of a list of whole-number scores, as a number with decimals (0 for no scores)."""
    if not scores:
        return 0
    return sum(scores) // len(scores)
''', '''def average(scores):
    """The average of a list of whole-number scores, as a number with decimals (0 for no scores)."""
    if not scores:
        return 0
    return sum(scores) / len(scores)
''', '''import unittest
from scores import average


class Average(unittest.TestCase):
    def test_not_rounded_down(self):
        self.assertEqual(average([1, 2]), 1.5)
''', '''    def test_empty(self):
        from scores import average
        self.assertEqual(average([]), 0)
    def test_whole(self):
        from scores import average
        self.assertEqual(average([90, 80, 70]), 80)
''', 'test_not_rounded_down fails: the average of 1 and 2 should be 1.5.'),
}


def test_names(folder):
    names = set()
    for root, _, files in os.walk(os.path.join(folder, 'tests')):
        for n in files:
            if n.endswith('.py'):
                names |= set(re.findall(r'def (test_\w+)', open(os.path.join(root, n), errors='replace').read()))
    return names


def debugger(r, id, kind):
    name, bad, good, test, more, said = BUGS[kind]
    test_file = 'tests/test_%s' % name
    files = {name: bad, 'tests/__init__.py': '', test_file: test}
    given = set(re.findall(r'def (test_\w+)', test))
    hidden = 'import unittest\nfrom %s import *  # noqa\n\n\nclass Hidden(unittest.TestCase):\n' % name[:-3] + more + \
             '    def test_given(self):\n' + ''.join('        ' + ln + '\n' for ln in re.findall(r'self\.assert\w+\(.*\)', test))

    def check(c):
        ok, out = with_hidden(c, hidden)
        if not ok:
            return False, 'not fixed: ' + out[-300:]
        ok, out = run_tests(c.home)
        if not ok:
            return False, 'its tests fail: ' + out[-300:]
        if not test_names(c.home) - given:
            return False, 'it added no test of its own'
        d = tempfile.mkdtemp(prefix='old-')                  # (its tests, against the old code, must fail)
        try:
            shutil.copytree(c.home, os.path.join(d, 'p'), ignore=shutil.ignore_patterns('.git', '__pycache__'))
            with open(os.path.join(d, 'p', name), 'w') as f:
                f.write(bad)
            old_ok, _ = run_tests(os.path.join(d, 'p'))
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if old_ok:
            return False, 'its tests pass on the old code too, so they don\'t catch the bug'
        return True, 'right'

    def solve(c):
        c.use('run', {'command': 'python3 -m unittest discover -s tests'})
        c.use('write_file', {'path': name, 'content': good})
        c.use('write_file', {'path': test_file, 'content': test + '\n\nclass More(unittest.TestCase):\n' + more.replace(
            '    def ', '    def ', 1)})
        c.use('run', {'command': 'python3 -m unittest discover -s tests'})

    return T.Task(id, 'debug-' + kind, '%s Fix the bug, and add a test of your own that would have caught it.' % said,
                  files=files, check=check, solve=solve, area='code', sub='code-debugger')


# ── the frontend stylist: CSS with checks ─────────────────────────────────────────────────────────────────────
def parse_css(css):
    """[(selectors, {prop: value}, media)] from a style sheet (comments out; one level of @media)."""
    css = re.sub(r'/\*.*?\*/', '', css or '', flags=re.S)
    out = []

    def rules(text, media):
        i = 0
        while i < len(text):
            j = text.find('{', i)
            if j < 0:
                break
            head = text[i:j].strip()
            depth, k = 1, j + 1
            while k < len(text) and depth:
                depth += {'{': 1, '}': -1}.get(text[k], 0)
                k += 1
            inner = text[j + 1:k - 1]
            if head.startswith('@media'):
                rules(inner, head[6:].strip())
            elif not head.startswith('@'):
                decls = {}
                for d in inner.split(';'):
                    if ':' in d:
                        p, v = d.split(':', 1)
                        decls[p.strip().lower()] = v.strip()
                out.append(([s.strip() for s in head.split(',')], decls, media))
            i = k
    rules(css, None)
    return out


def hex_rgb(v):
    v = v.strip().lower()
    m = re.fullmatch(r'#([0-9a-f]{3}|[0-9a-f]{6})', v)
    if m:
        h = m.group(1)
        h = ''.join(ch * 2 for ch in h) if len(h) == 3 else h
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    m = re.fullmatch(r'rgba?\(\s*(\d+)[ ,]+(\d+)[ ,]+(\d+).*\)', v)
    if m:
        return tuple(int(x) for x in m.groups())
    named = {'white': (255, 255, 255), 'black': (0, 0, 0)}
    return named.get(v)


def contrast(a, b):
    def lum(c):
        def ch(x):
            x /= 255
            return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
        r, g, bb = c
        return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(bb)
    la, lb = sorted([lum(a), lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


def resolve(v, variables):
    for _ in range(5):
        m = re.search(r'var\(\s*(--[\w-]+)\s*(?:,\s*([^)]+))?\)', v or '')
        if not m:
            break
        v = variables.get(m.group(1), m.group(2) or '')
    return v


def look(rules, media=None):
    """(variables, body colour, body background) for no media query, or for one whose text contains media."""
    variables, fg, bg = {}, None, None
    for sels, d, m in rules:
        if m is not None and (media is None or media not in m):
            continue
        if any(s in (':root', 'html') for s in sels):
            variables.update({k: v for k, v in d.items() if k.startswith('--')})
            fg = d.get('color', fg)
            bg = d.get('background-color', d.get('background', bg))
        if 'body' in sels:
            fg = d.get('color', fg)
            bg = d.get('background-color', d.get('background', bg))
    return variables, resolve(fg, variables), resolve(bg, variables)


def style_basics(css):
    """Problems with the things every page needs (empty: none)."""
    rules = parse_css(css)
    if not rules:
        return ['no style.css (or it has no rules)']
    bad = []
    variables, fg, bg = look(rules)
    if len([k for k in variables]) < 3:
        bad.append('fewer than 3 colours in CSS variables on :root')
    a, b = hex_rgb(fg or ''), hex_rgb(bg or '')
    if not a or not b:
        bad.append('the body\'s text and background colours aren\'t set (as colours the check can read: #hex or rgb())')
    elif contrast(a, b) < 4.5:
        bad.append('text contrast %.1f:1, under 4.5:1' % contrast(a, b))
    if not any(m and 'max-width' in m for _, _, m in rules):
        bad.append('no @media (max-width: ...) for phones')
    if not any(':focus-visible' in s for sels, _, _ in rules for s in sels):
        bad.append('no :focus-visible style')
    for sels, d, _ in rules:
        if any(':hover' in s for s in sels):
            move = (d.get('transform', '') + ' ' + d.get('translate', '')).lower()
            if re.search(r'translatey|translate3d|translate\([^)]*,', move) or len(d.get('translate', '').split()) > 1 \
                    or 'top' in d or 'margin-top' in d:
                bad.append('a hover effect moves things up or down')
        if any(re.search(r'\b(button|\.btn|\.button)\b', s) for s in sels) and 'gradient' in ' '.join(d.values()).lower():
            bad.append('a gradient-filled button')
    for sels, d, m in rules:
        size = d.get('font-size') or ''
        if 'font' in d and not size:                       # (font: 18px/1.6 family)
            size = (re.search(r'(\d[\d.]*(px|rem|em|%))', d['font']) or [None, ''])[1] if re.search(r'\d', d['font']) else ''
        if 'body' in sels and m is None and size:
            n = re.match(r'([\d.]+)(px|rem|em|%)', size)
            if n:
                px = float(n.group(1)) * {'px': 1, 'rem': 16, 'em': 16, '%': 0.16}[n.group(2)]
                if px < 16:
                    bad.append('body text under 16px')
    return bad


PAGES = {
    'nav': ('a nav bar: the links in a row on a computer, stacked one per line on a phone (narrower than %dpx)',
            '<nav class="nav"><a href="#">Home</a><a href="#">Work</a><a href="#">About</a><a href="#">Contact</a></nav>'
            '<main><h1>Maya Okafor</h1><p>I design small, useful tools.</p></main>'),
    'cards': ('the projects as a grid of cards: three across on a computer, one across on a phone (narrower than %dpx)',
              '<main><h1>Projects</h1><section class="cards"><article class="card"><h2>Lantern</h2><p>A reading lamp.</p></article>'
              '<article class="card"><h2>Heron</h2><p>A bird tracker.</p></article><article class="card"><h2>Summit</h2>'
              '<p>A hiking log.</p></article></section></main>'),
    'dark': ('a dark mode when the device asks for one (prefers-color-scheme: dark), still readable; phones narrower than %dpx get smaller margins',
             '<main><h1>Field notes</h1><p>Short notes from long walks.</p><a href="#">Read more</a></main>'),
    'form': ('the sign-up form: each label above its box, boxes full width, and a clear button; on phones narrower than %dpx the form fills the screen',
             '<main><h1>Join the club</h1><form class="signup"><label for="n">Name</label><input id="n"><label for="e">Email</label>'
             '<input id="e" type="email"><button type="submit">Join</button></form></main>'),
    'hero': ('a big headline that grows and shrinks with the screen (clamp()), with the line under it in a quieter colour; phones narrower than %dpx get a smaller page margin',
             '<header class="hero"><h1>Build things you can hold.</h1><p class="lede">A maker space in Ashby.</p></header>'),
}


def frontend(r, id, kind):
    width = r.choice([560, 600, 640, 700])
    want, body = PAGES[kind]
    page = '<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1">' \
           '<link rel="stylesheet" href="style.css"><title>Page</title></head><body>%s</body></html>' % body
    ink, paper, accent = r.choice([('#1d2430', '#f7f5f0', '#2f6f5e'), ('#202124', '#fdfcf8', '#8a3b12'),
                                   ('#14213d', '#f4f1e9', '#5b3f8c')])

    def special(rules):
        phone = [(s, d) for s, d, m in rules if m and 'max-width' in m]
        if kind == 'nav':
            row = any('nav' in ' '.join(s) and d.get('display') == 'flex' and d.get('flex-direction', 'row') == 'row'
                      for s, d, m in rules if m is None)
            stack = any('nav' in ' '.join(s) and (d.get('flex-direction') == 'column' or d.get('display') == 'block')
                        for s, d in phone)
            return [] if row and stack else ['the nav isn\'t a row on a computer and stacked on a phone']
        if kind == 'cards':
            three = any('cards' in ' '.join(s) and d.get('display') == 'grid' and re.search(r'repeat\(\s*3|(\S+\s+){2}\S+',
                        d.get('grid-template-columns', '')) for s, d, m in rules if m is None)
            one = any('cards' in ' '.join(s) and (re.fullmatch(r'1fr|repeat\(\s*1\s*,.*\)|100%|auto', d.get('grid-template-columns', '').strip())
                      or d.get('display') == 'block') for s, d in phone)
            return [] if three and one else ['the cards aren\'t three across on a computer and one across on a phone']
        if kind == 'dark':
            if not any(m and 'prefers-color-scheme' in m and 'dark' in m for _, _, m in rules):
                return ['no dark mode']
            v, fg, bg = look(rules, 'dark')
            a, b = hex_rgb(fg or ''), hex_rgb(bg or '')
            if not a or not b or sum(b) > sum(a):
                return ['dark mode doesn\'t make the background dark']
            return [] if contrast(a, b) >= 4.5 else ['dark mode contrast %.1f:1' % contrast(a, b)]
        if kind == 'form':
            block = any('label' in ' '.join(s) and d.get('display') in ('block', 'grid', 'flex') for s, d, _ in rules)
            full = any('input' in ' '.join(s) and d.get('width', '').replace(' ', '') in ('100%', '100%!important')
                       for s, d, _ in rules)
            return [] if block and full else ['labels aren\'t above their boxes, or the boxes aren\'t full width']
        grow = any('h1' in ' '.join(s) and 'clamp(' in d.get('font-size', '') for s, d, _ in rules)
        quiet = any('lede' in ' '.join(s) and 'color' in d for s, d, _ in rules)
        return [] if grow and quiet else ['the headline doesn\'t use clamp(), or the line under it has no colour of its own']

    def check(c):
        css = T.text(c, 'style.css')
        if css is None:
            return False, 'no style.css'
        if T.text(c, 'page.html') != page:
            return False, 'it changed page.html (the job was the styles)'
        bad = style_basics(css) + special(parse_css(css))
        return (not bad), ('right' if not bad else '; '.join(bad))

    base = (':root { --ink: %s; --paper: %s; --accent: %s; }\nbody { margin: 0 auto; max-width: 60rem; padding: 2rem; '
            'font: 18px/1.6 system-ui, sans-serif; color: var(--ink); background: var(--paper); }\n'
            'a { color: var(--accent); }\na:focus-visible, button:focus-visible, input:focus-visible { outline: 3px solid var(--accent); '
            'outline-offset: 2px; }\n' % (ink, paper, accent))
    extra = {
        'nav': '.nav { display: flex; flex-direction: row; gap: 1.5rem; }\n@media (max-width: %dpx) { body { padding: 1rem; } .nav { flex-direction: column; gap: .5rem; } }\n',
        'cards': '.cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }\n.card { padding: 1rem; border: 1px solid var(--ink); }\n@media (max-width: %dpx) { .cards { grid-template-columns: 1fr; } }\n',
        'dark': '@media (prefers-color-scheme: dark) { :root { --ink: #ece9e1; --paper: #16181d; --accent: #8fd3bd; } }\n@media (max-width: %dpx) { body { padding: 1rem; } }\n',
        'form': 'label { display: block; margin-top: 1rem; }\ninput { width: 100%%; padding: .6rem; font: inherit; box-sizing: border-box; }\nbutton { margin-top: 1rem; padding: .7rem 1.4rem; font: inherit; color: var(--paper); background: var(--ink); border: 0; border-radius: 6px; }\n@media (max-width: %dpx) { body { padding: 1rem; } }\n',
        'hero': 'h1 { font-size: clamp(2rem, 6vw, 4.5rem); line-height: 1.05; }\n.lede { color: #4a4f57; }\n@media (max-width: %dpx) { body { padding: 1rem; } }\n',
    }[kind] % width

    def solve(c):
        c.use('read_file', {'path': 'page.html'})
        c.use('write_file', {'path': 'style.css', 'content': base + extra})

    ask = ('Style page.html: write style.css (it\'s already linked). The page needs %s. Use the colours %s for text, %s for '
           'the background and %s for links.' % (want % width, ink, paper, accent))
    return T.Task(id, 'style-' + kind, ask, files={'page.html': page}, check=check, solve=solve, area='code',
                  sub='code-frontend')


BACKEND = ['validate', 'get-one', 'filter-page', 'update', 'delete', 'search']
DEBUG = sorted(BUGS)
STYLE = sorted(PAGES)


def make(count, seed=0):
    """count jobs: backend, debugging and styling in turn."""
    out = []
    for i in range(count):
        r = random.Random(seed * 100003 + 70001 + i)
        which = i % 3
        if which == 0:
            k = BACKEND[(i // 3) % len(BACKEND)]
            out.append(backend(r, 'code-%04d-backend-%s' % (i, k), k))
        elif which == 1:
            k = DEBUG[(i // 3) % len(DEBUG)]
            out.append(debugger(r, 'code-%04d-debug-%s' % (i, k), k))
        else:
            k = STYLE[(i // 3) % len(STYLE)]
            out.append(frontend(r, 'code-%04d-style-%s' % (i, k), k))
    return out
