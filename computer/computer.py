"""A model's own computer: a private Linux home folder, a terminal, its files, and a web browser, the way Claude has a
computer to work in. Every step it takes is written down (record.json, next to its home folder, where the model
can't change it), so Helios can show the terminal, the files and the browser as they were at each step.

    from computer import Computer
    c = Computer('/tmp/phaethon-computer', model='phaethon')
    c.use('run', {'command': 'ls -la'})                     # the terminal, in its box
    c.use('open_page', {'url': 'https://example.org'})     # online only if it was made with internet=True

Its hands:
    run, list_files, read_file, search, write_file, edit_file    Phaethon Code's tools, in its home folder; commands
                                                                    run in Phaethon Code's box (sandbox.py)
    search_web, open_page, click, fill_form, back                   searching the web (web.py) and the browser (browser.py)
    kepler_*, orion_*, hermes_* ...                                 Hyperion's other models, through Phaethon's tools
    done                                                            it says it's finished, and what it did
"""
import json
import os
import time

from common.paths import repo
from computer import web
from computer.browser import Browser

S = {'type': 'string'}
I = {'type': 'integer'}
MOST_ANSWER = 4000             # characters of each step's answer kept in the record


def _fn(name, about, props, required=()):
    return {'type': 'function', 'function': {'name': name, 'description': about, 'parameters': {
        'type': 'object', 'properties': props, 'required': list(required)}}}


SEARCH = _fn('search_web', 'Search the web. You get the top results, each with its title, its address and a few '
             'words from it; open one with open_page to read it.', {'query': S}, ['query'])
BROWSER = [
    SEARCH,
    _fn('open_page', 'Open a web address in the browser. You get the page as text: its words, every link numbered, '
        'and its forms with their fields.', {'url': S}, ['url']),
    _fn('click', 'Click a link on the open page, by its number.', {'link': I}, ['link']),
    _fn('fill_form', 'Fill in a form on the open page and send it. fields: each field\'s name and what to put in it '
        '(for a choice, the option; for tick boxes, true or false, or a list of the values to tick). Fields you leave out '
        'keep what they had.', {'form': dict(I, description='which form (default 1)'),
                                'fields': {'type': 'object', 'description': 'name: value for each field to fill in'},
                                'button': dict(S, description='which button to press, if there are several')}, ['fields']),
    _fn('back', 'Go back to the page before.', {}),
]
WEB = BROWSER[:2]               # (searching and reading only: for a model without a computer)
DONE = _fn('done', 'Say you\'ve finished the task (or that it can\'t be done, and why). Then tell the person what you '
           'did in a sentence or two.', {'summary': dict(S, description='what you did, or why it can\'t be done')}, ['summary'])

KINDS = {'run': 'terminal', 'run_tests': 'terminal', 'list_files': 'files', 'read_file': 'files', 'search': 'files',
         'write_file': 'files', 'edit_file': 'files', 'search_web': 'browser', 'open_page': 'browser', 'click': 'browser', 'fill_form': 'browser',
         'back': 'browser', 'done': 'done'}


def _code():
    repo('code')
    from phaethon_code.sandbox import Sandbox
    from phaethon_code.tools import Workbench
    return Sandbox, Workbench


def _short(v, most=MOST_ANSWER):
    if isinstance(v, str) and len(v) > most:
        return v[:most] + '... (%d characters in all)' % len(v)
    if isinstance(v, dict):
        return {k: _short(x, most) for k, x in v.items()}
    if isinstance(v, list):
        return [_short(x, most) for x in v[:50]]
    return v


class Computer:
    def __init__(self, folder, model='phaethon', sandbox=None, sites=None, internet=False, use_family=True, box='auto',
                 allow_plain=False, search=None):
        """folder: where this computer lives (its home folder is folder/home). box: the sandbox (auto: the safest that
        works here). A computer never runs commands with no box unless allow_plain (tests, and a teacher's own pod)."""
        Sandbox, Workbench = _code()
        self.folder = os.path.realpath(folder)
        self.home = os.path.join(self.folder, 'home')
        os.makedirs(self.home, exist_ok=True)
        self.model = model
        self.sandbox = sandbox or Sandbox(box, ask=False)
        if self.sandbox.mode == 'plain' and not allow_plain:
            raise ValueError('no safe box works on this machine (bubblewrap, or running as root for a separate user): '
                             'a computer won\'t run commands unboxed')
        self.sandbox.give(self.home)
        self.bench = Workbench(self.home, self.sandbox, home=self.home, use_family=use_family)
        self.browser = Browser(sites, internet)
        self.search = search                                 # (a search engine: web.Practice or web.Tavily, or None)
        self.steps = []
        self.finished = None
        self.answer = None                                   # (its last words to the person, once it's done: agent.run)
        self.started = time.time()

    # ── what it can do ─────────────────────────────────────────────────────────────────────────────────────
    def specs(self, mode='computer'):
        """Its tools: all of them, or (mode 'web') only searching and reading."""
        return list(WEB) if mode == 'web' else self.bench.specs() + BROWSER + [DONE]

    def use(self, name, args):
        """Do one step. The answer is text: errors are answers too (the model reads them and tries again)."""
        t0 = time.time()
        args = args if isinstance(args, dict) else {'_unreadable': str(args)[:200]}
        results = None
        try:
            if name == 'search_web':
                if not self.search:
                    raise ValueError('searching isn\'t set up on this computer')
                q = str(args.get('query', '')).strip()
                if not q:
                    raise ValueError('query: what to search for')
                found = self.search.search(q, 5)
                out = web.show(q, found)
                results = [r.dump() for r in found]
            elif name == 'open_page':
                out = self.browser.open(args.get('url', ''))
            elif name == 'click':
                out = self.browser.click(args.get('link', 0))
            elif name == 'fill_form':
                out = self.browser.fill(args.get('form', 1), args.get('fields') or {}, args.get('button'))
            elif name == 'back':
                out = self.browser.back()
            elif name == 'done':
                self.finished = str(args.get('summary', '')).strip() or 'finished'
                out = 'Noted that you\'ve finished. Now tell the person what you did, in a sentence or two.'
            else:
                out = self.bench.run(name, args)
                if name in ('write_file', 'edit_file', 'run'):
                    self.sandbox.give(self.home)
        except (ValueError, TypeError, OSError) as e:
            out = 'error: %s' % e
        kind = KINDS.get(name, 'models')
        step = {'n': len(self.steps) + 1, 'tool': name, 'kind': kind, 'args': _short(args), 'answer': _short(out),
                'seconds': round(time.time() - t0, 2), 'at': round(t0 - self.started, 1)}
        if name == 'search_web':
            step['results'] = results or []
        elif kind == 'browser':
            step['page'] = self.browser.state()
        self.steps.append(step)
        return out

    # ── what Helios shows ──────────────────────────────────────────────────────────────────────────────────
    def files(self, most=400):
        """The home folder as a list of {path, size} (folders end in /)."""
        out = []
        for root, dirs, names in os.walk(self.home):
            dirs[:] = sorted(d for d in dirs if d not in ('.git', '__pycache__', 'node_modules', '.cache'))
            rel = os.path.relpath(root, self.home)
            for d in dirs:
                out.append({'path': os.path.normpath(os.path.join(rel, d)).replace(os.sep, '/') + '/', 'size': None})
            for n in sorted(names):
                p = os.path.join(root, n)
                try:
                    size = os.path.getsize(p)
                except OSError:
                    continue
                out.append({'path': os.path.normpath(os.path.join(rel, n)).replace(os.sep, '/'), 'size': size})
            if len(out) >= most:
                break
        return sorted(out[:most], key=lambda f: f['path'])

    def record(self):
        return {'kind': 'computer', 'model': self.model, 'box': self.sandbox.mode, 'online': self.browser.internet,
                'sites': sorted(self.browser.sites), 'steps': self.steps, 'files': self.files(),
                'page': self.browser.state(), 'done': self.finished}

    def save(self):
        """record.json (what Helios shows) and state.json (what it needs to carry on later), next to the home folder."""
        for name, what in (('state.json', {'steps': self.steps, 'done': self.finished, 'started': self.started,
                                           'browser': self.browser.dump()}), ('record.json', self.record())):
            path = os.path.join(self.folder, name)
            tmp = path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(what, f, ensure_ascii=False)
            os.chmod(tmp, 0o600)                             # (the box's own user can't read or change them)
            os.replace(tmp, path)
        return os.path.join(self.folder, 'record.json')

    def carry_on(self):
        """Pick up where this computer left off (its steps and its browser), if it was saved before. True if it was."""
        try:
            with open(os.path.join(self.folder, 'state.json'), encoding='utf-8') as f:
                st = json.load(f)
        except (OSError, ValueError):
            return False
        self.steps, self.finished = st.get('steps') or [], st.get('done')
        self.started = st.get('started') or self.started
        self.browser.restore(st.get('browser') or {})
        return True
