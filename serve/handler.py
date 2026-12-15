"""Hyperion's models on RunPod's API (a Serverless endpoint): Kepler, Hermes and Orion of every line (Primal and
Nyx), and the sim. Phaethon and Phaethon Code are big language models: they get vLLM endpoints of their own
(serve/README.md says how), and this one doesn't need a GPU.

Send it a job (POST https://api.runpod.ai/v2/ENDPOINT/runsync, with your RunPod API key):

    {"input": {"do": "list"}}                                                   what's here, and the situations
    {"input": {"do": "sim", "situation": "storm", "line": "nyx", "seed": 1}}    every model in a situation
    {"input": {"do": "hermes", "line": "nyx", "skill": "home", "like": {"mean_out": -5}, "seed": 3}}
    {"input": {"do": "decide", "line": "nyx", "skill": "battery", "observe": [[...12 numbers...]]}}
                                                                                Hermes's next move, for a real thing
    {"input": {"do": "hermes", "line": "nyx", "skill": "ev", "fleet": 40}}     a fleet's night (Nyx): the totals
    {"input": {"do": "plan", "line": "nyx", "jobs": "job,minutes,priority\\n...", "people": "name,start,end\\n..."}}
    {"input": {"do": "replan", "line": "nyx", "jobs": "...", "people": "...", "at": "11:00",
               "late": {"Fix the boiler": 40}, "add": "job,minutes,priority\\n..."}}     the day changed: the rest of it (Nyx)
    {"input": {"do": "trade", "line": "nyx", "prices": "date,close\\n...", "short": false}}
    {"input": {"do": "portfolio", "line": "nyx", "prices": ["date,close\\n...", "..."], "names": ["fund A", "fund B"]}}
    {"input": {"do": "ask", "line": "nyx", "question": "Dinner was $84.50 plus 18%, split 3 ways?", "table": "csv..."}}
    {"input": {"do": "batch", "jobs": [{"do": "decide", ...}, {"do": "plan", ...}]}}   up to 50 at once, answered in order
    {"input": {"do": "tools", "line": "nyx"}}                                   Phaethon's system message and tools
    {"input": {"do": "tool", "line": "nyx", "name": "plan_jobs", "args": {"jobs": "jobs.csv", "people": "people.csv"},
               "files": {"jobs.csv": "job,minutes\\n...", "people.csv": "..."}}}     run one of Phaethon's tools, with your files
                                                                                (Helios does this for Phaethon-Nyx's tool calls)
    {"input": {"do": "web", "name": "search_web", "args": {"query": "..."}}}    search the web (with TAVILY_API_KEY set), or
    {"input": {"do": "web", "name": "open_page", "args": {"url": "..."}}}       read a page: for a model without its computer

Everyone gets the same models and the same limits: a person with one car and a company with a fleet. The limits
(MOST) are sized for a company: 1,000 jobs and 150 people in a plan, 100,000 rows to decide at once (one per car,
room or robot), 5,000 in a fleet, 20 markets in a portfolio.

Its trained files come from your private Hugging Face repos, with the HF_TOKEN you give the endpoint (a "Read"
token): hyperion-models (Primal) and hyperion-nyx (Nyx), under HF_USER (dpateldev7).

The Aegis endpoint is this same image with HYPERION_AEGIS=1 (only the website's Aegis gateway calls it, with your
key). Only there does the line "aegis" exist, with three more things to do:
    {"input": {"do": "solve", "line": "aegis", "stops": [[x, y], ...], "kind": "cvrp", "demand": [...], "capacity": 30}}
                                                                    Orion-Aegis's route solver (or "map": an Orion map)
    {"input": {"do": "quant", "line": "aegis", "prices": {"fund A": "date,close\\n...", ...}}}   Kepler-Aegis's shares
    {"input": {"do": "candidates"}}                                 new versions waiting for the owner (the admin page asks)
and "version" (on any Aegis request) uses an approved version's files instead of the first ones.
"""
import json
import os
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
import peachytime  # noqa: E402

HF_USER = os.environ.get('HF_USER', 'dpateldev7')
# where the trained files are kept: a network volume if the endpoint has one (a new worker doesn't fetch them again)
KEEP = os.environ.get('HYPERION_FILES') or peachytime.keep_dir(name='hyperion') or os.path.join(tempfile.gettempdir(), 'hyperion')
WANT = ['kepler/*.npz', 'hermes/hermes-*.npz', 'orion/*.npz', 'kepler/quant.pt', 'orion/solver.pt']
AEGIS = os.environ.get('HYPERION_AEGIS') == '1'          # the Aegis endpoint (hidden): only there is the aegis line served
SERVES = [lid for lid, L in lines.LINES.items() if AEGIS or not L.get('hidden')]
VERSION = __import__('re').compile(r'[a-z0-9][a-z0-9.-]{2,60}')
MOST = {'jobs': 1000, 'people': 150, 'days': 20000, 'rows': 250000, 'observe': 100000, 'fleet': 5000, 'markets': 20, 'batch': 50,
        'files': 20, 'file_bytes': 8 * 1024 * 1024}
_models, _lock = {}, threading.RLock()
_serial = threading.RLock()          # (a batch runs its requests through handle() too)
PEACH = peachytime.Peach('Hyperion\'s models')
HOLDS = peachytime.Holds()


def files(line, fetch=None, version=None):
    """This line's trained files (Kepler, Hermes, Orion), downloaded once from Hugging Face and kept. version: an
    approved new version (Aegis), from its own branch of the repo. A long-term line (Aether-LTS) always gets the
    files its release was tagged with, whatever its line has learned since."""
    where = os.path.join(KEEP, line + ('@' + version if version else ''))
    if os.path.isdir(where):
        with os.scandir(where) as it:
            if any(it):
                return where
    repo = '%s/%s' % (HF_USER, lines.get(line)['hf']['files'])
    if fetch is None:
        from huggingface_hub import snapshot_download as fetch
    t0 = time.time()
    rev = version or lines.get(line).get('revision')
    extra = {'revision': rev} if rev else {}
    fetch(repo_id=repo, local_dir=where, allow_patterns=WANT, token=os.environ.get('HF_TOKEN') or None, **extra)
    print('%s: got %s in %.0f s' % (line, repo, time.time() - t0), flush=True)
    return where


def models(line, version=None):
    from simulator.models import Models
    if line not in SERVES:
        raise ValueError('There\'s no line called "%s" (the lines: %s).' % (line, ', '.join(SERVES)))
    if version is not None and (not AEGIS or not VERSION.fullmatch(str(version))):
        raise ValueError('version: only on Aegis, and like phaethon-aegis-v2.')
    key = line + ('@' + version if version else '')
    with _lock:
        if key not in _models:
            _models[key] = Models(files(line, version=version), line)
        return _models[key]


_extra = {}


def extra(line, version, what):
    """Aegis's GPU models, for answering (on this endpoint's CPU, or its GPU if it has one): the solver or the quant."""
    key = (line, version, what)
    with _lock:
        if key not in _extra:
            import torch
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            where = files(line, version=version)
            if what == 'solver':
                from train_aegis import orion_solver as mod
                path = os.path.join(where, 'orion', 'solver.pt')
            else:
                from train_aegis import kepler_quant as mod
                path = os.path.join(where, 'kepler', 'quant.pt')
            if not os.path.exists(path):
                raise LookupError('%s isn\'t trained yet.' % ('Orion-Aegis\'s solver' if what == 'solver' else 'Kepler-Aegis\'s quant'))
            _extra[key] = (mod, mod.load(path, dev)[0], dev)
        return _extra[key]


def candidates():
    """New versions waiting for the owner's approval (train_aegis/improve.py propose lists them)."""
    from huggingface_hub import hf_hub_download
    repo = '%s/%s' % (HF_USER, lines.LINES['aegis']['hf']['files'])
    try:
        path = hf_hub_download(repo, 'candidates.json', token=os.environ.get('HF_TOKEN') or None, force_download=True,
                               local_dir=os.path.join(KEEP, 'candidates'))
    except Exception as e:
        if 'EntryNotFound' in type(e).__name__ or '404' in str(e):
            return []
        raise LookupError('couldn\'t read %s/candidates.json: %s' % (repo, str(e)[:200]))
    with open(path, encoding='utf-8') as f:
        got = json.load(f)
    return [c for c in got if isinstance(c, dict) and VERSION.fullmatch(str(c.get('version', '')))]


def _csv(text, most, what):
    text = str(text or '')
    if text.count('\n') > most + 1:
        raise ValueError('At most %d %s.' % (most, what))
    return text


def _solve(a, line, version):
    """Orion-Aegis's route solver, on a day given as stops (or an Orion map's fields)."""
    if line != 'aegis':
        raise ValueError('"solve" is Orion-Aegis\'s.')
    import numpy as np
    try:
        xy = np.asarray(a.get('stops'), float)
    except (TypeError, ValueError):
        xy = np.zeros(0)
    if xy.ndim != 2 or xy.shape[1] != 2 or not 3 <= len(xy) <= MOST['jobs'] + 1:
        raise ValueError('stops: [[x, y], ...], the depot first, then 2 to %d stops.' % MOST['jobs'])
    mod, model, dev = extra(line, version, 'solver')
    from orion.routes import Map
    m = Map(len(xy) - 1, 'tsp', 0)
    m.xy = xy
    m.dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    if a.get('demand') is not None:
        m.demand = np.asarray(a['demand'], int)
        m.capacity = int(a.get('capacity') or 10 ** 9)
        if len(m.demand) != len(xy):
            raise ValueError('demand: one number for each stop (0 for the depot).')
    m.vans = int(a.get('vans') or 1)
    t0 = time.time()
    route, c = mod.solve(model, m, device=dev)
    return {'route': route, 'length': round(float(m.length(route)), 6), 'cost': round(float(c), 6), 'missing': m.missing(route),
            'model': lines.name('orion', line), 'version': version, 'solve_seconds': round(time.time() - t0, 3)}


def _quant(a, line, version):
    """Kepler-Aegis's quant: today's share of the money for each market (long, short, the rest in cash)."""
    if line != 'aegis':
        raise ValueError('"quant" is Kepler-Aegis\'s.')
    import csv
    import io
    prices = a.get('prices')
    if not isinstance(prices, dict) or not 2 <= len(prices) <= MOST['markets'] * 5:
        raise ValueError('prices: {"name": "date,close\\n...", ...}: 2 to %d markets.' % (MOST['markets'] * 5))
    mod, model, dev = extra(line, version, 'quant')
    closes, vols = {}, {}
    for name, text in prices.items():
        rows = list(csv.DictReader(io.StringIO(_csv(text, MOST['days'], 'days'))))
        keys = {k.lower(): k for k in (rows[0] if rows else {})}
        if 'close' not in keys:
            raise ValueError('%s: a CSV with a "close" column, oldest first.' % name)
        closes[str(name)[:60]] = [float(r[keys['close']]) for r in rows]
        if 'volume' in keys:
            vols[str(name)[:60]] = [float(r[keys['volume']] or 0) for r in rows]
    shares = mod.allocate(model, closes, vols if len(vols) == len(closes) else None, device=dev)
    return {'shares': shares, 'cash': round(1 - sum(abs(v) for v in shares.values()), 4), 'model': lines.name('kepler', line),
            'version': version, 'note': 'A model\'s view from past prices, not advice; paper-trade it first.'}


def handle(job):
    """One request: job['input'] -> the answer (a dict). Errors are answers too: {'error': ...}."""
    a = job.get('input') or {}
    do = a.get('do', 'list')
    if do in ('peachytime', 'health'):                       # how waking up is going (and a wake: keep it awake a while)
        out = PEACH.report()
        out.update(HOLDS.hold(a.get('hold') if do == 'peachytime' else 0, ready=lambda: PEACH.report()['stage'] in ('ready', 'failed'),
                              wait_for_ready=600))
        out['ok'] = out['ready'] = PEACH.report()['ready']
        return out
    line = str(a.get('line') or ('aegis' if AEGIS else lines.latest())).lower()
    t0 = time.time()
    try:
        with _serial:                                        # (one request at a time; a wake waiting alongside doesn't block it)
            out = _do(do, a, line)
    except (ValueError, LookupError, SystemExit, ImportError) as e:
        return {'error': str(e) or type(e).__name__}
    HOLDS.served()
    if isinstance(out, dict):
        out.setdefault('seconds', round(time.time() - t0, 3))
    return out


def _do(do, a, line):
    from simulator import parts
    from simulator.run import run
    from simulator.situations import SITUATIONS
    if line not in SERVES:                                    # (before anything: Aegis isn't here unless this is its endpoint)
        raise ValueError('There\'s no line called "%s" (the lines: %s).' % (line, ', '.join(SERVES)))
    if do == 'computer':                                      # (a model's own computer: computer/host.py)
        from computer import host
        return host.handle(a)
    if do == 'web':                                           # (searching and reading the web, without a computer)
        from computer import host
        return host.web_step(a)
    if do in ('tools', 'tool'):
        return _phaethon_tool(do, a, line)
    if do == 'candidates':
        if not AEGIS:
            raise ValueError('"do" can be: list, sim, hermes, decide, plan, replan, trade, portfolio, ask or batch.')
        return {'candidates': candidates()}
    if do == 'list':
        here = {}
        for lid in SERVES:
            try:
                here[lid] = models(lid).has()
            except Exception as e:                           # (a line that isn't trained yet, or no token)
                here[lid] = {'error': str(e)[:200]}
        return {'catalogue': lines.catalogue(hidden=AEGIS), 'here': here,
                'situations': {k: {'name': s['name'], 'story': s['story']} for k, s in SITUATIONS.items()}}
    version = a.get('version') if line == 'aegis' else None
    if line in SERVES and do == 'solve':
        return _solve(a, line, version)
    if line in SERVES and do == 'quant':
        return _quant(a, line, version)
    if line in SERVES and do in ('hermes', 'decide'):           # (before fetching anything: a skill the line hasn't got)
        have = lines.settings('hermes', line)['skills']
        if str(a.get('skill', 'home')) not in have:
            raise ValueError('%s\'s skills are %s.' % (lines.name('hermes', line), ', '.join(have)))
    m = models(line, version)
    if do == 'sim':
        return run(str(a.get('situation', 'ordinary')), m, seed=int(a.get('seed') or 1))
    if do == 'batch':
        jobs = a.get('jobs')
        if not isinstance(jobs, list) or not 0 < len(jobs) <= MOST['batch']:
            raise ValueError('jobs: a list of 1 to %d requests, each like {"do": "decide", ...}.' % MOST['batch'])
        out = []
        for one in jobs:
            one = dict(one) if isinstance(one, dict) else {}
            if one.get('do') in ('batch', 'list'):
                out.append({'error': 'a batch can\'t hold "%s"' % one.get('do')})
                continue
            one.setdefault('line', line)
            out.append(handle({'input': one}))
        return {'answers': out}
    if do == 'hermes':
        skill = str(a.get('skill', 'home'))
        fleet = a.get('fleet')
        if fleet is not None:
            fleet = int(fleet)
            if skill not in parts.FLEET or not 1 <= fleet <= MOST['fleet']:
                raise ValueError('fleet: 1 to %d, for %s.' % (MOST['fleet'], ' or '.join(parts.FLEET)))
        return parts.hermes(m, skill, a.get('like') or {}, seed=int(a.get('seed') or 1), wind=float(a.get('wind') or 0), fleet=fleet)
    if do == 'decide':
        import numpy as np
        skill = str(a.get('skill', 'home'))
        pilot = m.pilot(skill)
        if pilot is None:
            raise LookupError('%s has no %s skill here.' % (m.name('hermes'), skill))
        obs = np.asarray(a.get('observe'), np.float32)
        if obs.ndim == 1:
            obs = obs[None]
        if obs.ndim != 2 or obs.shape[1] != pilot.sizes[0] or len(obs) > MOST['observe']:
            raise ValueError('observe: a list of rows of %d numbers each (what %s\'s world shows it).' % (pilot.sizes[0], skill))
        from hermes.skills import SKILLS
        scores = pilot.scores(m.eng, obs)
        acts = scores.argmax(1)
        names = SKILLS[skill].ACTIONS
        return {'model': m.name('hermes'), 'skill': skill, 'actions': [int(x) for x in acts], 'words': [names[int(x)] for x in acts],
                'note': 'the safety shield (what the world won\'t let it do) is yours to keep, as in Hermes\'s own fly.py'}
    if do in ('plan', 'replan'):
        plan = _orion_plan()
        with tempfile.TemporaryDirectory() as t:
            paths = {}
            for name, text, most in (('jobs', a.get('jobs'), MOST['jobs']), ('people', a.get('people'), MOST['people']),
                                     ('add', a.get('add'), MOST['jobs'])):
                if name == 'add' and not text:
                    continue
                paths[name] = os.path.join(t, name + '.csv')
                with open(paths[name], 'w') as f:
                    f.write(_csv(text, most, name if name != 'add' else 'new jobs'))
            try:
                world = plan.read_jobs(paths['jobs'], paths['people'])
                if do == 'plan':
                    return parts.orion(m, world, str(a.get('title') or 'Your day'))
                return _replan(m, plan, world, paths, a)
            except SystemExit as e:
                raise ValueError(str(e).replace(t + os.sep, ''))
    if do == 'trade':
        from kepler import market
        short = bool(a.get('short'))
        if a.get('prices'):
            with tempfile.TemporaryDirectory() as t:
                p = os.path.join(t, 'prices.csv')
                with open(p, 'w') as f:
                    f.write(_csv(a['prices'], MOST['days'], 'days of prices'))
                try:
                    prices = market.read(p, name=str(a.get('name') or 'your prices'))
                except ValueError as e:
                    raise ValueError(str(e).replace(p, 'your prices'))
        else:
            n = int(a.get('made_up') or 1)
            prices = market.made_up(market.WARM + 501, seed=9000 + n, name='made-up market #%d' % n)
        return parts.kepler(m, prices, short=short)
    if do == 'portfolio':
        from kepler import market
        texts = a.get('prices')
        if not isinstance(texts, list) or not 2 <= len(texts) <= MOST['markets']:
            raise ValueError('prices: a list of 2 to %d CSVs (date,close), one a market.' % MOST['markets'])
        names = list(a.get('names') or [])
        ms = []
        with tempfile.TemporaryDirectory() as t:
            for k, text in enumerate(texts):
                p = os.path.join(t, 'm%d.csv' % k)
                with open(p, 'w') as f:
                    f.write(_csv(text, MOST['days'], 'days of prices'))
                name = str(names[k]) if k < len(names) else 'market %d' % (k + 1)
                try:
                    ms.append(market.read(p, name=name))
                except ValueError as e:
                    raise ValueError('%s: %s' % (name, str(e).replace(p, name)))
        return parts.portfolio(m, ms, short=bool(a.get('short')))
    if do == 'ask':
        q = str(a.get('question') or '').strip()
        if not q or len(q) > 400:
            raise ValueError('question: what to work out (at most 400 letters).')
        table = _csv(a.get('table'), MOST['rows'], 'rows') if a.get('table') else None
        return parts.kepler_ask(m, q, table, str(a.get('table_name') or 'table'))
    raise ValueError('"do" can be: list, sim, hermes, decide, plan, replan, trade, portfolio, ask or batch.')


def _phaethon_tool(do, a, line):
    """Phaethon's own tools (phaethon/tools.py), run here with this line's trained files: the same answers Phaethon
    learned from. A tool only reads the files sent with the call, in a folder of their own."""
    from common.paths import repo
    repo('phaethon')
    from phaethon.agent import SYSTEM
    from phaethon.tools import Tools
    where = files(line)
    have = {'home': 'hermes/hermes-home.npz', 'routes': 'orion/orion.npz', 'crew': 'orion/crew.npz', 'ev': 'hermes/hermes-ev.npz',
            'building': 'hermes/hermes-building.npz', 'trader': 'kepler/trader-base.npz'}
    models_ = {k: os.path.join(where, rel) for k, rel in have.items() if os.path.exists(os.path.join(where, rel))}
    with tempfile.TemporaryDirectory() as t:
        tools = Tools(t, models_)
        if do == 'tools':
            out = {'system': SYSTEM, 'tools': tools.specs(), 'line': line}
            if line == 'aegis':                               # (Aegis's Phaethon: connectors, and asking before changing things)
                from train_aegis.phaethon_data import SYSTEM as AEGIS_SYSTEM
                out['system'] = AEGIS_SYSTEM
            out['computer'] = _computer_kit()
            out['web'] = _web_kit()
            if lines.get(line).get('submodels'):              # (each model's three sub-models: what they're served with)
                from common import submodels
                out['submodels'] = {k: dict(v) for k, v in submodels.SUBS.items()}
            return out
        sent = a.get('files') or {}
        if not isinstance(sent, dict) or len(sent) > MOST['files']:
            raise ValueError('files: at most %d, as {"name.csv": "its text"}.' % MOST['files'])
        for rel, text in sent.items():
            rel = str(rel).replace('\\', '/')
            parts = [x for x in rel.split('/') if x]
            if not parts or rel.startswith('/') or '..' in parts or not rel.lower().endswith('.csv'):
                raise ValueError('files: "%s" isn\'t a .csv file\'s place inside your folder.' % rel)
            text = str(text)
            if len(text.encode('utf-8')) > MOST['file_bytes']:
                raise ValueError('files: %s is too big (at most 8 MB).' % rel)
            full = os.path.join(t, *parts)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, 'w', encoding='utf-8') as f:
                f.write(text)
        name, args = str(a.get('name') or ''), a.get('args') or {}
        if not isinstance(args, dict):
            raise ValueError('args: the tool call\'s arguments, as an object.')
        said = tools.run(name, args)
        return {'name': name, 'text': str(said).replace(t + os.sep, '').replace(t, '.'), 'line': line}


def _web_kit():
    """Searching and reading the web (no computer needed), if this server has a search key, else None."""
    try:
        from computer import host
        return host.web_kit()
    except (ImportError, SystemExit, OSError):
        return None


def _computer_kit():
    """The tools for a model's own computer, if this server keeps computers (computer/host.py), else None."""
    try:
        from computer import host
        if not host.root():
            return None
        return {'system': host.SYSTEM, 'tools': host.specs()}
    except (ImportError, SystemExit, OSError):
        return None


def _orion_plan():
    """Orion's own plan.py (it reads the jobs and people CSVs)."""
    from common.paths import repo
    import importlib.util
    spec = importlib.util.spec_from_file_location('orion_plan', os.path.join(repo('orion'), 'plan.py'))
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    return plan


def _hours(x):
    """'11:30', '11.5' or 11.5 -> 11.5"""
    t = str(x).strip()
    try:
        if ':' in t:
            h, mi = t.split(':', 1)
            return int(h) + int(mi) / 60.0
        return float(t)
    except ValueError:
        raise ValueError('at: the time the day changed, like "11:30".')


def _replan(m, plan, world, paths, a):
    """The day changed at `at`: jobs running over (late: {job name: minutes}) and jobs that came in (add: a CSV)."""
    from simulator import parts
    from orion.crew import World
    now = _hours(a.get('at', ''))
    new = []
    if 'add' in paths:
        both = os.path.join(os.path.dirname(paths['jobs']), 'both.csv')
        rows = plan.read(paths['jobs']) + plan.read(paths['add'])
        cols = []
        for r in rows:
            cols += [c for c in r if c not in cols]
        import csv
        with open(both, 'w', newline='') as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(rows)
        n0 = world.n
        world = plan.read_jobs(both, paths['people'])
        new = list(range(n0, world.n))
    if world.n > MOST['jobs']:
        raise ValueError('At most %d jobs.' % MOST['jobs'])
    names = {j['name'].strip().lower(): i for i, j in enumerate(world.jobs)}
    late = {}
    for name, mins in dict(a.get('late') or {}).items():
        if str(name).strip().lower() not in names:
            raise ValueError('late: there\'s no job called "%s".' % name)
        late[names[str(name).strip().lower()]] = float(mins) / 60.0
    first = parts.morning(m, world, new)
    return parts.orion_replan(m, world, first, now, late, new, str(a.get('title') or 'The rest of your day'))


def preload():
    """peachytime: fetch and load every trained line this endpoint serves the moment the worker starts, before any
    request needs them (a request is already waiting, and the next ones find everything ready)."""
    ready = [lid for lid in SERVES if lines.LINES[lid].get('status') == 'trained' or (AEGIS and lid == 'aegis')]
    for lid in ready:
        PEACH.stage('fetching and loading %s' % lines.LINES[lid]['name'])
        try:
            m = models(lid)
            for load in (m.kepler, m.trader, lambda: m.trader(True), m.crew):
                load()
            for skill in lines.settings('hermes', lid)['skills']:
                m.pilot(skill)
            if AEGIS and lid == 'aegis':
                for what in ('solver', 'quant'):
                    try:
                        extra(lid, None, what)
                    except (LookupError, ImportError):
                        pass
        except Exception as e:                               # (a line that isn't saved yet: the others still load)
            print('peachytime: %s didn\'t load: %s' % (lid, str(e)[:200]), flush=True)
    PEACH.ready()
    print('peachytime: ready in %.1f s (%s)' % (PEACH.report()['seconds'], ', '.join(ready)), flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1:                          # python3 serve/handler.py '{"input": {"do": "list"}}'  (a try, here)
        print(json.dumps(handle(json.loads(sys.argv[1]))))
    else:
        import asyncio
        import runpod

        async def ahandle(job):
            return await asyncio.get_running_loop().run_in_executor(None, handle, job)
        threading.Thread(target=preload, daemon=True).start()
        runpod.serverless.start({'handler': ahandle, 'concurrency_modifier': lambda current: 3})
