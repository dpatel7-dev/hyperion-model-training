"""Aegis improves itself, and you decide what's used.

The loop, for every model:
  1. practise: the model in use does tasks whose answers can be checked (exact sums from Kepler's calculator, plans
     Orion's checker accepts, connector tasks whose answers are known, coding tasks whose tests pass);
  2. keep only what checked out: that becomes new practice data (it learns from its own best work, never its
     mistakes);
  3. learn from it: a new version (a new LoRA for Phaethon's two, more generations for Kepler, Hermes and Orion);
  4. score the new version against the one in use, on tasks neither learned from;
  5. propose it: it's uploaded (a branch of its own in your private Hugging Face repo) and listed as a candidate.
     The Aegis admin page shows it; NOTHING uses it until you approve it there. Declined ones are just left.

    python3 train_aegis/improve.py practice --url https://SITE/aegis/v1 --key aeg_... --model phaethon-aegis --tasks 500
    python3 train_aegis/improve.py score    --url ... --key ... --model phaethon-aegis [--as phaethon-aegis-v2]
    python3 train_aegis/improve.py small    --job hermes --generations 300        # Kepler, Hermes, Orion: carry on, keep if better
    python3 train_aegis/improve.py propose  --model phaethon-aegis --version phaethon-aegis-v2 --folder out-aegis/phaethon/lora \\
                                            --about "better at connectors" --scores out-aegis/improve/scores.json

practice and score talk to any OpenAI-style address: your Aegis gateway with an Aegis key (on demand: it waits while
the model wakes), or a vLLM on the cluster. propose needs HF_TOKEN (a Write token; used, not kept).
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from train_aegis import phaethon_data as P  # noqa: E402

HF_USER = os.environ.get('HF_USER', 'dpateldev7')
ROOT = os.path.join(lines.out(line='aegis'), 'improve')
NUM = re.compile(r'-?\d[\d,]*\.?\d*')


# ── talking to a model ──────────────────────────────────────────────────────────────────────────────────────────────
def chat(url, key, model, messages, tools, wait=1800):
    """One answer from an OpenAI-style address. Waits (and retries) while an on-demand model wakes up.

    The Aegis gateway may answer 202 (a queued Kimi K3 job): then it checks the job until the answer is ready. It asks
    for Kimi K3 itself ("quick": false), never the quick stand-in, so practice only keeps the real model's answers."""
    body = json.dumps({'model': model, 'messages': messages, 'tools': tools, 'max_tokens': 4096, 'temperature': 0.6,
                       'quick': False}).encode()
    end = time.time() + wait
    head = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}
    ask = urllib.request.Request(url.rstrip('/') + '/chat/completions', data=body, method='POST', headers=head)
    req = ask
    while True:
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                got = json.loads(r.read())
                if r.status == 202 and got.get('poll'):
                    if time.time() > end:
                        raise RuntimeError('%s: still not answered after %d s' % (url, wait))
                    time.sleep(max(1, min(60, int(r.headers.get('Retry-After') or got.get('retry') or 10))))
                    req = urllib.request.Request(urllib.parse.urljoin(url, got['poll']), headers=head)
                    continue
                return got['choices'][0]['message']
        except urllib.error.HTTPError as e:
            if (e.code in (502, 503, 504, 429) or (e.code == 404 and req is not ask)) and time.time() < end:
                time.sleep(int(e.headers.get('Retry-After') or 30))
                req = ask                                    # a failed or forgotten job: ask again from the start
                continue
            raise RuntimeError('%s said %d: %s' % (url, e.code, e.read(300).decode('utf-8', 'replace')))


def agent(url, key, model, task, steps=8):
    """The model works on a task, its tool calls answered by the task's own (pretend) servers. -> the conversation."""
    msgs = [{'role': 'system', 'content': P.SYSTEM}, {'role': 'user', 'content': task['ask']}]
    for _ in range(steps):
        m = chat(url, key, model, msgs, task['tools'])
        m = {k: v for k, v in m.items() if k in ('role', 'content', 'tool_calls', 'reasoning_content') and v is not None}
        m.setdefault('content', '')
        msgs.append(m)
        if not m.get('tool_calls'):
            return msgs
        for c in m['tool_calls']:
            try:
                args = json.loads(c['function']['arguments'] or '{}')
                got = task['world'].call(c['function']['name'], args) if task.get('world') else 'error: no such tool'
                if c['function']['name'] in task.get('changes', ()):
                    got = 'done'                                       # (practice: the person always says yes)
            except (ValueError, KeyError, TypeError) as e:
                got = 'error: %s' % e
            msgs.append({'role': 'tool', 'tool_call_id': c.get('id', ''), 'name': c['function']['name'], 'content': got})
    return msgs


# ── tasks whose answers can be checked ──────────────────────────────────────────────────────────────────────────────
def tasks(n, seed):
    """Connector tasks (from phaethon_data's pretend servers): the question, the tools, the world that answers them,
    and what a right answer has to say (taken from the conversation a right answer would be)."""
    r = random.Random(seed)
    out = []
    while len(out) < n:
        state = r.getstate()
        tools, msgs = P.mcp_chat(r)
        r2 = random.Random()
        r2.setstate(state)
        world = P.World(r2)                                           # (the same world the conversation was made with)
        final = msgs[-1]['content']
        need = [x.replace(',', '') for x in NUM.findall(final)] + [w for w in P.PEOPLE if w in final]
        calls = [c['function']['name'] for m in msgs for c in m.get('tool_calls', [])]
        out.append({'ask': msgs[0]['content'], 'tools': tools, 'world': world, 'need': need, 'calls': calls,
                    'changes': [c for c in calls if c.endswith(('write_file', 'create_issue', 'create_event'))],
                    'reference': msgs})
    return out


def right(task, conv):
    """Did it do the task: the tools a right answer needs, and everything a right answer says?"""
    final = conv[-1].get('content') or ''
    used = [c['function']['name'] for m in conv for c in m.get('tool_calls', [])]
    if any(c not in used for c in set(task['calls'])):
        return False
    got = set(x.replace(',', '') for x in NUM.findall(final))
    return all((x in got) if NUM.fullmatch(x) else (x in final) for x in task['need'])


# ── the steps ───────────────────────────────────────────────────────────────────────────────────────────────────────
def practise(a):
    os.makedirs(os.path.join(ROOT, a.model), exist_ok=True)
    path = os.path.join(ROOT, a.model, 'practice-%s.jsonl' % time.strftime('%Y%m%d-%H%M'))
    kept = 0
    with open(path, 'w', encoding='utf-8') as fh:
        for i, t in enumerate(tasks(a.tasks, a.seed)):
            try:
                conv = agent(a.url, a.key, a.model, t)
            except RuntimeError as e:
                print('  task %d: %s' % (i, e), flush=True)
                continue
            if right(t, conv):
                fh.write(json.dumps({'tools': t['tools'], 'messages': conv}, ensure_ascii=False) + '\n')
                kept += 1
            if (i + 1) % 25 == 0:
                print('%d tasks, %d right and kept' % (i + 1, kept), flush=True)
    print('kept %d of %d (only the right ones): %s' % (kept, a.tasks, path))
    return 0


def score(a):
    ts = tasks(a.tasks, 10 ** 6 + a.seed)                              # (never the practice tasks)
    ok = 0
    for t in ts:
        try:
            ok += right(t, agent(a.url, a.key, getattr(a, 'as') or a.model, t))
        except RuntimeError as e:
            print('  %s' % e, flush=True)
    s = {'connectors': round(ok / max(1, len(ts)), 4), 'tasks': len(ts), 'model': getattr(a, 'as') or a.model, 'at': int(time.time())}
    os.makedirs(ROOT, exist_ok=True)
    with open(os.path.join(ROOT, 'scores.json'), 'w') as fh:
        json.dump(s, fh)
    print(json.dumps(s))
    return 0


def small(a):
    """Kepler, Hermes or Orion: carry on learning from where they are (they only save a better one), then compare."""
    import subprocess
    env = dict(os.environ, HYPERION_LINE='aegis')
    S = lines.LINES['aegis'][a.job]
    if a.job == 'hermes':
        cmd = ['train_hermes/train_es.py', '--skill', a.skill or 'all', '--resume', '--generations', str(S['generations'] + a.generations)]
    elif a.job == 'orion':
        cmd = ['train_aegis/orion_solver.py', '--resume', '--steps', str(S['solver']['steps'] + a.generations)]
    else:
        cmd = ['train_aegis/kepler_quant.py', '--resume', '--steps', str(S['quant']['steps'] + a.generations)] + (['--csv', a.markets] if a.markets else [])
    print('+ ' + ' '.join(cmd), flush=True)
    return subprocess.call([sys.executable, '-u'] + cmd, cwd=HERE, env=env)


def propose(a):
    """Upload a new version to a branch of its own, and list it as a candidate (waiting for the owner's approval)."""
    from huggingface_hub import HfApi, hf_hub_download
    token = os.environ.get('HF_TOKEN') or ''
    if not token:
        raise SystemExit('export HF_TOKEN=... (a Write token) first.')
    if not re.fullmatch(r'[a-z0-9][a-z0-9.-]{2,60}', a.version):
        raise SystemExit('--version: lowercase letters, numbers, dots and dashes, like phaethon-aegis-v2')
    api = HfApi(token=token)
    which = {'phaethon-aegis': 'phaethon', 'phaethon-code-aegis': 'code'}.get(a.model)
    repo = '%s/%s' % (HF_USER, lines.LINES['aegis']['hf'][which or 'files'])
    api.create_repo(repo, private=True, exist_ok=True)
    api.create_branch(repo, branch=a.version, exist_ok=True)
    api.upload_folder(folder_path=a.folder, repo_id=repo, revision=a.version, commit_message='%s: a candidate' % a.version)
    scores = json.load(open(a.scores)) if a.scores else {}
    lst_repo = '%s/%s' % (HF_USER, lines.LINES['aegis']['hf']['files'])
    try:
        cands = json.load(open(hf_hub_download(lst_repo, 'candidates.json', token=token, force_download=True)))
    except Exception:
        cands = []
    cands = [c for c in cands if not (c['model'] == a.model and c['version'] == a.version)]
    cands.append({'model': a.model, 'version': a.version, 'about': a.about[:300], 'scores': scores, 'repo': repo, 'at': int(time.time())})
    api.create_repo(lst_repo, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=json.dumps(cands, indent=1).encode(), path_in_repo='candidates.json', repo_id=lst_repo,
                    commit_message='candidate %s' % a.version)
    print('%s is uploaded (%s, branch %s) and waiting for you: open the Aegis admin page and press "Look for new versions".'
          % (a.version, repo, a.version))
    if which:
        print('When you approve it, the %s endpoint needs it among its LoRAs: train_aegis/README.md, "A new version".' % a.model)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='step', required=True)
    for name in ('practice', 'score'):
        p = sub.add_parser(name)
        p.add_argument('--url', required=True, help='an OpenAI-style address, like https://SITE/aegis/v1')
        p.add_argument('--key', default=os.environ.get('AEGIS_KEY', ''), help='its key (or AEGIS_KEY)')
        p.add_argument('--model', default='phaethon-aegis')
        p.add_argument('--tasks', type=int, default=300)
        p.add_argument('--seed', type=int, default=int(time.time()) % 100000 if name == 'practice' else 0)
        if name == 'score':
            p.add_argument('--as', help='the version to score (default: the one in use)')
    p = sub.add_parser('small')
    p.add_argument('--job', choices=('kepler', 'hermes', 'orion'), required=True)
    p.add_argument('--generations', type=int, default=300, help='more generations (Hermes) or steps (the quant, the solver)')
    p.add_argument('--skill')
    p.add_argument('--markets', help='Kepler: your markets\' prices (a folder of CSVs)')
    p = sub.add_parser('propose')
    p.add_argument('--model', required=True, choices=('phaethon-aegis', 'phaethon-code-aegis', 'hyperion-aegis'))
    p.add_argument('--version', required=True)
    p.add_argument('--folder', required=True, help='what to upload (a LoRA folder, or out-aegis for the small models)')
    p.add_argument('--about', default='')
    p.add_argument('--scores')
    a = ap.parse_args(argv)
    return {'practice': practise, 'score': score, 'small': small, 'propose': propose}[a.step](a)


if __name__ == '__main__':
    sys.exit(main())
