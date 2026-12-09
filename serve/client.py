"""Use Hyperion's models on RunPod's API, from any computer with Python (nothing to install).

    export RUNPOD_API_KEY=...                         # runpod.io: Settings, API Keys
    python3 serve/client.py ENDPOINT list             # what's on your endpoint
    python3 serve/client.py ENDPOINT sim storm        # every Nyx model in a winter storm
    python3 serve/client.py ENDPOINT ask "Dinner was $84.50 plus an 18% tip, split 3 ways. How much each?"
    python3 serve/client.py PHAETHON_ENDPOINT chat "What should I check before a long drive in the snow?"
    python3 serve/client.py ENDPOINT wake             # peachytime: start it loading now (any endpoint of yours)
    python3 serve/client.py ENDPOINT peachytime       # how its wake is going: the stage, and how long it took

In Python:

    from serve.client import Hyperion, chat
    h = Hyperion('your-endpoint-id')
    h.sim('storm', line='nyx'); h.ask('What is 17% of $2,340?'); h.decide('battery', [[...12 numbers...]])
    h.hermes('ev', fleet=40); h.replan(jobs, people, '11:00', add_csv=urgent); h.portfolio([fund_a, fund_b])
    chat('phaethon-endpoint-id', [{'role': 'user', 'content': 'Hi!'}])      # Phaethon-Nyx (a vLLM endpoint)
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = 'https://api.runpod.ai/v2/%s'


class RunPodError(Exception):
    pass


def _key(key=None):
    key = key or os.environ.get('RUNPOD_API_KEY')
    if not key:
        raise RunPodError('RunPod needs your API key: export RUNPOD_API_KEY=... (runpod.io: Settings, API Keys).')
    return key


def _post(url, body, key, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    return _open(req, timeout)


def _open(req, timeout):
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        said = e.read().decode('utf-8', 'replace')[:300]
        if e.code == 401:
            raise RunPodError('RunPod said no to the API key (401). Make a new one: runpod.io, Settings, API Keys.')
        if e.code == 404:
            raise RunPodError('There\'s no endpoint with that id (404): copy it from RunPod\'s Serverless page.')
        raise RunPodError('RunPod said %d: %s' % (e.code, said))
    except urllib.error.URLError as e:
        raise RunPodError('Couldn\'t reach RunPod: %s' % e.reason)


class Hyperion:
    """Your endpoint for Kepler, Hermes, Orion and the sim (serve/handler.py)."""

    def __init__(self, endpoint, key=None, timeout=600):
        self.base = API % endpoint.strip().strip('/')
        self.key, self.timeout = _key(key), timeout

    def run(self, **inp):
        """One job. The first one after a quiet while waits for a worker to start (a "cold start": up to a minute or two)."""
        out = _post(self.base + '/runsync', {'input': inp}, self.key, self.timeout)
        end = time.time() + self.timeout
        while out.get('status') in ('IN_QUEUE', 'IN_PROGRESS') and time.time() < end:
            time.sleep(2)
            req = urllib.request.Request(self.base + '/status/' + out['id'], headers={'Authorization': 'Bearer ' + self.key})
            out = _open(req, 60)
        if out.get('status') != 'COMPLETED':
            raise RunPodError('The job didn\'t finish: %s' % (out.get('error') or out.get('status')))
        res = out.get('output')
        if isinstance(res, dict) and res.get('error'):
            raise RunPodError(res['error'])
        return res

    def list(self):
        return self.run(do='list')

    def peachytime(self):
        """How waking up is going: stage, progress, seconds, ready (and ready_after, once it is)."""
        return self.run(do='peachytime')

    def wake(self, hold=180):
        """peachytime: start it loading now (don't wait for it), and keep it awake up to `hold` seconds, or until it
        has answered a real request. Returns the wake's job id."""
        return _post(self.base + '/run', {'input': {'do': 'peachytime', 'hold': int(hold)}}, self.key, 60).get('id')

    def sim(self, situation, line='nyx', seed=1):
        return self.run(do='sim', situation=situation, line=line, seed=seed)

    def ask(self, question, table=None, line='nyx'):
        return self.run(do='ask', question=question, table=table, line=line)

    def decide(self, skill, observe, line='nyx'):
        return self.run(do='decide', skill=skill, observe=observe, line=line)

    def hermes(self, skill, like=None, seed=1, line='nyx', fleet=None):
        """A day of one skill; fleet=40 runs 40 cars (or buildings) at once and gives the totals."""
        return self.run(do='hermes', skill=skill, like=like or {}, seed=seed, line=line, fleet=fleet)

    def plan(self, jobs_csv, people_csv, line='nyx'):
        return self.run(do='plan', jobs=jobs_csv, people=people_csv, line=line)

    def replan(self, jobs_csv, people_csv, at, late=None, add_csv=None, line='nyx'):
        """The day changed at `at` ("11:30"): late {job name: minutes over}, add_csv the jobs that came in."""
        return self.run(do='replan', jobs=jobs_csv, people=people_csv, at=at, late=late or {}, add=add_csv, line=line)

    def trade(self, prices_csv=None, short=False, line='nyx', made_up=1):
        return self.run(do='trade', prices=prices_csv, short=short, line=line, made_up=made_up)

    def portfolio(self, prices_csvs, names=None, short=False, line='nyx'):
        """Several markets, one account (Kepler-Nyx)."""
        return self.run(do='portfolio', prices=list(prices_csvs), names=list(names or []), short=short, line=line)

    def batch(self, requests, line='nyx'):
        """Up to 50 requests at once (each a dict like {'do': 'decide', ...}): their answers, in order."""
        return self.run(do='batch', jobs=list(requests), line=line)['answers']


def openai_url(endpoint):
    """A vLLM endpoint's OpenAI-style address (Phaethon-Nyx, Phaethon-Code-Nyx)."""
    return (API % endpoint.strip().strip('/')) + '/openai/v1'


def chat(endpoint, messages, key=None, model=None, most=1024, timeout=600, tools=None):
    """Phaethon (or Phaethon Code) on its vLLM endpoint: the reply message (role, content, maybe tool_calls)."""
    key = _key(key)
    url = openai_url(endpoint)
    if model is None:
        req = urllib.request.Request(url + '/models', headers={'Authorization': 'Bearer ' + key})
        ids = [m['id'] for m in _open(req, timeout).get('data', [])]
        model = next((i for i in ids if str(i).startswith('phaethon')), ids[0] if ids else None)
    body = {'model': model, 'messages': messages, 'max_tokens': most}
    if tools:
        body.update(tools=tools, tool_choice='auto')
    return _post(url + '/chat/completions', body, key, timeout)['choices'][0]['message']


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print(__doc__)
        return 1
    endpoint, what, rest = argv[0], argv[1], argv[2:]
    try:
        if what == 'chat':
            print(chat(endpoint, [{'role': 'user', 'content': ' '.join(rest)}]).get('content'))
            return 0
        h = Hyperion(endpoint)
        if what == 'list':
            out = h.list()
        elif what == 'peachytime':
            out = h.peachytime()
        elif what == 'wake':
            print('Waking it up (job %s): ask "peachytime" to see how it\'s going.' % h.wake(int(rest[0]) if rest else 180))
            return 0
        elif what == 'sim':
            r = h.sim(rest[0] if rest else 'ordinary', line=rest[1] if len(rest) > 1 else 'nyx')
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from simulator.report import text
            print(text(r))
            return 0
        elif what == 'ask':
            out = h.ask(' '.join(rest))
        else:
            out = h.run(do=what, **json.loads(rest[0] if rest else '{}'))
        print(json.dumps(out, indent=1))
    except RunPodError as e:
        print(e)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
