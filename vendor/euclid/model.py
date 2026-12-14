"""The model Euclid thinks with: any chat model that speaks the OpenAI chat format and can call tools.

Until Euclid-Lambda is trained, it works with a model you already have:
  - a RunPod serverless vLLM endpoint (like phaethon-code-nyx): Runpod(endpoint_id, api_key, model). Questions go in
    as jobs, so a model that's asleep wakes up and answers instead of timing out.
  - any OpenAI-compatible server (vLLM, llama.cpp's server, LM Studio, Ollama): OpenAI(base_url, api_key, model).
  - Scripted(replies): no model at all, for tests and examples.

Only the standard library.
"""
import json
import time
import urllib.error
import urllib.request


class ModelError(Exception):
    pass


def _post(url, body, key, timeout=120, method='POST'):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, method=method,
                                 headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key} if key else
                                 {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or '{}')
    except urllib.error.HTTPError as e:
        raise ModelError('the model\'s server said %d: %s' % (e.code, e.read().decode(errors='replace')[:300]))
    except urllib.error.URLError as e:
        raise ModelError('couldn\'t reach the model\'s server (%s)' % e.reason)


def _message(out):
    """The reply message from an OpenAI-style answer (RunPod's vLLM worker wraps it in a list)."""
    if isinstance(out, list):
        out = next((x for x in out if isinstance(x, dict) and (x.get('choices') or x.get('error'))), {})
    if not isinstance(out, dict) or out.get('error'):
        raise ModelError('the model couldn\'t answer: %s' % (out.get('error') if isinstance(out, dict) else out))
    choice = (out.get('choices') or [{}])[0]
    msg = dict(choice.get('message') or {})
    msg['finish_reason'] = choice.get('finish_reason')
    return msg


class OpenAI:
    def __init__(self, base_url, api_key='', model='', most=4096):
        self.base, self.key, self.model, self.most = base_url.rstrip('/'), api_key, model, most

    def __call__(self, messages, tools, think=False):
        body = {'model': self.model, 'messages': messages, 'tools': tools, 'tool_choice': 'auto',
                'max_tokens': self.most * (2 if think else 1), 'chat_template_kwargs': {'enable_thinking': bool(think)}}
        return _message(_post(self.base + '/chat/completions', body, self.key, timeout=600))


class Runpod:
    API = 'https://api.runpod.ai/v2/%s'

    def __init__(self, endpoint, api_key, model, most=4096, patience=1500, on_wait=None):
        self.ep, self.key, self.model, self.most, self.patience, self.on_wait = endpoint, api_key, model, most, patience, on_wait

    def __call__(self, messages, tools, think=False):
        inp = {'openai_route': '/v1/chat/completions',
               'openai_input': {'model': self.model, 'messages': messages, 'tools': tools, 'tool_choice': 'auto',
                                'max_tokens': self.most * (2 if think else 1), 'chat_template_kwargs': {'enable_thinking': bool(think)}}}
        job = _post(self.API % self.ep + '/run', {'input': inp}, self.key, timeout=60)
        jid, start = job.get('id'), time.time()
        if not jid:
            raise ModelError('RunPod didn\'t take the question: %s' % str(job)[:300])
        while True:
            st = _post(self.API % self.ep + '/status/' + jid, None, self.key, timeout=60, method='GET')
            s = st.get('status')
            if s == 'COMPLETED':
                return _message(st.get('output'))
            if s in ('FAILED', 'CANCELLED', 'TIMED_OUT'):
                raise ModelError('the job %s: %s' % (s.lower().replace('_', ' '), str(st.get('error'))[:300]))
            if time.time() - start > self.patience:
                raise ModelError('the model hadn\'t answered after %d minutes' % (self.patience // 60))
            if self.on_wait:
                self.on_wait('waking' if s == 'IN_QUEUE' else 'working', time.time() - start)
            time.sleep(3 if s == 'IN_PROGRESS' else 5)


class Scripted:
    """Replies given in advance: each a message dict ({'content': ...} or {'tool_calls': [...]}), or a function of the
    messages so far that returns one."""

    def __init__(self, replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, messages, tools, think=False):
        self.asked.append({'messages': [dict(m) for m in messages], 'think': think})
        if not self.replies:
            return {'content': 'I have nothing more to say.', 'finish_reason': 'stop'}
        r = self.replies.pop(0)
        r = r(messages) if callable(r) else r
        return dict(r, finish_reason=r.get('finish_reason', 'stop'))


def call(name, args, n=1):
    """A tool call, as a model sends it (for Scripted replies and tests)."""
    return {'id': 'call_%d' % n, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}
