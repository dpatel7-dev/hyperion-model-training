"""A teacher for Phaethon-Nyx: Phaethon Code's brain (Qwen3.8-27B, far bigger than Phaethon), started on this pod
for a while with half of the GPU (Kepler keeps learning on the rest), then stopped again.

    with teacher.Teacher() as url:            # http://127.0.0.1:8000/v1 once it's ready
        ... ask it things ...
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(os.environ.get('TEACHER_PORT', '8000'))


def code_folder():
    for name in ('Phaetheon-Code', 'phaetheon-code'):
        p = os.path.join(os.path.dirname(HERE), name)
        if os.path.isdir(p):
            return p
    raise SystemExit('Phaethon Code isn\'t here (the teacher is its brain): run bash setup.sh, it gets it.')


def up(url, timeout=5):
    try:
        with urllib.request.urlopen(url + '/models', timeout=timeout) as r:
            return [m['id'] for m in json.load(r).get('data', [])]
    except Exception:
        return None


class Teacher:
    def __init__(self, util='0.5', wait=3600):
        self.url = 'http://127.0.0.1:%d/v1' % PORT
        self.util, self.wait, self.started = util, wait, False
        self.model = None

    def __enter__(self):
        ids = up(self.url)
        if not ids:
            folder = code_folder()
            sys.path.insert(0, HERE)
            from common import lines
            # the full-precision brain (Nyx's pod has the room): the same download Phaethon-Code-Nyx learns on later
            env = dict(os.environ, UTIL=str(self.util), PORT=str(PORT), LEN=os.environ.get('TEACHER_LEN', '16384'),
                       MODEL=os.environ.get('TEACHER_MODEL') or lines.settings('code')['brain'])
            env.pop('LORA', None)
            print('Starting the teacher (Phaethon Code\'s brain, on %s of the GPU)...' % self.util, flush=True)
            p = subprocess.run(['bash', os.path.join(folder, 'serve.sh')], env=env, cwd=folder)
            if p.returncode != 0:
                raise SystemExit('The teacher couldn\'t start: see %s/logs/brain.log' % folder)
            self.started = True
            end = time.time() + self.wait
            while not ids and time.time() < end:
                time.sleep(5)
                ids = up(self.url)
            if not ids:
                raise SystemExit('The teacher didn\'t come up.')
        self.model = ids[0]
        print('The teacher is ready: %s' % self.model, flush=True)
        return self

    def __exit__(self, *exc):
        if self.started:
            subprocess.run(['bash', os.path.join(code_folder(), 'serve.sh'), 'stop'])
            print('Stopped the teacher: the GPU is free for Phaethon to learn.', flush=True)
        return False

    def answer(self, messages, most=1024, temperature=0.7, think=False, timeout=600):
        """One answer: (text, finished) — finished is False when it ran out of room."""
        body = {'model': self.model, 'messages': messages, 'max_tokens': most, 'temperature': temperature, 'top_p': 0.8,
                'chat_template_kwargs': {'enable_thinking': bool(think)}}
        req = urllib.request.Request(self.url + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            c = json.load(r)['choices'][0]
        text = (c['message'].get('content') or '').strip()
        if '</think>' in text:                       # (a model that thinks out loud anyway: only the answer)
            text = text.split('</think>', 1)[1].strip()
        return text, c.get('finish_reason') == 'stop'
