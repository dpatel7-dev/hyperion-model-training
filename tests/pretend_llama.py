"""A pretend llama.cpp server, for testing serve/k3/handler.py: /health and /v1/chat/completions.

PRETEND_CRASH_AFTER=N  exits after N answers (a crash)    PRETEND_FAIL=1  answers every chat with a 500
PRETEND_LOAD=S         takes S seconds to become healthy   PRETEND_STOP_LOADING=1  exits while loading
"""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

port = int(sys.argv[sys.argv.index('--port') + 1])
started = time.time()
LOAD = float(os.environ.get('PRETEND_LOAD', '0.3'))
if os.environ.get('PRETEND_STOP_LOADING'):
    print('error: out of memory while loading', flush=True)
    sys.exit(3)
count = {'n': 0}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/health':
            return self.send(200, {'status': 'ok'}) if time.time() - started > LOAD else self.send(503, {'status': 'loading'})
        self.send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if os.environ.get('PRETEND_FAIL'):
            return self.send(500, {'error': 'boom'})
        if not body.get('messages'):
            return self.send(400, {'error': 'no messages'})
        count['n'] += 1
        self.send(200, {'choices': [{'message': {'role': 'assistant', 'content': 'hello (%d)' % count['n']}}],
                        'usage': {'prompt_tokens': 10, 'completion_tokens': 3}, 'max_tokens_seen': body.get('max_tokens')})
        if count['n'] >= int(os.environ.get('PRETEND_CRASH_AFTER') or 10 ** 9):
            os._exit(1)


print('loaded the pretend model', flush=True)
HTTPServer(('127.0.0.1', port), H).serve_forever()
