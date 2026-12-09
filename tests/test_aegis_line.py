"""The Aegis line: hidden from the public catalogue, its practice data well-formed, and its self-improvement checks."""
import json
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import lines  # noqa: E402
from train_aegis import improve as I  # noqa: E402
from train_aegis import phaethon_data as P  # noqa: E402


class Line(unittest.TestCase):
    def test_hidden_from_the_public(self):
        self.assertNotIn('aegis', [L['id'] for L in lines.catalogue()['lines']])
        self.assertNotIn('aegis', lines.public())
        self.assertIn('aegis', [L['id'] for L in lines.catalogue(hidden=True)['lines']])
        self.assertTrue(all(m['line'] != 'aegis' for m in lines.catalogue()['models']))

    def test_every_model_has_its_words(self):
        for job in lines.FAMILY:
            self.assertTrue(lines.NEW['aegis'][job])
            self.assertTrue(lines.SIZES['aegis'][job])
        self.assertEqual(lines.name('phaethon', 'aegis'), 'Phaethon-Aegis')
        A = lines.LINES['aegis']
        self.assertEqual(A['phaethon']['base'], 'moonshotai/Kimi-K3')
        self.assertEqual(A['code']['brain'], 'zai-org/GLM-5.3')
        self.assertTrue(A['hermes']['gpu'] and lines.LINES['nyx']['hermes']['gpu'])


class Data(unittest.TestCase):
    def test_connector_conversations_are_whole(self):
        r = random.Random(0)
        for _ in range(500):
            tools, msgs = P.mcp_chat(r)
            conv = {'tools': tools, 'messages': [{'role': 'system', 'content': P.SYSTEM}] + msgs}
            self.assertIsNone(P.check(conv))
            for m in msgs:                                       # anything that changes something is said first
                for c in m.get('tool_calls', []):
                    if c['function']['name'].endswith(('write_file', 'create_issue', 'create_event')):
                        self.assertIn('approve', m['content'])

    def test_check_catches_broken_ones(self):
        tools = P.SERVERS['files']
        bad = {'tools': tools, 'messages': [{'role': 'user', 'content': 'x'},
                                            {'role': 'assistant', 'content': '', 'tool_calls': [P.call(1, 'github__list_issues', {'repo': 'a'})]},
                                            {'role': 'tool', 'tool_call_id': 'call_1', 'content': '[]'}, {'role': 'assistant', 'content': 'ok'}]}
        self.assertIn('isn\'t offered', P.check(bad))
        bad['messages'][1]['tool_calls'] = [P.call(1, 'files__read_file', {})]
        self.assertIn('without path', P.check(bad))

    def test_both_formats(self):
        conv = {'kind': 'money', 'tools': [P.SERVERS['files'][1]],
                'messages': [{'role': 'system', 'content': 'old'}, {'role': 'user', 'content': 'q'},
                             {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'files__read_file', 'arguments': {'path': 'a'}}],
                              'reasoning': 'look first'},
                             {'role': 'tool', 'content': 'hi'}, {'role': 'assistant', 'content': 'It says hi.'}]}
        o = P.openai(conv)
        self.assertIsNone(P.check(o))
        self.assertEqual(o['messages'][0]['content'], P.SYSTEM)
        self.assertEqual(o['messages'][2]['reasoning_content'], 'look first')
        s = P.swift(o)
        self.assertEqual([m['role'] for m in s['messages']], ['system', 'user', 'tool_call', 'tool_response', 'assistant'])
        self.assertEqual(json.loads(s['messages'][2]['content']), {'name': 'files__read_file', 'arguments': {'path': 'a'}})


class Improve(unittest.TestCase):
    def test_a_right_answer_is_kept_and_a_wrong_one_isnt(self):
        ts = I.tasks(120, 4)
        for t in ts:
            ref = t['reference']
            self.assertTrue(I.right(t, ref), ref)                  # the conversation a right answer would be
            # a model that answers without using the tools it needed, or with a wrong number, isn't kept
            if t['calls'] or t['need']:
                lazy = [ref[0], {'role': 'assistant', 'content': 'I think it\'s 12345.'}]
                self.assertFalse(I.right(t, lazy))

    def test_the_tasks_world_answers_like_the_conversation(self):
        for t in I.tasks(60, 9):
            for m, nxt in zip(t['reference'], t['reference'][1:]):
                for c in m.get('tool_calls', []):
                    if nxt['role'] == 'tool' and not c['function']['name'].endswith(('write_file', 'create_issue', 'create_event')):
                        self.assertEqual(t['world'].call(c['function']['name'], json.loads(c['function']['arguments'])), nxt['content'])


if __name__ == '__main__':
    unittest.main()


class Gateway(unittest.TestCase):
    """improve.chat against a pretend Aegis gateway that queues Kimi K3 jobs (202, then a job to check)."""

    def serve(self, plan):
        import http.server
        import threading
        seen = self.seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self):
                n = int(self.headers.get('Content-Length') or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                seen.append((self.command, self.path, body))
                code, out = plan.pop(0)
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                if code in (202, 503):
                    self.send_header('Retry-After', '1')
                self.end_headers()
                self.wfile.write(data)
            do_GET = do_POST = reply

        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return 'http://127.0.0.1:%d/aegis/v1' % srv.server_address[1]

    JOB = {'id': 'k3-job-1', 'object': 'chat.completion.job', 'status': 'IN_QUEUE', 'poll': '/aegis/v1/chat/jobs/k3-job-1', 'retry': 1}
    DONE = {'choices': [{'message': {'role': 'assistant', 'content': 'Kimi K3 here.'}}]}

    def test_it_waits_for_a_queued_answer(self):
        url = self.serve([(202, self.JOB), (202, self.JOB), (200, self.DONE)])
        got = I.chat(url, 'aeg_x', 'phaethon-aegis', [{'role': 'user', 'content': 'hi'}], [], wait=60)
        self.assertEqual(got['content'], 'Kimi K3 here.')
        self.assertEqual([(m, p) for m, p, _ in self.seen],
                         [('POST', '/aegis/v1/chat/completions'), ('GET', '/aegis/v1/chat/jobs/k3-job-1'),
                          ('GET', '/aegis/v1/chat/jobs/k3-job-1')])
        self.assertIs(self.seen[0][2]['quick'], False)        # practice never takes the quick stand-in's answer

    def test_a_failed_job_is_asked_again(self):
        url = self.serve([(202, self.JOB), (502, {'error': 'failed'}), (200, self.DONE)])
        import unittest.mock as mock
        with mock.patch('time.sleep'):
            got = I.chat(url, 'aeg_x', 'phaethon-aegis', [{'role': 'user', 'content': 'hi'}], [], wait=60)
        self.assertEqual(got['content'], 'Kimi K3 here.')
        self.assertEqual([m for m, _, _ in self.seen], ['POST', 'GET', 'POST'])


class Endpoint(unittest.TestCase):
    """The API answers for Aegis only as the Aegis endpoint."""

    def load(self, aegis):
        import importlib
        os.environ['HYPERION_AEGIS'] = '1' if aegis else ''
        from serve import handler
        return importlib.reload(handler)

    def tearDown(self):
        os.environ.pop('HYPERION_AEGIS', None)
        self.load(False)

    def test_public_endpoint_doesnt_know_aegis(self):
        h = self.load(False)
        self.assertNotIn('aegis', h.SERVES)
        for do in ('solve', 'quant', 'hermes', 'candidates', 'tools', 'tool', 'sim', 'batch'):
            got = h.handle({'input': {'do': do, 'line': 'aegis'}})
            self.assertIn('error', got)
            self.assertNotIn('Aegis', got['error'])            # not even its name
        with self.assertRaises(ValueError):
            h.models('aegis')

    def test_aegis_endpoint_serves_it(self):
        h = self.load(True)
        self.assertIn('aegis', h.SERVES)
        self.assertEqual(h.handle({'input': {'do': 'solve', 'stops': [[0, 0]]}})['error'][:6], 'stops:')
        with self.assertRaises(ValueError):
            h.models('aegis', version='../../etc')
