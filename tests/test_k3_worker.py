"""Phaethon-Aegis's Kimi K3 worker looks after itself: it waits for the model, restarts it when it crashes, and asks
RunPod for a new machine when it can't recover (against a pretend llama.cpp server)."""
import os
import socket
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from serve.k3 import handler as K  # noqa: E402

PRETEND = [sys.executable, os.path.join(HERE, 'pretend_llama.py')]


def free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Worker(unittest.TestCase):
    def server(self, **env):
        srv = K.Server(model='/models/k3.gguf', port=free_port())
        srv.command = lambda: PRETEND + ['-m', srv.model, '--port', str(srv.port)]
        self.env = mock.patch.dict(os.environ, {k: str(v) for k, v in env.items()})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(lambda: srv.proc and srv.proc.poll() is None and srv.proc.kill())
        return srv

    def test_a_request_is_answered_with_its_limits(self):
        srv = self.server()
        out = K.answer({'input': {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 10 ** 9, 'evil': 1}}, srv)
        self.assertEqual(out['choices'][0]['message']['content'], 'hello (1)')
        self.assertEqual(out['max_tokens_seen'], K.MOST_TOKENS)
        self.assertEqual(out['timing']['attempts'], 1)
        self.assertTrue(K.answer({'input': {'do': 'health'}}, srv)['ok'])

    def test_bad_requests_say_why_without_retrying(self):
        srv = self.server()
        self.assertIn('messages', K.answer({'input': {}}, srv)['error'])
        self.assertIn('messages', K.answer({'input': {'messages': 'hi'}}, srv)['error'])

    def test_a_crash_is_restarted_and_the_request_still_answered(self):
        srv = self.server(PRETEND_CRASH_AFTER=1)
        msg = {'input': {'messages': [{'role': 'user', 'content': 'hi'}]}}
        self.assertNotIn('error', K.answer(msg, srv))                # (and then the pretend server dies)
        out = K.answer(msg, srv)
        self.assertNotIn('error', out)
        self.assertEqual(srv.restarts, 1)

    def test_a_model_that_keeps_failing_gets_a_new_machine(self):
        srv = self.server(PRETEND_FAIL=1)
        out = K.answer({'input': {'messages': [{'role': 'user', 'content': 'hi'}]}}, srv)
        self.assertIn('failed twice', out['error'])
        self.assertTrue(out['refresh_worker'])

    def test_a_model_that_cant_load_gets_a_new_machine(self):
        srv = self.server(PRETEND_STOP_LOADING=1)
        out = K.answer({'input': {'messages': [{'role': 'user', 'content': 'hi'}]}}, srv)
        self.assertIn('stopped while loading', out['error'])
        self.assertTrue(out['refresh_worker'])

    def test_finding_the_weights(self):
        root = tempfile.mkdtemp()
        snap = os.path.join(root, 'snapshots', 'abc', K.QUANT)
        os.makedirs(snap)
        for i in (2, 1):
            open(os.path.join(snap, 'Kimi-K3-%s-0000%d-of-00015.gguf' % (K.QUANT, i)), 'w').close()
        self.assertTrue(K.find_model([os.path.join(root, 'snapshots', '*')]).endswith('-00001-of-00015.gguf'))
        with mock.patch.dict(os.environ, {'K3_NO_DOWNLOAD': '1'}), self.assertRaises(RuntimeError):
            K.find_model([os.path.join(root, 'nowhere')])


if __name__ == '__main__':
    unittest.main()
