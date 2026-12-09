"""The language-model worker (serve/llm) looks after itself and wakes fast: it loads in the background and says how far
it's got, restarts a crashed model, asks RunPod for a new machine when it can't recover, keeps a worker awake for a
wake, and builds the right command for each model (against a pretend model server)."""
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import peachytime  # noqa: E402
from serve.llm import handler as K  # noqa: E402

PRETEND = [sys.executable, os.path.join(HERE, 'pretend_llama.py')]
CHAT = {'input': {'messages': [{'role': 'user', 'content': 'hi'}]}}


def free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Worker(unittest.TestCase):
    def setUp(self):
        self.peach = mock.patch.object(K, 'PEACH', peachytime.Peach('test', path=os.path.join(tempfile.mkdtemp(), 'p.json')))
        self.peach.start()
        self.addCleanup(self.peach.stop)

    def server(self, **env):
        srv = K.Server(port=free_port(), engine='llama')
        srv.model_arg = '/models/k3.gguf'                          # (found already: the pretend server needs no files)
        srv.command = lambda: PRETEND + ['-m', srv.model_arg, '--port', str(srv.port)]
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
        self.assertNotIn('error', K.answer(CHAT, srv))              # (and then the pretend server dies)
        out = K.answer(CHAT, srv)
        self.assertNotIn('error', out)
        self.assertEqual(srv.restarts, 1)

    def test_a_model_that_keeps_failing_gets_a_new_machine(self):
        srv = self.server(PRETEND_FAIL=1)
        out = K.answer(CHAT, srv)
        self.assertIn('failed twice', out['error'])
        self.assertTrue(out['refresh_worker'])

    def test_a_model_that_cant_load_gets_a_new_machine(self):
        srv = self.server(PRETEND_STOP_LOADING=1)
        out = K.answer(CHAT, srv)
        self.assertIn('stopped while loading', out['error'])
        self.assertTrue(out['refresh_worker'])
        self.assertEqual(K.answer({'input': {'do': 'peachytime'}}, srv)['stage'], 'failed')

    def test_it_loads_in_the_background_and_says_how_far_it_has_got(self):
        srv = self.server(PRETEND_LOAD=1.5)
        threading.Thread(target=K._boot, args=(srv,), daemon=True).start()
        time.sleep(0.4)
        now = K.answer({'input': {'do': 'peachytime'}}, srv)       # (hold 0: just how it's going, straight away)
        self.assertFalse(now['ready'])
        self.assertEqual(now['stage'], 'loading into the GPUs')
        out = K.answer(CHAT, srv)                                   # waits for it, then answers
        self.assertNotIn('error', out)
        self.assertIsNotNone(out['timing']['ready_after'])
        self.assertTrue(K.answer({'input': {'do': 'peachytime'}}, srv)['ready'])
        self.assertEqual(srv.restarts, 0)                           # (waiting for a loading model never restarts it)

    def test_a_wake_keeps_it_awake_until_a_request_is_answered(self):
        srv = self.server()
        with mock.patch.object(K, 'HOLDS', peachytime.Holds(grace=0.2)):
            got = {}
            t = threading.Thread(target=lambda: got.update(K.answer({'input': {'do': 'peachytime', 'hold': 60}}, srv)))
            t0 = time.time()
            t.start()
            time.sleep(2.5)
            self.assertTrue(t.is_alive())                           # still holding
            self.assertEqual(K.HOLDS.held, 1)
            K.answer(CHAT, srv)                                     # someone asked: the hold lets go
            t.join(10)
            self.assertFalse(t.is_alive())
            self.assertLess(time.time() - t0, 10)
            self.assertTrue(got['ready'])
            self.assertEqual(got['why'], 'a request was answered')

    def test_too_few_gpus_says_so_and_keeps_the_machine(self):
        srv = K.Server(port=free_port(), engine='vllm')
        with mock.patch.object(K, 'gpus_here', return_value=4), mock.patch.object(K, 'GPUS', 8):
            out = K.answer(CHAT, srv)
        self.assertIn('8 GPUs per worker', out['error'])
        self.assertNotIn('refresh_worker', out)

    def test_it_finds_cached_models_and_reads_them_ahead(self):
        root = tempfile.mkdtemp()
        snap = os.path.join(root, 'hub', 'models--moonshotai--Kimi-K3', 'snapshots', 'abc')
        blobs = os.path.join(root, 'hub', 'models--moonshotai--Kimi-K3', 'blobs')
        os.makedirs(snap)
        os.makedirs(blobs)
        for i in range(3):
            with open(os.path.join(blobs, 'b%d' % i), 'wb') as f:
                f.write(os.urandom(1000 + i))
            os.symlink(os.path.join(blobs, 'b%d' % i), os.path.join(snap, 'model-%05d.safetensors' % i))
        with open(os.path.join(snap, 'config.json'), 'w') as f:
            f.write('{}')
        srv = K.Server(port=free_port(), engine='vllm')
        with mock.patch.object(peachytime, 'CACHE_ROOTS', (root,)), mock.patch.object(K, 'gpus_here', return_value=8), \
                mock.patch.object(peachytime, 'keep_dir', return_value=None), mock.patch.object(K, 'MODEL', 'moonshotai/Kimi-K3'):
            srv.prepare()
        self.assertEqual(srv.model_arg, snap)
        self.assertEqual(sorted(s for _, s in srv.files), [1000, 1001, 1002])
        self.assertEqual(srv.env['HF_HUB_OFFLINE'], '1')            # (everything is here: no checks with Hugging Face)
        self.assertEqual(peachytime.prefetch(srv.files), 3003)
        cmd = srv.command()
        self.assertEqual(cmd[:3], ['vllm', 'serve', snap])
        for want in (['--tensor-parallel-size', '8'], ['--tool-call-parser', 'kimi_k3'], ['--max-num-seqs', str(K.SLOTS)],
                     ['--served-model-name', 'kimi-k3']):
            i = cmd.index(want[0])
            self.assertEqual(cmd[i:i + 2], want)
        self.assertIn('--compilation-config', cmd)

    def test_every_preset_makes_sense(self):
        for name, p in K.PRESETS.items():
            self.assertIn(p['engine'], ('vllm', 'llama'), name)
            self.assertGreaterEqual(p['gpus'], 1)
            self.assertTrue(p['about'])
        self.assertEqual(K.PRESETS['kimi-k3']['gpus'], 8)          # the full Kimi K3, on 8 B300s


if __name__ == '__main__':
    unittest.main()
