"""peachytime, the preloader: it finds a model's files, reads them into memory as fast as the disk goes (only as much as
fits), keeps caches only where they last, and its wakes let go once a request has been answered."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import peachytime as P  # noqa: E402


def folder_with(sizes, link=True):
    d = tempfile.mkdtemp()
    blobs = os.path.join(d, 'blobs')
    os.makedirs(blobs)
    for i, n in enumerate(sizes):
        with open(os.path.join(blobs, 'b%d' % i), 'wb') as f:
            f.write(os.urandom(n))
        if link:
            os.symlink(os.path.join(blobs, 'b%d' % i), os.path.join(d, 'w%d.safetensors' % i))
            os.symlink(os.path.join(blobs, 'b%d' % i), os.path.join(d, 'again-%d.safetensors' % i))   # the same file twice
    with open(os.path.join(d, 'notes.txt'), 'w') as f:
        f.write('not a weight')
    return d


class Preloader(unittest.TestCase):
    def test_weight_files_each_once_biggest_first(self):
        d = folder_with([300, 5000, 40])
        got = P.weight_files(d)
        self.assertEqual([s for _, s in got], [5000, 300, 40])

    def test_it_reads_everything_that_fits(self):
        d = folder_with([3 << 20, 1 << 20, 5000])
        files = P.weight_files(d)
        peach = P.Peach('test', path=os.path.join(d, 'p.json'))
        self.assertEqual(P.prefetch(files, peach, threads=3, chunk=1 << 20, block=1 << 16), (4 << 20) + 5000)
        r = peach.report()
        self.assertEqual(r['progress'], 1.0)
        self.assertEqual(r['stage'], 'reading the weights into memory')
        self.assertEqual(json.load(open(os.path.join(d, 'p.json')))['stage'], r['stage'])
        with mock.patch.object(P, 'memory_available', return_value=2 << 20):     # (not much memory: only what fits)
            self.assertEqual(P.prefetch(files, share=0.8), (1 << 20) + 5000)
        stop = threading.Event()
        stop.set()
        self.assertEqual(P.prefetch(files, stop=stop), 0)

    def test_keep_dir_only_where_it_lasts(self):
        d = tempfile.mkdtemp()
        with mock.patch.dict(os.environ, {'PEACHY_KEEP': d}):
            self.assertEqual(P.keep_dir(), d)
        with mock.patch.dict(os.environ, {'PEACHY_KEEP': ''}):
            self.assertIsNone(P.keep_dir())
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(P.keep_dir(root=d))                  # (not a mounted volume: gone next time)

    def test_vllm_settings(self):
        self.assertEqual(P.graph_sizes(8), [1, 2, 4, 8])
        self.assertEqual(P.graph_sizes(6), [1, 2, 4, 6])
        self.assertEqual(P.graph_sizes(1), [1])
        env, args = P.vllm_settings(6, keep='/vol/peachytime', local=True)
        self.assertEqual(env['VLLM_CACHE_ROOT'], '/vol/peachytime/vllm')
        self.assertEqual(env['HF_HUB_OFFLINE'], '1')
        self.assertEqual(json.loads(args[args.index('--compilation-config') + 1]), {'cudagraph_capture_sizes': [1, 2, 4, 6]})
        env, args = P.vllm_settings(4)
        self.assertNotIn('VLLM_CACHE_ROOT', env)
        self.assertNotIn('HF_HUB_OFFLINE', env)
        with mock.patch.dict(os.environ, {'PEACHY_GRAPHS': '0'}):
            self.assertNotIn('--compilation-config', P.vllm_settings(4)[1])

    def test_snapshot_dir(self):
        root = tempfile.mkdtemp()
        self.assertIsNone(P.snapshot_dir('a/b', roots=[root]))
        snap = os.path.join(root, 'hub', 'models--a--b', 'snapshots', 'x')
        os.makedirs(snap)
        self.assertIsNone(P.snapshot_dir('a/b', roots=[root]))      # (empty: not there yet)
        open(os.path.join(snap, 'config.json'), 'w').close()
        self.assertEqual(P.snapshot_dir('a/b', roots=[root]), snap)

    def test_holds(self):
        h = P.Holds(grace=0.1)
        t0 = time.time()
        self.assertEqual(h.hold(0)['held'], 0)                     # only asking: straight away, even if not ready
        self.assertLess(time.time() - t0, 0.5)
        self.assertEqual(h.hold(1, tick=0.05)['why'], 'time')
        got = {}
        t = threading.Thread(target=lambda: got.update(h.hold(30, tick=0.05)))
        t.start()
        time.sleep(0.3)
        h.served()
        t.join(5)
        self.assertEqual(got['why'], 'a request was answered')
        self.assertEqual(P.wake_input(10 ** 9), {'do': 'peachytime', 'hold': P.MOST_HOLD})

    def test_peach_stages(self):
        p = P.Peach('x', path=os.path.join(tempfile.mkdtemp(), 'p.json'))
        p.stage('finding the model')
        p.stage('loading into the GPUs')
        p.ready()
        r = p.report()
        self.assertTrue(r['ready'])
        self.assertEqual([s['stage'] for s in r['stages']], ['finding the model', 'loading into the GPUs'])
        self.assertIn('seconds', r['stages'][0])
        p.fail('boom')
        self.assertEqual(p.report()['error'], 'boom')


if __name__ == '__main__':
    unittest.main()
