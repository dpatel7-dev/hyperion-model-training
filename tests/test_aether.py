"""Aether builds off Nyx (every model the same size, so Nyx's weights fit), Aether-LTS keeps Aether 1.0's files for good,
Aegis trains in about $200-500 and stops itself before $950, and the API answers with the newest trained line."""
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import buildoff, lines  # noqa: E402


class Lines(unittest.TestCase):
    def test_aether_is_trained_and_the_api_uses_it(self):
        self.assertEqual(lines.LINES['nyx']['status'], 'trained')
        self.assertEqual(lines.LINES['aether']['status'], 'trained')
        self.assertEqual(lines.latest(), 'aether')
        self.assertEqual([l['id'] for l in lines.catalogue()['lines']], ['primal', 'nyx', 'aether', 'aether-lts', 'lambda'])
        self.assertNotIn('aegis', [l['id'] for l in lines.catalogue()['lines']])

    def test_aether_is_nyx_sized_so_it_can_start_from_nyx(self):
        A, N = lines.LINES['aether'], lines.LINES['nyx']
        self.assertEqual(A['builds_off'], 'nyx')
        self.assertEqual(A['kepler']['config'], N['kepler']['config'])
        self.assertEqual(A['kepler']['trader']['hidden'], N['kepler']['trader']['hidden'])
        self.assertEqual(A['hermes']['hidden'], N['hermes']['hidden'])
        self.assertEqual(A['hermes']['skills'], N['hermes']['skills'])
        for k in ('routes', 'crews'):
            self.assertEqual(A['orion'][k]['hidden'], N['orion'][k]['hidden'])
        self.assertEqual((A['phaethon']['base'], A['phaethon']['rank']), (N['phaethon']['base'], N['phaethon']['rank']))
        self.assertEqual((A['code']['brain'], A['code']['rank']), (N['code']['brain'], N['code']['rank']))
        self.assertGreater(A['orion']['crews']['company']['jobs'][1], N['orion']['crews']['company']['jobs'][1])

    def test_aether_lts_is_aether_one_point_oh_kept_as_it_is(self):
        L = lines.LINES['aether-lts']
        self.assertEqual(L['revision'], 'aether-1.0')
        self.assertEqual(L['lts']['of'], 'aether')
        self.assertEqual(L['hf'], lines.LINES['aether']['hf'])
        self.assertNotIn('builds_off', L)
        self.assertEqual(lines.name('phaethon', 'aether-lts'), 'Phaethon-Aether-LTS')
        self.assertIn('the same answers', lines.NEW['aether-lts']['kepler'][0])

    def test_aegis_aims_at_200_to_500_and_stops_before_1000(self):
        A = lines.LINES['aegis']
        self.assertEqual(A['aim'], [200, 500])
        self.assertLess(A['most'], 1000)
        low, high = (float(x) for x in A['hours'].split('-'))
        self.assertLessEqual(high * A['price'], A['most'])         # even the long end stays under the stop
        self.assertEqual(A['phaethon']['k3']['gpus'], 8)           # the full Kimi K3, on 8 B300s
        self.assertEqual(A['phaethon']['k3']['worker'], 'serve/llm')
        self.assertTrue(A['hidden'])


class BuildOff(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.old = os.getcwd()
        os.chdir(self.d)
        self.addCleanup(os.chdir, self.old)
        self.env = mock.patch.dict(os.environ, {'HYPERION_LINE': 'aether'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def put(self, rel, data=b'x'):
        os.makedirs(os.path.dirname(rel), exist_ok=True)
        with open(rel, 'wb') as f:
            f.write(data)

    def test_it_copies_what_nyx_left_on_this_pod(self):
        self.put('out-nyx/orion/orion.npz', b'routes')
        self.put('out-nyx/orion/crew.npz', b'crews')
        self.assertEqual(buildoff.source(), 'nyx')
        top = buildoff.ensure('orion', fetch=lambda **k: self.fail('nothing to download'))
        with open(os.path.join(top, 'orion', 'crew.npz'), 'rb') as f:
            self.assertEqual(f.read(), b'crews')
        self.assertEqual(buildoff.start_file('orion', 'orion.npz'), os.path.join('out-aether', 'start', 'orion', 'orion.npz'))

    def test_it_downloads_the_rest_from_hugging_face(self):
        asked = []

        def fetch(**k):
            asked.append(k)
            for rel in k.get('allow_patterns') or []:
                self.put(os.path.join(k['local_dir'], rel))
            if 'allow_patterns' not in k:
                self.put(os.path.join(k['local_dir'], 'adapter_config.json'), b'{"r": 32}')
        buildoff.ensure('kepler', fetch=fetch)
        self.assertEqual(asked[0]['repo_id'], 'dpateldev7/hyperion-nyx')
        self.assertIn('kepler/kepler.hyp.npz', asked[0]['allow_patterns'])
        buildoff.ensure('code', fetch=fetch)
        self.assertEqual(asked[-1]['repo_id'], 'dpateldev7/phaethon-code-nyx')
        self.assertTrue(buildoff.start_file('code', 'lora/adapter_config.json'))
        n = len(asked)
        buildoff.ensure('kepler', fetch=fetch)                     # (got already: nothing more to fetch)
        self.assertEqual(len(asked), n)

    def test_an_update_builds_off_the_saved_aether_not_this_folder(self):
        self.put('out-aether/hermes/hermes-home.npz', b'this run')
        asked = []
        with mock.patch.dict(os.environ, {'HYPERION_FROM': 'aether'}):
            buildoff.ensure('hermes', fetch=lambda **k: asked.append(k))
        self.assertEqual(asked[0]['repo_id'], 'dpateldev7/hyperion-aether')

    def test_a_line_that_starts_from_nothing(self):
        with mock.patch.dict(os.environ, {'HYPERION_LINE': 'nyx'}):
            self.assertIsNone(buildoff.ensure('kepler', fetch=lambda **k: self.fail('no')))
            self.assertIsNone(buildoff.start_file('kepler', 'kepler.hyp.npz'))

    def test_keplers_weights_come_back_from_its_export(self):
        w = np.random.default_rng(1).normal(size=(6, 4)).astype(np.float32)
        s = np.abs(w).max(axis=0) / 127.0
        q = np.clip(np.round(w / s), -127, 127).astype(np.int8)
        path = os.path.join(self.d, 'k.hyp.npz')
        np.savez(path, **{'__cfg__': json.dumps({'dim': 4}), '__extra__': '{}', '0.q': q, '0.q.s': s.astype(np.float32),
                          'norm': np.ones(4, np.float32)})
        got, cfg = buildoff.kepler_weights(path)
        self.assertEqual(cfg, {'dim': 4})
        self.assertEqual(sorted(got), ['0.q', 'norm'])
        self.assertLess(np.abs(got['0.q'] - w).max(), s.max())      # within one step of each column's scale


class Guard(unittest.TestCase):
    def test_it_counts_running_time_not_stopped_time(self):
        from tools import guard
        st = {'price': 10.0}
        self.assertEqual(guard.tick(st, 1000.0, every=60), 0)
        guard.tick(st, 1060.0, every=60)
        self.assertAlmostEqual(st['seconds'], 60)
        guard.tick(st, 1060.0 + 86400, every=60)                    # the pod was stopped for a day: not counted
        self.assertAlmostEqual(st['seconds'], 180)
        self.assertEqual(st['spent'], 0.5)

    def _done(self, states, saver='done'):
        from tools import guard
        with mock.patch.object(guard.studio, 'job_state', side_effect=lambda j, *a: (states.get(j, 'new'), {})), \
                mock.patch.object(guard.studio, 'saver_state', return_value={'state': saver}):
            return guard.everything_done(), guard.unfinished()

    def test_it_waits_for_phaethon_code_too(self):
        four = {'kepler': 'done', 'phaethon': 'done', 'orion': 'done', 'hermes': 'done'}
        self.assertEqual(self._done(dict(four, code='running'), saver='watching'), (False, []))
        self.assertEqual(self._done(dict(four, code='ready')), (True, []))
        self.assertEqual(self._done(dict(four, code='failed')), (True, ['code']))      # nothing left running: stop, and say so

    def test_a_pod_that_only_trains_code_doesnt_wait_for_the_rest(self):
        self.assertEqual(self._done({'code': 'running'}, saver='watching'), (False, []))
        self.assertEqual(self._done({'code': 'ready'}), (True, []))
        self.assertEqual(self._done({}), (False, []))                                 # nothing started yet
        self.assertEqual(self._done({'code': 'ready'}, saver='saving'), (False, []))  # not saved yet

    def test_it_stops_the_pod_with_runpodctl(self):
        from tools import guard
        ran = []
        st = {}
        with mock.patch.dict(os.environ, {'RUNPOD_POD_ID': 'pod123'}), \
                mock.patch('subprocess.run', side_effect=lambda cmd, **k: ran.append(cmd) or types.SimpleNamespace(returncode=0)):
            self.assertTrue(guard.stop_pod(st))
        self.assertEqual(ran[0], ['runpodctl', 'stop', 'pod', 'pod123'])
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(guard.stop_pod(st))
            self.assertIn('stop this machine yourself', st['note'])


class Releases(unittest.TestCase):
    def test_tags_are_made_once_and_never_moved(self):
        from tools import lts
        made = []

        class Api:
            def __init__(self, have=()):
                self.have = list(have)

            def list_repo_refs(self, rid):
                return types.SimpleNamespace(tags=[types.SimpleNamespace(name=t) for t in self.have])

            def create_tag(self, rid, tag, tag_message=''):
                made.append((rid, tag))
        out = lts.tag('aether', '1.0', api=Api())
        self.assertEqual(sorted(made), [('dpateldev7/hyperion-aether', 'aether-1.0'), ('dpateldev7/phaethon-aether', 'aether-1.0'),
                                        ('dpateldev7/phaethon-code-aether', 'aether-1.0')])
        made.clear()
        out = lts.tag('aether', '1.0', api=Api(['aether-1.0']))
        self.assertEqual(made, [])
        self.assertTrue(all('left as it is' in w for _, w in out))


class Serving(unittest.TestCase):
    def test_lts_files_are_always_the_tagged_ones_and_it_says_how_waking_goes(self):
        from serve import handler
        got = []
        with tempfile.TemporaryDirectory() as keep, mock.patch.object(handler, 'KEEP', keep):
            handler.files('aether-lts', fetch=lambda **k: got.append(k) or os.makedirs(os.path.join(k['local_dir'], 'x'), exist_ok=True))
            handler.files('aether', fetch=lambda **k: got.append(k) or os.makedirs(os.path.join(k['local_dir'], 'x'), exist_ok=True))
        self.assertEqual(got[0]['revision'], 'aether-1.0')
        self.assertEqual(got[0]['repo_id'], 'dpateldev7/hyperion-aether')
        self.assertNotIn('revision', got[1])
        out = handler.handle({'input': {'do': 'peachytime'}})
        self.assertIn('stage', out)
        self.assertFalse(out['ready'])                               # (nothing loaded here yet)
        t0 = time.time()
        handler.handle({'input': {'do': 'health'}})
        self.assertLess(time.time() - t0, 2)                          # asking never waits



class Hidden(unittest.TestCase):
    def test_the_public_catalogue_never_says_aegis(self):
        self.assertNotIn('aegis', json.dumps(lines.catalogue()).lower())
        self.assertIn('aegis', json.dumps(lines.catalogue(hidden=True)).lower())


if __name__ == '__main__':
    unittest.main()
