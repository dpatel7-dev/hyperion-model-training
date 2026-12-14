"""Lambda: the teacher stage (Kimi K3.1 Pro teaches on 8 B300s) and the students (six models on one B300)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'vendor'))
from common import lines  # noqa: E402


def in_lambda(code):
    """Run Python with HYPERION_LINE=lambda (the studio and the stages read the line when they're imported)."""
    env = dict(os.environ, HYPERION_LINE='lambda', HYPERION_STATUS=tempfile.mkdtemp())
    r = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise AssertionError(r.stderr[-2000:])
    return r.stdout


class EuclidTasks(unittest.TestCase):
    def test_every_kind_has_a_check_that_can_be_measured(self):
        from train_lambda import euclid_tasks as E
        ts = E.make(600)
        self.assertEqual(len(ts), 600)
        self.assertEqual(len({t['id'] for t in ts}), 600)
        self.assertEqual({t['id'].split('-', 2)[2] for t in ts}, {k.__name__ for k in E.KINDS})
        for t in ts:
            self.assertEqual(len(t['expect']['size']), 3, t)
            self.assertTrue(all(x > 0 for x in t['expect']['size']), t)
            self.assertTrue(t['expect']['on_bed'])
            self.assertIn('pieces', t['expect'])
            self.assertTrue(t['ref'])
            self.assertNotIn('check', t['task'].lower())                  # (the person's words, never the check)

    def test_the_same_seed_makes_the_same_tasks(self):
        from train_lambda import euclid_tasks as E
        self.assertEqual(E.make(40, seed=3), E.make(40, seed=3))
        self.assertNotEqual(E.make(40, seed=3), E.make(40, seed=4))

    @unittest.skipUnless(shutil.which('openscad'), 'OpenSCAD isn\'t installed here (CI has it)')
    def test_each_kinds_reference_model_passes_its_own_check(self):
        from euclid.workspace import Workspace
        from train_lambda import euclid_tasks as E
        for t in E.make(len(E.KINDS) * 2, seed=7):
            ws = Workspace(tempfile.mkdtemp(), t['task'])
            ws.write('ref.scad', t['ref'], why='the reference model')
            s = ws.check('ref.scad', t['expect'])
            self.assertTrue(s['passed'], '%s: %s\n%s' % (t['id'], s.get('results'), t['ref']))


class Teacher(unittest.TestCase):
    def test_it_stops_teaching_in_time_to_save_under_its_money_stop(self):
        from train_lambda import teacher
        t0 = 1000.0
        # $74.32 an hour, $260 at most, $4 spent before: about 3.4 hours, less the time to save
        by_money = teacher.deadline(t0, 4, 74.32, 260, 10)
        self.assertAlmostEqual((by_money - t0) / 3600, (260 - 4) / 74.32 - teacher.SAVE_ROOM, places=3)
        self.assertEqual(teacher.deadline(t0, 4, 74.32, 260, 2.0), t0 + 2 * 3600)          # (the planned hours, if sooner)
        self.assertEqual(teacher.deadline(t0, 300, 74.32, 260, 3.0), t0)                   # (already over: stop now)
        T = lines.get('lambda')['teacher']
        self.assertLess(T['price'] * (T['hours'] + teacher.SAVE_ROOM), T['most'])

    def test_kimi_is_served_across_all_eight_gpus(self):
        from train_lambda import kimi
        cmd = kimi.command()
        self.assertEqual(cmd[:3], ['vllm', 'serve', 'moonshotai/Kimi-K3.1-Pro'])
        self.assertEqual(cmd[cmd.index('--tensor-parallel-size') + 1], '8')
        self.assertEqual(cmd[cmd.index('--served-model-name') + 1], 'kimi')
        self.assertIn('kimi_k3', cmd)
        self.assertEqual(kimi.how(False), {'chat_template_kwargs': {'thinking': False}})   # (until probe finds otherwise)

    def test_euclid_runs_are_learned_from_without_the_check(self):
        from train_lambda.practice_euclid import plain
        msgs = [{'role': 'system', 'content': 'You are Euclid'},
                {'role': 'user', 'content': 'A 20 mm cube.\n\nIt has to pass this check: {...}'},
                {'role': 'assistant', 'content': '', 'reasoning': 'hmm', 'tool_calls': [
                    {'id': 'a', 'type': 'function', 'function': {'name': 'write_scad', 'arguments': '{"name": "c.scad", "text": "cube(20);"}'}}]},
                {'role': 'tool', 'tool_call_id': 'a', 'name': 'write_scad', 'content': 'Saved c.scad (version 1).'}]
        row = plain(msgs, 'A 20 mm cube.', [{'type': 'function', 'function': {'name': 'write_scad'}}])
        self.assertEqual(row['messages'][1]['content'], 'A 20 mm cube.')
        self.assertEqual(row['messages'][2]['tool_calls'][0]['function']['arguments'], {'name': 'c.scad', 'text': 'cube(20);'})
        self.assertNotIn('reasoning', row['messages'][2])
        bad = [msgs[0], msgs[1], {'role': 'assistant', 'tool_calls': [{'function': {'name': 'x', 'arguments': '{oops'}}]}]
        self.assertIsNone(plain(bad, 'x', []))


class Fetching(unittest.TestCase):
    def setUp(self):
        from train_lambda import fetch
        self.fetch = fetch
        self.was = fetch.HERE
        fetch.HERE = tempfile.mkdtemp()

    def tearDown(self):
        self.fetch.HERE = self.was

    def test_the_teacher_uploads_each_models_work_and_a_report(self):
        made, sent = [], []

        class Api:
            def create_repo(self, rid, private=False, exist_ok=False):
                made.append((rid, private))

            def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=''):
                sent.append((repo_id, path_in_repo))
        p = self.fetch.local('code')
        os.makedirs(os.path.dirname(p))
        open(p, 'w').write('{"messages": []}\n')
        out = self.fetch.upload({'counts': {'code': 1}}, api=Api())
        self.assertEqual(made, [('dpateldev7/hyperion-lambda', True)])                     # (private)
        self.assertEqual(sorted(sent), [('dpateldev7/hyperion-lambda', 'teacher/code-practice.jsonl'),
                                        ('dpateldev7/hyperion-lambda', 'teacher/report.json')])
        self.assertEqual(out, ['teacher/code-practice.jsonl', 'teacher/report.json'])

    def test_the_students_get_it_back_where_each_model_looks(self):
        src = tempfile.mkdtemp()

        def download(repo_id, filename, token=None):
            if 'euclid' in filename:
                raise OSError('not there')
            p = os.path.join(src, filename.replace('/', '_'))
            open(p, 'w').write('{}\n')
            return p
        got = self.fetch.teacher_data(download=download)
        self.assertEqual(got, ['phaethon', 'code'])
        self.assertTrue(os.path.exists(os.path.join(self.fetch.HERE, 'out-lambda', 'phaethon', 'data', 'general.jsonl')))
        self.assertTrue(os.path.exists(os.path.join(self.fetch.HERE, 'out-lambda', 'code', 'practice.jsonl')))


class PhaethonLambda(unittest.TestCase):
    def test_practice_is_put_in_the_shape_the_27b_reads(self):
        from train_lambda.character import CHARACTER
        from train_lambda.phaethon import convert
        row = {'kind': 'money', 'tools': [{'type': 'function', 'function': {'name': 'calc'}}],
               'messages': [{'role': 'system', 'content': 'You are Phaethon.'}, {'role': 'user', 'content': 'Split $90 three ways'},
                            {'role': 'assistant', 'content': '', 'reasoning': 'a sum', 'tool_calls': [{'name': 'calc', 'arguments': {'expr': '90/3'}}]},
                            {'role': 'tool', 'content': '30'}, {'role': 'assistant', 'content': '$30 each.'}]}
        got = convert(row)
        self.assertTrue(got['messages'][0]['content'].startswith('You are Phaethon.'))
        self.assertEqual(got['messages'][0]['content'].count(CHARACTER), 1)
        call = got['messages'][2]['tool_calls'][0]
        self.assertEqual(call['type'], 'function')
        self.assertEqual(call['function'], {'name': 'calc', 'arguments': {'expr': '90/3'}})
        self.assertEqual(got['messages'][2]['reasoning_content'], 'a sum')
        self.assertNotIn('reasoning', got['messages'][2])
        self.assertEqual(convert(got)['messages'][0]['content'].count(CHARACTER), 1)       # (once, however often)
        self.assertIsNone(convert({'messages': [{'role': 'user', 'content': 'hi'}]}))        # (nothing it said)

    def test_the_character_is_in_the_catalogue_free_text(self):
        from train_lambda.character import CHARACTER, with_character
        self.assertIn('Honest about what you don\'t know', CHARACTER)
        self.assertEqual(with_character(''), CHARACTER)
        self.assertNotIn('aegis', CHARACTER.lower())


class Students(unittest.TestCase):
    def test_the_studio_has_six_and_saves_each_big_one_to_its_own_repo(self):
        out = json.loads(in_lambda('''
import json, studio
print(json.dumps({"order": studio.ORDER, "saved": studio.SAVED, "taught": studio.TAUGHT, "big": studio.BIG,
                  "euclid": studio.JOBS["euclid"]["folders"], "phaethon": studio.JOBS["phaethon"]["folders"],
                  "hints": sorted(studio.HINT)}))'''))
        self.assertEqual(out['order'], ['kepler', 'phaethon', 'orion', 'hermes', 'code', 'euclid'])
        self.assertEqual(set(out['saved']), set(out['order']))
        self.assertTrue(out['taught'] and out['big'])
        self.assertEqual(out['euclid'][0][1:], ['', 'euclid'])
        self.assertEqual(out['phaethon'][0][1:], ['', 'phaethon'])
        self.assertEqual(out['hints'], sorted(out['order']))

    def test_the_learner_knows_each_big_one(self):
        out = in_lambda('''
from train_code import learn
print(learn._job(["--job", "euclid"]), learn._job([]), sorted(learn.WHAT), learn._stages("euclid"), learn._stages("phaethon")[-1])''')
        self.assertIn("euclid code ['code', 'euclid', 'phaethon'] ['from the teacher', 'waiting for the GPU', 'learning'] check", out)

    def test_quant_and_solver_start_from_the_line_before(self):
        from common import buildoff
        self.assertIn('kepler/quant.pt', buildoff.need('kepler', 'lambda'))
        self.assertIn('orion/solver.pt', buildoff.need('orion', 'lambda'))
        self.assertNotIn('kepler/quant.pt', buildoff.need('kepler', 'aether'))
        L, A = lines.LINES['lambda'], lines.LINES['aegis']
        self.assertEqual(L['kepler']['config'], A['kepler']['config'])                    # (the same sizes, so they fit)
        for k in ('dim', 'layers', 'heads'):
            self.assertEqual(L['kepler']['quant'][k], A['kepler']['quant'][k])
            self.assertEqual(L['orion']['solver'][k], A['orion']['solver'][k])
        self.assertEqual(L['hermes']['hidden'], A['hermes']['hidden'])

    def test_phaethon_code_learns_only_and_leaves_nothing_running(self):
        out = in_lambda('''
import os, tempfile, types
from train_code import all as A
from train_lambda import fetch
fetch.teacher_data = lambda job=None, **k: []          # (nothing on Hugging Face)
a = types.SimpleNamespace(out=tempfile.mkdtemp())
print(A.taught(a, ["from the teacher", "waiting for the GPU", "learning"]))''')
        self.assertEqual(out.strip(), '1')                                                 # (nothing to learn from: it says so)

    def test_the_big_ones_take_turns_on_the_gpu(self):
        from common.gpulock import turn
        root = tempfile.mkdtemp()
        order = []
        with turn('27b', root=root):
            t = threading.Thread(target=lambda: (turn('27b', root=root).__enter__(), order.append('second')))
            t.start()
            time.sleep(1.0)
            order.append('first done')
        t.join(15)
        self.assertEqual(order, ['first done', 'second'])


class Serving(unittest.TestCase):
    def test_one_worker_serves_the_three_and_max_mode_is_kimi(self):
        import importlib
        h = importlib.import_module('serve.llm.handler')
        P = h.PRESETS
        self.assertEqual(sorted(P['lambda-27b']['lora']), ['euclid-lambda', 'phaethon-code-lambda', 'phaethon-lambda'])
        self.assertEqual(P['kimi-k3.1-pro']['model'], 'moonshotai/Kimi-K3.1-Pro')
        self.assertEqual(P['kimi-k3.1-pro']['gpus'], 8)


if __name__ == '__main__':
    unittest.main()
