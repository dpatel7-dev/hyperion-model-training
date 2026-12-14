"""The lines (Primal, Nyx), the sim, the RunPod API's handler and client, and Phaethon-Code-Nyx's practice tasks.
Numpy only (the PyTorch parts are in test_nyx_torch.py)."""
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from common.paths import repo  # noqa: E402

repo('kepler'), repo('hermes'), repo('orion')


def pretend_models(folder):
    """Trained files with untrained weights, laid out like the Hugging Face repo (what the sim and the API read)."""
    from hermes.policy import Pilot
    from hermes.skills import SKILLS, sizes
    from kepler.trader import LONG, SHORT, Trader
    from orion.crew import Crew
    for sub in ('hermes', 'orion', 'kepler'):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    for s in SKILLS:
        Pilot(sizes(s)).save(os.path.join(folder, 'hermes', 'hermes-%s.npz' % s), {'skill': s})
    Crew().save(os.path.join(folder, 'orion', 'crew.npz'), {'kind': 'crew'})
    Trader(LONG).save(os.path.join(folder, 'kepler', 'trader-base.npz'))
    Trader(SHORT).save(os.path.join(folder, 'kepler', 'trader-base-short.npz'))


class Lines(unittest.TestCase):
    def test_names_and_folders(self):
        self.assertEqual(lines.name('kepler', 'primal'), 'Kepler-Primal')
        self.assertEqual(lines.name('code', 'nyx'), 'Phaethon-Code-Nyx')
        self.assertEqual(lines.model_id('phaethon', 'nyx'), 'phaethon-nyx')
        self.assertEqual(lines.out('kepler', 'primal'), os.path.join('out', 'kepler'))   # Primal's files stay where they were
        self.assertEqual(lines.out('kepler', 'nyx'), os.path.join('out-nyx', 'kepler'))
        cat = lines.catalogue()
        self.assertEqual(len(cat["models"]), sum(len(lines.families(l)) for l in lines.public()))   # (Aegis is hidden)
        self.assertEqual({m["line"] for m in cat["models"]}, set(lines.public()))

    def test_primal_is_as_it_was_and_nyx_is_bigger(self):
        P, N = lines.LINES['primal'], lines.LINES['nyx']
        self.assertEqual((P['kepler']['steps'], P['kepler']['config'], P['phaethon']['base']), (30000, 'base', 'Qwen/Qwen3-1.7B'))
        self.assertEqual((P['hermes']['generations'], P['orion']['routes']['hidden'], P['kepler']['trader']['hidden']), (600, 32, 32))
        self.assertGreater(N['kepler']['steps'], P['kepler']['steps'])
        self.assertGreater(N['orion']['routes']['hidden'], P['orion']['routes']['hidden'])
        self.assertGreater(N['kepler']['trader']['hidden'], P['kepler']['trader']['hidden'])
        self.assertEqual(N['phaethon']['base'], 'Qwen/Qwen3-8B')
        self.assertTrue(N['code']['learn'] and not P['code']['learn'])
        self.assertEqual(P['hermes']['skills'], ['home', 'battery', 'robot', 'sorting', 'lander'])
        self.assertEqual(N['hermes']['skills'][-2:], ['ev', 'building'])                  # Nyx's add-ons
        self.assertIsNone(P['orion']['crews']['company'])
        self.assertGreaterEqual(N['orion']['crews']['company']['people'][1], 30)         # company-sized days
        for lid in lines.LINES:
            for job in lines.FAMILY:
                self.assertTrue(lines.NEW[lid][job], (lid, job))                          # the model pages say what's new
        with open(os.path.join(HERE, 'train_kepler', 'configs', 'nyx.json')) as f:
            cfg = json.load(f)
        per_layer = 4 * cfg['dim'] ** 2 + 2 * cfg['dim'] * cfg['ff']
        self.assertGreater(per_layer * cfg['layers'], 50e6)                                 # Kepler-Nyx: about 59M weights
        self.assertEqual(cfg['dim'] % cfg['heads'], 0)

    def test_the_wider_worlds_are_real_settings(self):
        from hermes import skills
        from hermes.skills import make
        for skill, like in lines.WIDE.items():
            skills.set_like(like)
            try:
                make(skill, 4, 0)                                         # an unknown setting would stop it here
            finally:
                skills.set_like({})

    def test_the_line_reaches_every_script(self):
        env = dict(os.environ, HYPERION_LINE='nyx', HYPERION_STATUS='')
        code = ('import sys; sys.path.insert(0, %r); from common import status, lines; '
                'print(status.ROOT, lines.name("hermes"))' % HERE)
        out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True).stdout.split()
        self.assertEqual(out, [os.path.join('out-nyx', 'status'), 'Hermes-Nyx'])
        bad = subprocess.run([sys.executable, '-c', code], env=dict(env, HYPERION_LINE='zeus'), capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn('no line called', bad.stderr + bad.stdout)

    def test_hermes_trains_the_lines_skills(self):
        env = dict(os.environ, HYPERION_STATUS='')
        code = 'import sys; sys.path.insert(0, %r); from common import status; print(" ".join(status.HERMES_STAGES))' % HERE
        for line, last in (('primal', 'lander'), ('nyx', 'building')):
            out = subprocess.run([sys.executable, '-c', code], env=dict(env, HYPERION_LINE=line), capture_output=True, text=True)
            self.assertEqual(out.stdout.split()[-1], last)

    def test_orion_nyx_learns_on_company_days(self):
        from train_orion.train_es import day
        sizes = [day(s, lines.COMPANY) for s in range(40)]
        big = [w for w in sizes if w.m >= 8]
        self.assertTrue(5 <= len(big) <= 20)                                            # about a quarter
        self.assertTrue(all(40 <= w.n <= 200 for w in big))
        self.assertTrue(all(day(s, None).m <= 6 for s in range(40)))                    # Primal: small days only

    def test_nyx_sizes_in_training(self):
        from train_hermes.train_es import pilot_sizes
        self.assertEqual(pilot_sizes('home', [128, 128])[1:-1], (128, 128))
        self.assertEqual(pilot_sizes('lander', [128, 128])[1:-1], (64, 64))
        self.assertEqual(pilot_sizes('home', None), pilot_sizes('home'))


class Sim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.TemporaryDirectory()
        pretend_models(cls.d.name)

    @classmethod
    def tearDownClass(cls):
        cls.d.cleanup()

    def test_every_situation(self):
        from simulator.models import Models
        from simulator.run import run, text
        from simulator.situations import SITUATIONS
        m = Models(self.d.name, 'nyx')
        for sit in SITUATIONS:
            r = run(sit, m, seed=2)
            json.dumps(r)                                                           # all plain numbers and words
            self.assertEqual(r['missing'], [])
            self.assertTrue(r['parts'])
            for p in r['parts']:
                for s in p['score']:
                    self.assertIn(s.get('won'), (True, False, None))
            self.assertLessEqual(r['tally']['won'], r['tally']['of'])
            self.assertIn(r['name'], text(r))
        crash = run('crash', m)
        self.assertEqual([p.get('short') for p in crash['parts'] if p['family'] == 'kepler'], [False, True])
        storm = run('storm', m)
        home = next(p for p in storm['parts'] if p.get('skill') == 'home')
        self.assertLess(home['data']['outside_mean'], -5)                         # it really is a storm
        self.assertEqual(len(home['data']['hermes']['trace']['inside']), 288)       # a day, every 5 minutes
        ev = next(p for p in storm['parts'] if p.get('skill') == 'ev')
        self.assertEqual(len(ev['data']['hermes']['trace']['battery']), 96)         # noon to noon, every 15 minutes
        again = next(p for p in storm['parts'] if p.get('replan'))
        self.assertEqual(again['data']['replan']['at'], '10:30')
        self.assertIn('Tree through a roof: family out of the house', again['data']['replan']['new'])
        self.assertTrue(again['data']['replan']['started'])                       # the morning's work carries on
        firm = run('company', m)
        vans = next(p for p in firm['parts'] if p.get('skill') == 'ev')
        self.assertEqual(vans['data']['fleet'], 40)
        self.assertIn('cars ready', vans['data']['rule']['total'])
        crew = next(p for p in firm['parts'] if p['family'] == 'orion' and not p.get('replan'))
        self.assertEqual((crew['data']['jobs'], len(crew['data']['people'])), (150, 24))
        reserve = next(p for p in firm['parts'] if p.get('portfolio'))
        self.assertEqual(len(reserve['data']['markets']), 3)
        self.assertAlmostEqual(sum(x[-1] for x in reserve['data']['shares']), 100, delta=0.5)

    def test_primal_runs_the_rule_for_nyx_skills(self):
        from simulator.models import Models
        from simulator.run import run
        with tempfile.TemporaryDirectory() as d:
            pretend_models(d)
            for s in ('ev', 'building'):
                os.remove(os.path.join(d, 'hermes', 'hermes-%s.npz' % s))
            r = run('heat', Models(d, 'primal'))
        self.assertIn('Hermes-Primal (building: new in Nyx)', r['missing'])

    def test_without_models_the_rule_runs_and_it_says_so(self):
        from simulator.models import Models
        from simulator.run import run
        with tempfile.TemporaryDirectory() as empty:
            r = run('storm', Models(empty, 'nyx'))
        self.assertIn('Hermes-Nyx (home)', r['missing'])
        self.assertIn('Orion-Nyx', r['missing'])
        self.assertEqual(r['tally']['of'], 0)

    def test_the_command(self):
        out = subprocess.run([sys.executable, os.path.join(HERE, 'sim.py'), 'heat', '--models', self.d.name, '--line', 'nyx'],
                             capture_output=True, text=True, cwd=HERE)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn('A heat wave', out.stdout)
        self.assertIn('Orion plans', out.stdout)
        out = subprocess.run([sys.executable, os.path.join(HERE, 'sim.py')], capture_output=True, text=True, cwd=HERE)
        self.assertIn('storm', out.stdout)

    def test_the_api_handler(self):
        from serve import handler
        old = handler.KEEP
        with tempfile.TemporaryDirectory() as keep:
            os.symlink(self.d.name, os.path.join(keep, 'nyx'))
            handler.KEEP, handler._models = keep, {}
            try:
                self.assertEqual(handler.handle({'input': {'do': 'sim', 'situation': 'rush', 'line': 'nyx'}})['id'], 'rush')
                d = handler.handle({'input': {'do': 'decide', 'line': 'nyx', 'skill': 'battery', 'observe': [[0.1] * 12, [0.5] * 12]}})
                self.assertEqual(len(d['actions']), 2)
                self.assertIn('error', handler.handle({'input': {'do': 'decide', 'line': 'nyx', 'skill': 'battery', 'observe': [[1, 2]]}}))
                p = handler.handle({'input': {'do': 'plan', 'line': 'nyx', 'jobs': 'job,minutes,priority\nfix the sink,40,5\npaint,600,1\n',
                                              'people': 'name,start,end\nSam,9,12\n'}})
                self.assertEqual((p['done'], p['jobs']), (1, 2))
                t = handler.handle({'input': {'do': 'trade', 'line': 'nyx', 'made_up': 4}})
                self.assertEqual(t['model'], 'Kepler-Nyx')
                # a company's day, with the same limits as anyone's
                jobs = 'job,minutes,priority,skill\n' + ''.join('job %d,%d,%d,\n' % (k, 20 + k % 40, 1 + k % 5) for k in range(300))
                people = 'name,start,end\n' + ''.join('p%d,8,16\n' % k for k in range(40))
                big = handler.handle({'input': {'do': 'plan', 'line': 'nyx', 'jobs': jobs, 'people': people}})
                self.assertEqual((big['jobs'], len(big['people'])), (300, 40))
                again = handler.handle({'input': {'do': 'replan', 'line': 'nyx', 'jobs': 'job,minutes,priority\nfix the sink,40,5\npaint,120,1\n',
                                                  'people': 'name,start,end\nSam,9,14\n', 'at': '10:00', 'late': {'fix the sink': 30},
                                                  'add': 'job,minutes,priority\nburst pipe,60,5\n'}})
                self.assertEqual(again['replan']['new'], ['burst pipe'])
                self.assertEqual(again['replan']['late'], [{'job': 'fix the sink', 'minutes': 30}])
                self.assertIn('error', handler.handle({'input': {'do': 'replan', 'line': 'nyx', 'jobs': 'job,minutes\na,30\n',
                                                                 'people': 'name,start,end\nSam,9,14\n', 'at': 'noonish'}}))
                vans = handler.handle({'input': {'do': 'hermes', 'line': 'nyx', 'skill': 'ev', 'fleet': 25}})
                self.assertEqual(vans['fleet'], 25)
                self.assertIn('error', handler.handle({'input': {'do': 'hermes', 'line': 'primal', 'skill': 'ev'}}))   # new in Nyx
                from kepler import market
                csvs = []
                for k in range(2):
                    p = market.made_up(market.WARM + 300, seed=k)
                    csvs.append('date,close\n' + ''.join('%s,%.4f\n' % (d, c) for d, c in zip(p.dates, p.close)))
                pf = handler.handle({'input': {'do': 'portfolio', 'line': 'nyx', 'prices': csvs, 'names': ['A', 'B']}})
                self.assertEqual(pf['markets'], ['A', 'B'])
                self.assertIn('error', handler.handle({'input': {'do': 'portfolio', 'line': 'nyx', 'prices': csvs[:1]}}))
                many = handler.handle({'input': {'do': 'batch', 'line': 'nyx', 'jobs': [
                    {'do': 'decide', 'skill': 'battery', 'observe': [[0.2] * 12]}, {'do': 'fly'}, {'do': 'batch', 'jobs': []}]}})
                self.assertEqual(len(many['answers']), 3)
                self.assertEqual(len(many['answers'][0]['actions']), 1)
                self.assertIn('error', many['answers'][1])
                self.assertIn('error', many['answers'][2])
                self.assertIn('error', handler.handle({'input': {'do': 'batch', 'line': 'nyx', 'jobs': [{'do': 'list'}] * 51}}))
                # Phaethon's own tools, run here for Helios, with only the files sent along
                t = handler.handle({'input': {'do': 'tools', 'line': 'nyx'}})
                names = [x['function']['name'] for x in t['tools']]
                self.assertIn('look', names)
                self.assertTrue(t['system'].startswith('You are Phaethon'))
                said = handler.handle({'input': {'do': 'tool', 'line': 'nyx', 'name': 'calc', 'args': {'program': 'sum(amount)', 'table': 'd/sales.csv'},
                                                 'files': {'d/sales.csv': 'amount\n10\n2.5\n'}}})
                self.assertEqual(said['text'], '12.5')
                for bad in ({'../x.csv': 'a'}, {'/etc/x.csv': 'a'}, {'x.txt': 'a'}):
                    self.assertIn('error', handler.handle({'input': {'do': 'tool', 'line': 'nyx', 'name': 'look', 'args': {'table': 'x.csv'}, 'files': bad}}))
                self.assertTrue(handler.handle({'input': {'do': 'tool', 'line': 'nyx', 'name': 'look',
                                                          'args': {'table': '../../etc/passwd'}}})['text'].startswith('error'))
                self.assertIn('error', handler.handle({'input': {'do': 'ask', 'line': 'nyx', 'question': 'What is 2 + 2?'}}))   # no kepler.hyp.npz
                self.assertIn('error', handler.handle({'input': {'do': 'fly', 'line': 'nyx'}}))
                self.assertIn('error', handler.handle({'input': {'do': 'sim', 'line': 'zeus'}}))
                got = []
                handler._models = {}
                where = handler.files('primal', fetch=lambda **kw: got.append(kw) or os.makedirs(kw['local_dir'], exist_ok=True))
                self.assertEqual(got[0]['repo_id'], 'dpateldev7/hyperion-models')
                self.assertTrue(where.endswith('primal'))
            finally:
                handler.KEEP, handler._models = old, {}

    def test_the_client(self):
        from serve import client
        seen = []

        class RunPod(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, obj):
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(obj).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append((self.path, self.headers.get('Authorization'), body))
                if self.path.endswith('/chat/completions'):
                    return self.reply({'choices': [{'message': {'role': 'assistant', 'content': 'Hello from ' + body['model']}}]})
                self.reply({'id': 'job1', 'status': 'IN_PROGRESS'})                # slow: the client asks again

            def do_GET(self):
                seen.append((self.path, self.headers.get('Authorization'), None))
                if self.path.endswith('/models'):
                    return self.reply({'data': [{'id': 'Qwen/Qwen3-8B'}, {'id': 'phaethon-nyx'}]})
                self.reply({'id': 'job1', 'status': 'COMPLETED', 'output': {'id': 'storm', 'ok': True}})

        srv = http.server.HTTPServer(('127.0.0.1', 0), RunPod)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        old = client.API
        client.API = 'http://127.0.0.1:%d/v2/%%s' % srv.server_port
        try:
            h = client.Hyperion('abc123', key='rp_test')
            self.assertEqual(h.sim('storm'), {'id': 'storm', 'ok': True})
            self.assertEqual(seen[0][0], '/v2/abc123/runsync')
            self.assertEqual(seen[0][1], 'Bearer rp_test')
            self.assertEqual(seen[0][2], {'input': {'do': 'sim', 'situation': 'storm', 'line': 'nyx', 'seed': 1}})
            self.assertEqual(seen[1][0], '/v2/abc123/status/job1')
            said = client.chat('xyz', [{'role': 'user', 'content': 'hi'}], key='rp_test')
            self.assertEqual(said['content'], 'Hello from phaethon-nyx')            # it picks Phaethon over the plain base
            self.assertTrue(client.openai_url('xyz').endswith('/v2/xyz/openai/v1'))
            with self.assertRaises(client.RunPodError):
                os.environ.pop('RUNPOD_API_KEY', None)
                client.Hyperion('abc')
        finally:
            client.API = old
            srv.shutdown()


class CodeTasks(unittest.TestCase):
    ROW = {'text': 'Write a function to add two numbers.', 'code': 'def add_two(a, b):\n    return a + b\n',
           'test_list': ['assert add_two(1, 2) == 3', 'assert add_two(-1, 1) == 0'], 'test_setup_code': ''}

    def test_a_problem_becomes_a_project(self):
        from train_code import tasks
        with tempfile.TemporaryDirectory() as d:
            made = tasks.make([self.ROW, dict(self.ROW, code='x = 1', test_list=[])], d)
            self.assertEqual(len(made), 1)                                         # (no function, no tests: left out)
            t = made[0]
            self.assertIn('`add_two`', t['task'])
            run = lambda: subprocess.run(t['test'].split(), cwd=t['folder'], capture_output=True).returncode   # noqa: E731
            self.assertNotEqual(run(), 0)                                          # nothing written yet: the tests fail
            with open(os.path.join(t['folder'], 'solution.py'), 'a') as f:
                f.write(self.ROW['code'])
            self.assertEqual(run(), 0)                                             # the right answer passes

    def test_practice_folders_can_be_reached_by_the_box(self):
        try:
            from train_code.practice import practice_root
        except ImportError as e:                                                   # (Phaethon Code isn't next to this repo)
            self.skipTest(str(e))
        root = practice_root()
        try:
            self.assertEqual(os.stat(root).st_mode & 0o777, 0o711)                  # others pass through (not list it)
        finally:
            os.rmdir(root)

    def test_conversations_are_kept_as_they_are_learned(self):
        try:
            from train_code.practice import plain
        except ImportError as e:                                                   # (Phaethon Code isn't next to this repo)
            self.skipTest(str(e))
        conv = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'},
                {'role': 'assistant', 'content': '', 'reasoning_content': 'hmm', 'step': 1,
                 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'write_file', 'arguments': '{"path": "solution.py"}'}}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'name': 'write_file', 'content': 'ok'}]
        out = plain(conv)
        self.assertNotIn('reasoning_content', out[2])
        self.assertEqual(out[2]['tool_calls'][0]['function']['arguments'], {'path': 'solution.py'})
        bad = [dict(conv[2], tool_calls=[{'id': 'c', 'type': 'function', 'function': {'name': 'x', 'arguments': '{nope'}}])]
        self.assertIsNone(plain(bad))


if __name__ == '__main__':
    unittest.main()


class OddBytes(unittest.TestCase):
    """Nyx's Phaethon stopped once because a log line was cut in the middle of a letter (vLLM's banner): whatever
    reads another program's output as text must replace a broken letter, not stop."""

    def test_readers_replace_broken_letters(self):
        for rel in ('train_phaethon/all.py', 'common/steps.py', 'serve/llm/handler.py'):
            with open(os.path.join(HERE, rel), encoding='utf-8') as f:
                text = f.read()
            for m in re.finditer(r'subprocess\.Popen\((.*?)\)\n', text, re.S):
                if 'text=True' in m.group(1):
                    self.assertIn('errors=', m.group(1), rel)
