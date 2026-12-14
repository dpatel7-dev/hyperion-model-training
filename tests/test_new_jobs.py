"""Kepler's and Orion's steps (common/steps.py), Kepler's trading base, Orion's crews, and the studio with three
cards. The trading base and crews need the newer Kepler and Orion next to this folder; without them those
two tests are skipped."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import status as S  # noqa: E402
from common import steps  # noqa: E402
from common.paths import repo  # noqa: E402
import studio  # noqa: E402


def has(name, path):
    try:
        return os.path.exists(os.path.join(repo(name), path))
    except SystemExit:
        return False


def write(path, text):
    with open(path, 'w') as f:
        f.write(text)


def run(*argv, status=None):
    env = dict(os.environ, HYPERION_STATUS=status or tempfile.mkdtemp())
    return subprocess.run([sys.executable] + list(argv), cwd=HERE, env=env, capture_output=True, text=True, timeout=900)


class hub_module:
    """Puts in a stand-in huggingface_hub (just CommitOperationAdd, what finish_trading_base uses) where it isn't
    installed, and takes only that out again (patching all of sys.modules would drop numpy's parts)."""
    def __enter__(self):
        import types
        try:
            import huggingface_hub  # noqa: F401
            self.added = False
        except ImportError:
            m = types.ModuleType('huggingface_hub')
            m.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: types.SimpleNamespace(path_in_repo=path_in_repo)
            sys.modules['huggingface_hub'] = m
            self.added = True

    def __exit__(self, *exc):
        if self.added:
            sys.modules.pop('huggingface_hub', None)


class TestSteps(unittest.TestCase):
    def test_steps_carry_on_and_say_when_they_fail(self):
        with tempfile.TemporaryDirectory() as d:
            ran, switch = os.path.join(d, 'ran'), os.path.join(d, 'switch')
            script = os.path.join(d, 'step.py')
            write(script, 'import sys\nopen(%r, "a").write(" ".join(sys.argv[1:]) + "\\n")\n'
                          'sys.exit(3 if sys.argv[1] == "two" and "fail" in open(%r).read() else 0)\n' % (ran, switch))
            write(switch, 'fail')
            old = S.ROOT
            S.ROOT = os.path.join(d, 'status')
            try:
                plan = [('one', [script, 'one']), ('two', lambda: [script, 'two'])]
                self.assertEqual(steps.run('orion', S.ORION_STAGES, plan, os.path.join(d, 'out')), 3)
                st = S.read('orion', S.ROOT)
                self.assertEqual(st['state'], 'failed')
                self.assertIn('two', st['error'])
                write(switch, 'ok')
                self.assertEqual(steps.run('orion', S.ORION_STAGES, plan, os.path.join(d, 'out')), 0)
                self.assertEqual(S.read('orion', S.ROOT)['state'], 'done')
                with open(ran) as f:
                    self.assertEqual(f.read().split(), ['one', 'two', 'two'])          # 'one' only once
            finally:
                S.ROOT = old


class TestNewModels(unittest.TestCase):
    @unittest.skipUnless(has('kepler', 'trade.py'), 'needs the Kepler with its trading half')
    def test_kepler_trading_base(self):
        with tempfile.TemporaryDirectory() as d:
            got = run('train_kepler/trading_base.py', '--generations', '2', '--pool', '4', '--markets', '2', '--pairs', '2',
                      '--out', d, status=os.path.join(d, 'status'))
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            for f in ('trader-base.npz', 'trader-base-short.npz'):
                self.assertTrue(os.path.exists(os.path.join(d, f)), f)
            st = S.read('kepler', os.path.join(d, 'status'))
            self.assertEqual((st['state'], st['stage'], st['step']), ('done', 'trading base', 4))
            again = run('train_kepler/trading_base.py', '--generations', '2', '--out', d, status=os.path.join(d, 'status'))
            self.assertIn('done already', again.stdout)

    @unittest.skipUnless(has('kepler', 'trade.py'), 'needs the Kepler with its trading half')
    def test_kepler_trading_base_gets_the_same_answers_on_several_cores(self):
        import numpy as np
        got = {}
        for workers in ('1', '3'):
            with tempfile.TemporaryDirectory() as d:
                r = run('train_kepler/trading_base.py', '--generations', '3', '--pool', '6', '--markets', '3', '--pairs', '3',
                        '--hidden', '8', '--only', 'trader-base', '--workers', workers, '--out', d, status=os.path.join(d, 'status'))
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                if workers != '1':
                    self.assertIn('on 3 cores', r.stdout)
                got[workers] = np.load(os.path.join(d, 'trader-base-last.npz'))['theta']
        self.assertTrue(np.array_equal(got['1'], got['3']))

    @unittest.skipUnless(has('kepler', 'trade.py'), 'needs the Kepler with its trading half')
    def test_aegis_trading_base_carries_on_from_hugging_face_and_stops_the_pod(self):
        import shutil
        from unittest import mock
        from train_aegis import finish_trading_base as F
        small = ['--pool', '4', '--markets', '2', '--pairs', '2', '--hidden', '8']
        hub = tempfile.mkdtemp()                                   # (what's on Hugging Face: trader-base at round 2)
        r = run('train_kepler/trading_base.py', '--generations', '2', '--only', 'trader-base', '--out', hub, *small,
                status=os.path.join(hub, 'status'))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        commits, stopped = [], []

        class Hub:
            def list_repo_files(self, repo):
                return ['kepler/' + n for n in os.listdir(hub) if n.endswith('.npz')] + ['kepler/kepler.hyp.npz']

            def hf_hub_download(self, repo, name, local_dir):
                os.makedirs(os.path.join(local_dir, 'kepler'), exist_ok=True)
                shutil.copy(os.path.join(hub, os.path.basename(name)), os.path.join(local_dir, name))

            def create_commit(self, repo, ops, commit_message):
                commits.append((repo, sorted(o.path_in_repo for o in ops), commit_message))

        d = tempfile.mkdtemp()
        out = os.path.join(d, 'out-aegis', 'kepler')
        env = {'HYPERION_LINE': 'aegis', 'HYPERION_STATUS': os.path.join(d, 'status')}
        with mock.patch.dict(os.environ, env), hub_module():
            code = F.main(['--price', '0.28', '--most', '3.5', '--out', out, '--train', '--generations', '4'] + small,
                          api=Hub(), stop=lambda note: stopped.append(1) or note.update(note='Stopped the pod.'), look=0.2)
            st = json.load(open(os.path.join(d, 'out-aegis', 'status', 'finish.json')))
            import numpy as np
            rounds = [int(np.load(os.path.join(out, n))['t']) for n in ('trader-base-last.npz', 'trader-base-short-last.npz')]
        self.assertEqual(code, 0, open(os.path.join(F.HERE, 'logs', 'trading-base.log')).read()[-2000:])
        self.assertEqual(rounds, [4, 4])                           # (carried on from round 2, then the short one)
        self.assertEqual(st['got'], ['trader-base.npz', 'trader-base-last.npz'])
        self.assertEqual((st['state'], st['round'], st['of']), ('done', 8, 8))
        self.assertEqual(commits[-1][0], 'dpateldev7/hyperion-aegis')
        self.assertEqual(commits[-1][1], ['kepler/' + n for n in sorted(F.FILES)])
        self.assertEqual(stopped, [1])
        self.assertIn('Stopped the pod.', st['note'])

    def test_aegis_trading_base_stops_by_its_money_limit_and_still_saves(self):
        from unittest import mock
        from train_aegis import finish_trading_base as F
        commits, stopped = [], []

        class Hub:
            def list_repo_files(self, repo):
                return []

            def create_commit(self, repo, ops, commit_message):
                commits.append(commit_message)

        d = tempfile.mkdtemp()
        out = os.path.join(d, 'out-aegis', 'kepler')
        os.makedirs(out)
        with open(os.path.join(out, 'trader-base.npz'), 'wb') as f:
            f.write(b'x')
        proc = mock.MagicMock()
        proc.poll.return_value = None
        proc.returncode = -15
        with mock.patch.dict(os.environ, {'HYPERION_LINE': 'aegis'}), mock.patch.object(F.subprocess, 'Popen', return_value=proc), \
                hub_module():
            code = F.main(['--price', '1', '--most', '0.1', '--out', out], api=Hub(), stop=lambda note: stopped.append(1), look=0)
            st = json.load(open(os.path.join(d, 'out-aegis', 'status', 'finish.json')))
        self.assertEqual(code, 1)
        proc.terminate.assert_called_once()
        self.assertEqual(st['state'], 'stopped')
        self.assertEqual(commits, ['Kepler trading base: round 0 of 3200'])
        self.assertEqual(stopped, [1])

    @unittest.skipUnless(has('orion', 'orion/crew.py'), 'needs the Orion with crews')
    def test_orion_crews(self):
        with tempfile.TemporaryDirectory() as d:
            got = run('train_orion/train_es.py', '--kind', 'crew', '--generations', '2', '--maps', '2', '--pairs', '2',
                      '--workers', '1', '--every', '1', '--out', d, status=os.path.join(d, 'status'))
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            self.assertTrue(os.path.exists(os.path.join(d, 'crew.npz')))
            st = S.read('orion', os.path.join(d, 'status'))
            self.assertEqual((st['state'], st['stage']), ('done', 'crews'))
            sys.path.insert(0, repo('orion'))
            from orion.crew import Crew
            self.assertEqual(Crew.load(os.path.join(d, 'crew.npz'))[1]['kind'], 'crew')


class TestStudio(unittest.TestCase):
    def setUp(self):
        self.old = S.ROOT
        self.d = tempfile.TemporaryDirectory()
        S.ROOT = os.path.join(self.d.name, 'status')

    def tearDown(self):
        S.ROOT = self.old
        self.d.cleanup()

    def test_five_cards(self):
        o = S.Status('orion', S.ORION_STAGES, root=S.ROOT)
        o.stage('routes', total=600, unit='generations')
        o.stage_done()
        o.stage('crews', total=300, unit='generations')
        o.update(step=120, step0=0, stage_started=time.time() - 60, force=True)
        write(os.path.join(S.ROOT, 'orion.pid'), str(os.getpid()))
        ui = studio.UI()
        for w, h in ((130, 40), (110, 34), (80, 24), (60, 20)):
            lines = studio.render(ui, w, h).text_lines()
            self.assertEqual((len(lines), {len(x) for x in lines}), (h, {w}))
        text = '\n'.join(studio.render(ui, 130, 40).text_lines())
        for name in ('Kepler', 'Phaethon', 'Orion', 'Hermes', 'Phaethon Code', '120 of 300 generations', 'its trading'):
            self.assertIn(name, text)

    def test_choosing_among_five(self):
        ui = studio.UI()
        ui.key('3')
        self.assertEqual(ui.sel, 2)
        ui.key('5')
        self.assertEqual(ui.sel, 4)
        ui.key('\x1b[C')
        self.assertEqual(ui.sel, 0)
        ui.key('\x1b[D')
        self.assertEqual(ui.sel, 4)
        ui.key('3')
        ui.key('l')
        self.assertIn('Orion', '\n'.join(studio.render(ui, 100, 30).text_lines()))


if __name__ == '__main__':
    unittest.main()


class FakeHub:
    """Just enough of huggingface_hub for the studio's saving, with no network."""

    def __init__(self, folder, good=True):
        import types
        self.sent, self.good = [], good
        hub = self

        class Api:
            def __init__(self, token=None):
                self.token = token

            def whoami(self):
                if not hub.good:
                    raise Exception('401 Client Error: Unauthorized (Invalid credentials)')
                return {'name': 'dpateldev7'}

            def create_repo(self, repo, **kw):
                hub.repo = repo

            def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message):
                hub.sent.append(path_in_repo)

        self.module = types.ModuleType('huggingface_hub')
        self.module.HfApi = Api
        self.module.get_token = lambda: None
        self.module.constants = types.SimpleNamespace(HF_TOKEN_PATH=os.path.join(folder, 'hf', 'token'))
        sys.modules['huggingface_hub'] = self.module
        sys.modules['huggingface_hub.constants'] = self.module.constants


class TestStudioMore(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.old = (S.ROOT, studio.HERE, sys.modules.get('huggingface_hub'), sys.modules.get('huggingface_hub.constants'))
        studio.HERE = self.d.name
        S.ROOT = os.path.join(self.d.name, 'out', 'status')
        os.makedirs(S.ROOT)

    def tearDown(self):
        S.ROOT, studio.HERE = self.old[0], self.old[1]
        for name, mod in (('huggingface_hub', self.old[2]), ('huggingface_hub.constants', self.old[3])):
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        self.d.cleanup()

    def made(self, rel, text='x'):
        p = os.path.join(self.d.name, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write(p, text)
        return p

    def test_the_menu_and_settings(self):
        ui = studio.UI()
        ui.key('m')
        self.assertEqual(ui.view, 'menu')
        self.assertIn('Start everything from scratch', '\n'.join(studio.render(ui, 120, 40).text_lines()))
        labels = [x[0] for x in studio.menu_items(ui)]
        for _ in range(labels.index('price')):
            ui.key('\x1b[B')
        ui.key('\r')
        for ch in '2.19\r':
            ui.key(ch)
        self.assertEqual(ui.price, 2.19)
        with open(os.path.join(S.ROOT, 'studio.json')) as f:
            self.assertEqual(json.load(f)['price'], 2.19)
        self.assertEqual(ui.choose('base'), None)
        self.assertIn('4B', ui.base)
        ui.choose('help')
        self.assertIn('The keys', '\n'.join(studio.render(ui, 120, 40).text_lines()))
        ui.key('z')
        self.assertEqual(ui.view, 'main')
        self.assertEqual(ui.choose('quit'), 'quit')
        ui.key('m')
        ui.key('\x1b')
        self.assertEqual(ui.view, 'main')

    def test_saving_shows_in_the_studio_and_skips_what_is_saved(self):
        self.made('out/kepler/kepler.hyp.npz')
        self.made('out/hermes/hermes-home.npz')
        hub = FakeHub(self.d.name)
        ui = studio.UI()
        studio.hf_upload(ui, 'hf_good', 'hyperion-models', new_token=True)
        self.assertEqual(sorted(hub.sent), ['hermes/hermes-home.npz', 'kepler/kepler.hyp.npz'])
        self.assertEqual(hub.repo, 'dpateldev7/hyperion-models')
        self.assertTrue(ui.upload['finished'])
        self.assertTrue(os.path.exists(hub.module.constants.HF_TOKEN_PATH))      # remembered, quietly
        text = '\n'.join(studio.render(ui, 120, 50).text_lines())
        self.assertIn('Saving to Hugging Face · dpateldev7/hyperion-models', text)
        self.assertIn('✓ all saved', text)
        hub.sent.clear()
        studio.hf_upload(ui, 'hf_good', 'hyperion-models')
        self.assertEqual(hub.sent, [])                                            # nothing changed: nothing sent
        self.assertEqual({f['state'] for f in ui.upload['files']}, {'same'})

    def test_a_bad_token_is_said_plainly(self):
        self.made('out/kepler/kepler.hyp.npz')
        FakeHub(self.d.name, good=False)
        ui = studio.UI()
        studio.hf_upload(ui, 'hf_bad', 'hyperion-models', new_token=True)
        self.assertIn('Write', ui.upload['error'])
        self.assertFalse(os.path.exists(os.path.join(self.d.name, 'hf', 'token')))

    def test_starting_over_puts_the_old_run_aside(self):
        self.made('out/kepler/last.pt')
        self.made('out/orion/orion.npz')
        write(os.path.join(S.ROOT, 'kepler.json'), '{"state": "done"}')
        started = []
        real = studio.start
        studio.start = lambda job, base=None: started.append(job) or ''
        try:
            said = studio.start_over()
        finally:
            studio.start = real
        self.assertEqual(started, studio.ORDER)
        old = [x for x in os.listdir(os.path.join(self.d.name, 'out')) if x.startswith('old-')]
        self.assertEqual(len(old), 1)
        self.assertEqual(sorted(os.listdir(os.path.join(self.d.name, 'out', old[0]))), ['kepler', 'orion'])
        self.assertFalse(os.path.exists(os.path.join(S.ROOT, 'kepler.json')))
        self.assertIn(old[0], said)


class TestCodeBrain(unittest.TestCase):
    def test_it_waits_for_the_gpu_then_starts_the_brain(self):
        with tempfile.TemporaryDirectory() as d:
            code = os.path.join(d, 'Phaetheon-Code')
            os.makedirs(os.path.join(code, 'phaethon_code'))
            write(os.path.join(code, 'serve.sh'),
                  'mkdir -p logs\nif [ "$1" = stop ]; then kill $(cat logs/brain.pid); echo stopped; exit 0; fi\n'
                  'setsid nohup sleep 60 > /dev/null 2>&1 < /dev/null & echo $! > logs/brain.pid\n'
                  'echo "The brain is ready (port 8000)."\n')
            status = os.path.join(d, 'status')
            os.makedirs(status)
            env = dict(os.environ, HYPERION_STATUS=status, HYPERION_CODE=code, PATH='/usr/bin:/bin')
            got = subprocess.run([sys.executable, 'tools/code_brain.py'], cwd=HERE, env=env, capture_output=True,
                                 text=True, timeout=120)
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            st = S.read('code', status)
            self.assertEqual((st['state'], st['stage']), ('done', 'ready'))
            self.assertIn('coder.py --check', st['summary'])
            with open(os.path.join(code, 'logs', 'brain.pid')) as f:
                pid = int(f.read())
            self.assertTrue(studio.alive(pid))
            subprocess.run([sys.executable, 'tools/code_brain.py', '--stop'], cwd=HERE, env=env, capture_output=True, timeout=60)
            for _ in range(20):
                if not studio.alive(pid):
                    break
                time.sleep(0.25)
            self.assertFalse(studio.alive(pid))

    def test_training_on_the_gpu_keeps_it_waiting(self):
        sys.path.insert(0, os.path.join(HERE, 'tools'))
        import code_brain
        with tempfile.TemporaryDirectory() as d:
            old = S.ROOT
            S.ROOT = d
            try:
                k = S.Status('kepler', S.KEPLER_STAGES, root=d, fresh=True)
                k.stage('learning', total=10, unit='steps')
                self.assertEqual(code_brain.training(), ['kepler'])
                k.done('ok')
                self.assertEqual(code_brain.training(), [])
            finally:
                S.ROOT = old


class TestHermes(unittest.TestCase):
    @unittest.skipUnless(has('hermes', 'hermes/skills.py'), 'needs Hermes next to this folder')
    def test_a_skill_reports_how_it_goes(self):
        with tempfile.TemporaryDirectory() as d:
            got = run('train_hermes/train_es.py', '--skill', 'lander', '--generations', '2', '--worlds', '2', '--pairs', '2',
                      '--workers', '1', '--every', '1', '--out', d, status=os.path.join(d, 'status'))
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            self.assertTrue(os.path.exists(os.path.join(d, 'hermes-lander.npz')))
            st = S.read('hermes', os.path.join(d, 'status'))
            self.assertEqual((st['state'], st['stage']), ('done', 'lander'))
            self.assertIn('lander', st['summary'])


class TestSavingByItself(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.old = (S.ROOT, studio.HERE, sys.modules.get('huggingface_hub'), sys.modules.get('huggingface_hub.constants'))
        studio.HERE = self.d.name
        S.ROOT = os.path.join(self.d.name, 'out', 'status')
        os.makedirs(S.ROOT)
        sys.path.insert(0, os.path.join(HERE, 'tools'))
        import autosave
        self.autosave = autosave

    def tearDown(self):
        S.ROOT, studio.HERE = self.old[0], self.old[1]
        for name, mod in (('huggingface_hub', self.old[2]), ('huggingface_hub.constants', self.old[3])):
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        self.d.cleanup()

    def job(self, name, done, files=()):
        st = S.Status(name, root=S.ROOT, fresh=True)
        st.stage('x', total=1)
        if done:
            st.done('ok')
        for f in files:
            p = os.path.join(self.d.name, f)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            write(p, 'weights')

    def test_each_model_goes_up_when_it_finishes(self):
        hub = FakeHub(self.d.name)
        self.job('kepler', True, ['out/kepler/kepler.hyp.npz', 'out/kepler/trader-base.npz'])
        self.job('orion', False, ['out/orion/orion.npz'])                 # still training (this process is alive)
        state = {'repo': 'hyperion-models', 'files': []}
        self.assertFalse(self.autosave.once('hf_good', 'hyperion-models', state))
        self.assertEqual(sorted(hub.sent), ['kepler/kepler.hyp.npz', 'kepler/trader-base.npz'])
        self.assertEqual(state['state'], 'watching')
        self.assertEqual(state['waiting_for'], ['orion'])
        hub.sent.clear()
        self.assertFalse(self.autosave.once('hf_good', 'hyperion-models', state))
        self.assertEqual(hub.sent, [])                                     # nothing new: nothing sent
        self.job('orion', True, ['out/orion/orion.npz', 'out/orion/crew.npz'])
        self.assertTrue(self.autosave.once('hf_good', 'hyperion-models', state))
        self.assertEqual(sorted(hub.sent), ['orion/crew.npz', 'orion/orion.npz'])
        self.assertEqual(state['state'], 'done')
        self.assertEqual(len(state['files']), 4)                           # what it saved before stays shown
        with open(os.path.join(S.ROOT, 'save.json')) as f:
            self.assertEqual(json.load(f)['repo_id'], 'dpateldev7/hyperion-models')
        ui = studio.UI()
        ui.autosave = True
        text = '\n'.join(studio.render(ui, 120, 50).text_lines())
        self.assertIn('Saving by itself · dpateldev7/hyperion-models', text)

    def test_the_switch_asks_for_a_token_only_when_it_needs_one(self):
        FakeHub(self.d.name)
        started = []
        real = studio.start_saver
        studio.start_saver = lambda repo: started.append(repo) or 'started'
        try:
            ui = studio.UI()
            ui.switch_autosave()
            self.assertEqual(ui.ask['then'], 'token_auto')                 # no token on this pod yet
            ui._token_then_autosave('hf_good')
            self.assertTrue(ui.autosave)
            self.assertEqual(started, ['hyperion-models'])
            with open(os.path.join(S.ROOT, 'studio.json')) as f:
                self.assertTrue(json.load(f)['autosave'])
            ui.switch_autosave()
            self.assertFalse(ui.autosave)
        finally:
            studio.start_saver = real

    def test_no_token_says_how_to_give_one(self):
        FakeHub(self.d.name)
        self.assertEqual(self.autosave.main(['--every', '0']), 1)
        with open(os.path.join(S.ROOT, 'save.json')) as f:
            self.assertIn('hf auth login', json.load(f)['error'])
