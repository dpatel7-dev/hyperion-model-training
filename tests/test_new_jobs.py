"""Kepler's and Orion's steps (common/steps.py), Kepler's trading base, Orion's crews, and the studio with three
cards. The trading base and crews need the newer Kepler and Orion next to this folder; without them those
two tests are skipped."""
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

    def test_three_cards(self):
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
        for name in ('Kepler', 'Phaethon', 'Orion', '120 of 300 generations', 'its trading'):
            self.assertIn(name, text)

    def test_choosing_among_three(self):
        ui = studio.UI()
        ui.key('3')
        self.assertEqual(ui.sel, 2)
        ui.key('\x1b[C')
        self.assertEqual(ui.sel, 0)
        ui.key('\x1b[D')
        self.assertEqual(ui.sel, 2)
        ui.key('l')
        self.assertIn('Orion', '\n'.join(studio.render(ui, 100, 30).text_lines()))


if __name__ == '__main__':
    unittest.main()
