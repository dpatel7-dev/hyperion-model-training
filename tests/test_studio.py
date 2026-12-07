"""The studio: progress files that several steps share, Phaethon's steps carrying on where they got to, and a
screen that draws at any size, in any state, without a GPU."""
import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import status as S  # noqa: E402
import studio  # noqa: E402


class Progress(unittest.TestCase):
    def test_steps_keep_what_came_before(self):
        with tempfile.TemporaryDirectory() as d:
            a = S.Status('phaethon', S.PHAETHON_STAGES, root=d, fresh=True)
            a.stage('practice data', total=10, unit='conversations')
            a.update(step=10)
            a.stage_done()
            b = S.Status('phaethon', root=d)                    # the next step, another process
            b.stage('learning', total=100, unit='steps')
            for k in range(5):
                b.point('loss', 1.0 / (k + 1))
            b.update(step=40, loss=0.2, force=True)
            st = S.read('phaethon', d)
            self.assertEqual(st['done_stages'], ['practice data', 'everyday answers'])   # what came before is done
            self.assertEqual((st['stage'], st['step'], st['total']), ('learning', 40, 100))
            self.assertEqual(len(st['history']['loss']), 5)
            b.metric('right', 0.8, '80%')
            b.done('80% right')
            st = S.read('phaethon', d)
            self.assertEqual((st['state'], st['summary'], st['metric']['show']), ('done', '80% right', '80%'))


class Steps(unittest.TestCase):
    def test_phaethon_carries_on(self):
        from train_phaethon import all as pipeline
        with tempfile.TemporaryDirectory() as d:
            ran = os.path.join(d, 'ran')
            fake = os.path.join(d, 'step.py')
            with open(fake, 'w') as f:
                f.write('import sys\nopen(%r, "a").write(sys.argv[0] + " " + " ".join(sys.argv[1:]) + "\\n")\n'
                        'sys.exit(3 if "fail" in open(%r).read() else 0)\n' % (ran, os.path.join(d, 'switch')))
            import shutil
            shutil.copy(fake, os.path.join(d, 'sft.py'))
            open(os.path.join(d, 'switch'), 'w').write('fail')
            old_here, old_steps, old_root = pipeline.HERE, pipeline.STEPS, S.ROOT
            pipeline.HERE, S.ROOT = d, os.path.join(d, 'status')
            pipeline.STEPS = [('practice data', 'step.py', False), ('learning', 'sft.py', True)]
            try:
                self.assertEqual(pipeline.main(['--out', os.path.join(d, 'out')]), 3)
                self.assertEqual(S.read('phaethon', S.ROOT)['state'], 'failed')
                open(os.path.join(d, 'switch'), 'w').write('ok')
                self.assertEqual(pipeline.main(['--out', os.path.join(d, 'out')]), 0)
                self.assertEqual(pipeline.main(['--out', os.path.join(d, 'out')]), 0)    # all done: nothing runs
                lines = open(ran).read().splitlines()
                self.assertEqual(len(lines), 3)                                         # failed once, then each step once
                self.assertIn('--resume', lines[-1])
            finally:
                pipeline.HERE, pipeline.STEPS, S.ROOT = old_here, old_steps, old_root


class Screen(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.old = S.ROOT
        S.ROOT = self.d.name

    def tearDown(self):
        S.ROOT = self.old
        self.d.cleanup()

    def draw(self, w, h, view='main', sel=0):
        ui = studio.UI(2.19)
        ui.gpu.info = {'name': 'NVIDIA A100-SXM4-80GB', 'util': 93, 'used': 31.4, 'total': 80, 'temp': 61, 'watts': 312}
        ui.view, ui.sel = view, sel
        lines = studio.render(ui, w, h).text_lines()
        self.assertEqual(len(lines), h)
        self.assertTrue(all(len(line) == w for line in lines))
        studio.render(ui, w, h).ansi_lines()
        return '\n'.join(lines)

    def test_every_state_at_every_size(self):
        text = self.draw(110, 34)
        self.assertIn('not started', text)
        k = S.Status('kepler', S.KEPLER_STAGES, root=S.ROOT)
        k.stage('learning', total=30000, unit='steps')
        k.metric('exactly right', 0.62, '62%')
        k.update(step=8000, step0=0, stage_started=time.time() - 600, loss=0.21, force=True)
        with open(os.path.join(S.ROOT, 'kepler.pid'), 'w') as f:
            f.write(str(os.getpid()))                                                  # "running"
        p = S.Status('phaethon', S.PHAETHON_STAGES, root=S.ROOT)
        p.stage('learning', total=1280, unit='steps')
        p.failed('out of memory')
        for w, h in ((120, 40), (96, 30), (80, 24), (60, 20)):
            text = self.draw(w, h)
            self.assertIn('Kepler', text)
        text = self.draw(120, 40)
        self.assertIn('8,000 of 30,000 steps', text)
        self.assertIn('62%', text)
        self.assertIn('left', text)
        self.assertIn('out of memory', text)
        p.done('one answer right 70%')
        self.assertIn('one answer right 70%', self.draw(120, 40))
        self.assertIn('latest from its log', self.draw(120, 44))
        self.draw(100, 30, view='log', sel=1)

    def test_keys(self):
        ui = studio.UI()
        ui.key('\x1b[C')
        self.assertEqual(ui.sel, 1)
        ui.key('l')
        self.assertEqual(ui.view, 'log')
        ui.key('l')
        self.assertEqual(ui.view, 'main')
        ui.key('x')                                    # not running: nothing to stop, no question
        self.assertIsNone(ui.ask)
        ui.key('u')                                    # nothing finished: nothing to save
        self.assertIsNone(ui.ask)
        self.assertEqual(ui.key('q'), 'quit')


if __name__ == '__main__':
    unittest.main()
