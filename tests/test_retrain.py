"""Retraining a line's Phaethon: what it saves where, and the night talks it practises on."""
import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import lines  # noqa: E402
from train_phaethon import retrain  # noqa: E402


class FakeHub:
    def __init__(self, tags=()):
        self.tags = {r: list(tags) for r in ('dpateldev7/phaethon-nyx', 'dpateldev7/hyperion-nyx')}
        self.did = []

    def list_repo_refs(self, rid):
        class R:
            pass
        r = R()
        r.tags = [type('T', (), {'name': t}) for t in self.tags[rid]]
        return r

    def create_tag(self, rid, tag, tag_message=''):
        self.tags[rid].append(tag)
        self.did.append(('tag', rid, tag))

    def upload_folder(self, repo_id, folder_path, commit_message=''):
        self.did.append(('folder', repo_id, os.path.basename(folder_path)))

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=''):
        self.did.append(('file', repo_id, path_in_repo))


class Retrain(unittest.TestCase):
    def test_nyx_has_retrain_settings(self):
        R = lines.LINES['nyx']['phaethon']['retrain']
        self.assertEqual(R['tag'], 'nyx-retrained')
        self.assertGreater(R['data']['nights'], 0)
        self.assertEqual([c[1] for c in retrain.CHECKS][:2], ['home_plan', 'home_plan'])

    def test_save_tags_the_old_one_first_then_uploads_and_tags_the_new(self):
        with tempfile.TemporaryDirectory() as out:
            os.makedirs(os.path.join(out, 'hf'))
            for name in ('phaethon.hyp.npz', 'lora.pt', 'check.json'):
                open(os.path.join(out, name), 'w').close()
            hub = FakeHub()
            said = retrain.save('nyx', 'nyx-retrained', out, api=hub)
            kinds = [d[0] for d in hub.did]
            self.assertEqual(kinds[:2], ['tag', 'tag'])                          # what was there, kept first
            self.assertEqual({d[2] for d in hub.did[:2]}, {'nyx-before-retrain'})
            self.assertIn(('folder', 'dpateldev7/phaethon-nyx', 'hf'), hub.did)
            self.assertIn(('file', 'dpateldev7/hyperion-nyx', 'phaethon/lora.pt'), hub.did)
            self.assertNotIn(('file', 'dpateldev7/hyperion-nyx', 'phaethon/tokenizer.json'), hub.did)   # (not made here)
            self.assertEqual([d[2] for d in hub.did if d[0] == 'tag'][-2:], ['nyx-retrained', 'nyx-retrained'])
            self.assertEqual(len(said), 4)
            hub.did = []                                                          # again: no tag is ever moved
            said = retrain.save('nyx', 'nyx-retrained', out, api=hub)
            self.assertFalse([d for d in hub.did if d[0] == 'tag'])
            self.assertTrue(all('left as it is' in s for s in said))

    def test_models_in_finds_the_trained_files(self):
        with tempfile.TemporaryDirectory() as top:
            os.makedirs(os.path.join(top, 'hermes'))
            open(os.path.join(top, 'hermes', 'hermes-home.npz'), 'w').close()
            self.assertEqual(list(retrain.models_in(top)), ['home'])


class NightTalks(unittest.TestCase):
    def test_a_vague_night_says_what_it_assumed_and_uses_home_plan(self):
        from train_phaethon import make_data
        if make_data.HOME_PLAN is None:
            self.skipTest('this Phaethon has no home_plan')
        with tempfile.TemporaryDirectory() as d:
            tools = make_data.Tools(d)
            if not tools.hermes:
                self.skipTest('Hermes isn\'t next to this folder')
            r = random.Random(1)
            seen = {'vague': 0, 'given': 0}
            for _ in range(40):
                m = make_data.nights_chat(r, tools, False)
                self.assertEqual(m[1]['tool_calls'][0]['name'], 'home_plan')
                q, answer = m[0]['content'], m[3]['content']
                self.assertIn('kWh', answer)
                if q in make_data.VAGUE_NIGHTS:
                    seen['vague'] += 1
                    self.assertTrue(answer.startswith('I don\'t have your house\'s numbers, so I assumed'), answer)
                else:
                    seen['given'] += 1
                    self.assertNotIn('°c', q)                                     # (written properly)
            self.assertTrue(seen['vague'] and seen['given'])

    def test_a_decision_is_explained_not_just_passed_on(self):
        from train_phaethon import make_data
        with tempfile.TemporaryDirectory() as d:
            tools = make_data.Tools(d)
            r = random.Random(2)
            for _ in range(30):
                m = make_data.home_chat(r, tools, False)
                answer = m[3]['content']
                self.assertTrue(answer.startswith('Hermes says '), answer)
                self.assertNotRegex(answer, r'^Hermes says: \w+( \w+)?\.$')        # (the old one-liner)
                json.dumps(m)


if __name__ == '__main__':
    unittest.main()
