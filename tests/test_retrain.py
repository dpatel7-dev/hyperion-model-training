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


class CheckBeforeSaving(unittest.TestCase):
    """Aether (and every line that builds off another) is checked against the earlier line's Phaethon before it's saved."""

    @staticmethod
    def report(after, before):
        return {'after': [{'ok': x} for x in after], 'before': [{'ok': x} for x in before]}

    def test_the_verdict(self):
        V = retrain.verdict
        self.assertTrue(V(self.report([1, 1, 1, 1, 0], [1, 1, 0, 1, 1])))
        self.assertFalse(V(self.report([1, 0, 1, 1, 1], [0, 0, 0, 0, 0])))            # the first four must pass
        self.assertTrue(V(self.report([1, 1, 1, 1, 0], [1, 1, 1, 1, 1])))              # a retrain: one slip is fine...
        self.assertFalse(V(self.report([1, 1, 1, 1, 0], [1, 1, 1, 1, 1]), match_old=True))   # ...a new line must match
        self.assertTrue(V(self.report([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]), match_old=True))

    def test_aether_is_checked_against_phaethon_nyx(self):
        from train_phaethon import all as A
        self.assertEqual(A.STEPS[-1][0], 'check')
        self.assertEqual(A.earlier_phaethon('aether'), 'dpateldev7/phaethon-nyx')
        self.assertIsNone(A.earlier_phaethon('nyx'))
        self.assertIsNone(A.earlier_phaethon('primal'))

    def test_a_line_with_nothing_before_it_passes_the_check_step(self):
        from train_phaethon import all as A
        old = os.environ.pop('HYPERION_LINE', None)
        try:
            os.environ['HYPERION_LINE'] = 'nyx'
            with tempfile.TemporaryDirectory() as out:
                self.assertEqual(A.check(out), 0)
        finally:
            os.environ.pop('HYPERION_LINE', None)
            if old is not None:
                os.environ['HYPERION_LINE'] = old

    def test_aether_and_lambda_practise_everything_the_retrain_added(self):
        R = lines.LINES['nyx']['phaethon']['retrain']['data']
        for data in (lines.LINES['aether']['phaethon']['data'], lines.LINES['lambda']['phaethon']['data']):
            for kind in lines.RETRAINED:
                self.assertGreater(data.get(kind, 0), 0, kind)
            for kind in R:
                self.assertIn(kind, data)

    def test_a_line_that_builds_off_another_takes_part_of_a_pass(self):
        # Aether starts from Nyx's Phaethon: a whole pass over its ~199,000 turns was about 40 hours
        for name, line in lines.LINES.items():
            if line.get('builds_off') and 'phaethon' in line and line['phaethon'].get('teacher') != 'kimi':
                self.assertLessEqual(line['phaethon'].get('epochs', 1.0), 0.5, name)

    def test_lambda_has_a_workspace_for_every_model_and_euclid(self):
        L = lines.LINES['lambda']
        self.assertEqual(lines.families('lambda'), lines.FAMILY + ['euclid'])
        self.assertEqual(set(L['workspaces']), set(L['fields']))
        self.assertEqual(set(L['fields']), set(lines.families('lambda')))
        self.assertEqual(lines.PLANNED['ano']['builds_off'], 'lambda')
        self.assertIn('euclid', lines.PLANNED['ano']['families'])
        self.assertNotIn('ano', lines.LINES)

    def test_lambda_never_names_the_hidden_line_in_public(self):
        self.assertIn('lambda', lines.public())
        pub = json.dumps(lines.catalogue()).lower()
        self.assertNotIn('aegis', pub)
        for key in ('fields', 'workspaces', 'gpu', 'name', 'when'):
            self.assertNotIn('aegis', json.dumps(lines.LINES['lambda'][key]).lower())
        self.assertNotIn('aegis', json.dumps(lines.NEW['lambda']).lower() + json.dumps(lines.SIZES['lambda']).lower())
        self.assertNotIn('aegis', json.dumps(lines.PLANNED['ano']).lower())

    def test_lambda_stays_under_its_money_stop(self):
        L = lines.LINES['lambda']
        T = L['teacher']
        self.assertLessEqual(T['most'], L['most'])
        self.assertLess(T['price'] * T['hours'], T['most'])            # the teacher's plan fits inside its own stop
        self.assertEqual(L['most'], 675)                                # what Dhruv approved (450; 525 on Dec 14 for the computer; 675 on Dec 15 for web search and sub-models)
        self.assertLessEqual(L['aim'][1], L['most'])

if __name__ == '__main__':
    unittest.main()
