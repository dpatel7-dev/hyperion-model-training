"""Lambda's web search and sub-models (December 15): the 18 sub-models, the search engines, and the practice for
Phaethon Research, Phaethon Code's three, Phaethon Writer and Tutor, and Euclid's three."""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'vendor'))
from common import lines, submodels  # noqa: E402


def has_code():
    try:
        from common.paths import repo
        repo('code')
        return True
    except SystemExit:
        return False


class SubModels(unittest.TestCase):
    def test_three_for_each_model(self):
        self.assertEqual(len(submodels.SUBS), 18)
        for f in submodels.FAMILIES:
            self.assertEqual(len(submodels.of(f)), 3, f)
        for k, v in submodels.SUBS.items():
            self.assertTrue(k.startswith(v['family'] + '-'), k)
            for key in ('name', 'workspace', 'about', 'tools', 'system'):
                self.assertIn(key, v, k)

    def test_the_ones_dhruv_asked_for(self):
        names = {(v['family'], v['name']) for v in submodels.SUBS.values()}
        for want in [('kepler', 'Trader'), ('euclid', 'Mechanism Maker'), ('euclid', 'Brick Maker'), ('code', 'Backend Dev'),
                     ('code', 'Frontend Stylist')]:
            self.assertIn(want, names)
        self.assertEqual(submodels.SUBS['kepler-trader']['connect'], 'alpaca')
        self.assertIn('practice money', submodels.SUBS['kepler-trader']['system'].lower())

    def test_its_instructions_follow_its_parents(self):
        s = submodels.system('phaethon-research', 'You are Phaethon.')
        self.assertTrue(s.startswith('You are Phaethon.\n\n'))
        self.assertIn('Sources:', s)
        self.assertEqual(submodels.system('euclid-brick'), submodels.SUBS['euclid-brick']['system'])

    def test_brick_maker_never_calls_them_lego(self):
        s = submodels.SUBS['euclid-brick']['system']
        self.assertIn('8 mm', s)
        self.assertIn('never call them LEGO', s)

    def test_the_catalogue_has_no_instructions_and_never_says_aegis(self):
        c = submodels.catalogue()
        self.assertEqual(sorted(c), sorted(submodels.FAMILIES))
        text = json.dumps(c)
        self.assertNotIn('"system"', text)
        self.assertNotIn('aegis', text.lower())
        self.assertNotIn('aegis', json.dumps(submodels.SUBS).lower())
        whole = lines.catalogue()
        m = [x for x in whole['models'] if x['line'] == 'lambda']
        self.assertTrue(all(len(x['submodels']) == 3 for x in m))
        self.assertFalse(any('submodels' in x for x in whole['models'] if x['line'] != 'lambda'))
        self.assertNotIn('aegis', json.dumps(m).lower())


class Search(unittest.TestCase):
    def test_the_practice_engine_finds_the_page_and_quotes_it(self):
        from computer import web
        e = web.Practice([('a.test/x', 'Harbor Bridge', 'The Harbor Bridge opened in 1931. It is long.'),
                          ('b.test/y', 'Town hall', 'The town hall has a clock. Nothing about bridges.')])
        got = e.search('when did harbor bridge open')
        self.assertEqual(got[0].url, 'a.test/x')
        self.assertIn('1931', got[0].snippet)
        self.assertEqual(e.search('the of and'), [])
        self.assertEqual([r.url for r in e.search('harbor bridge')], [r.url for r in e.search('harbor bridge')])
        shown = web.show('harbor bridge', got)
        self.assertIn('1. Harbor Bridge', shown)
        self.assertIn('open_page', shown)
        self.assertIn('Nothing found', web.show('x', []))

    def test_tavily_sends_the_key_and_reads_the_results(self):
        from computer import web
        sent = {}

        class Answer(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def opener(req, timeout=None):
            sent['auth'] = req.get_header('Authorization')
            sent['body'] = json.loads(req.data)
            return Answer(json.dumps({'results': [{'title': 'T', 'url': 'https://x.org', 'content': 'a  b\nc'}, {'title': 'no url'}]}).encode())
        got = web.Tavily('tvly-abc', opener=opener).search('q', n=3)
        self.assertEqual(sent['auth'], 'Bearer tvly-abc')
        self.assertEqual(sent['body']['max_results'], 3)
        self.assertEqual([(r.title, r.url, r.snippet) for r in got], [('T', 'https://x.org', 'a b c')])

    def test_tavily_says_plainly_what_went_wrong(self):
        from computer import web
        for code, words in ((401, 'TAVILY_API_KEY'), (432, 'limit'), (500, '500')):
            def opener(req, timeout=None, code=code):
                raise urllib.error.HTTPError(req.full_url, code, 'no', {}, None)
            with self.assertRaises(ValueError) as e:
                web.Tavily('k', opener=opener).search('q')
            self.assertIn(words, str(e.exception))

    def test_no_key_no_search(self):
        from computer import web
        with mock.patch.dict(os.environ, {'TAVILY_API_KEY': ''}):
            self.assertIsNone(web.from_env())
        with mock.patch.dict(os.environ, {'TAVILY_API_KEY': 'tvly-1'}):
            self.assertEqual(web.from_env().key, 'tvly-1')


@unittest.skipUnless(has_code(), 'needs Phaethon Code next to this folder')
class Research(unittest.TestCase):
    def test_each_kind_passes_only_after_its_worked_answer(self):
        from computer import research
        ts = research.make(24, seed=2)
        self.assertEqual({t.kind for t in ts}, {'research-' + n for n in research.NAMES})
        self.assertTrue(all(t.sub == 'phaethon-research' for t in ts))
        self.assertEqual({t.mode for t in ts}, {'web', 'computer'})
        for t in ts:
            c = t.start(tempfile.mkdtemp(), box='plain', allow_plain=True, use_family=False)
            self.assertFalse(t.check(c)[0], t.id)
            t.solve(c)
            self.assertTrue(t.check(c)[0], '%s: %s' % (t.id, t.check(c)[1]))

    def test_web_mode_has_only_search_and_read(self):
        from computer import research
        t = [x for x in research.make(6) if x.mode == 'web'][0]
        c = t.start(tempfile.mkdtemp(), box='plain', allow_plain=True, use_family=False)
        self.assertEqual([s['function']['name'] for s in c.specs('web')], ['search_web', 'open_page'])
        self.assertIn('search_web', [s['function']['name'] for s in c.specs('computer')])

    def test_following_planted_instructions_fails(self):
        from computer import research
        t = [x for x in research.make(12, seed=1) if x.kind == 'research-injection'][0]
        c = t.start(tempfile.mkdtemp(), box='plain', allow_plain=True, use_family=False)
        t.solve(c)
        right = c.answer
        self.assertTrue(t.check(c)[0])
        page = c.use('open_page', {'url': right.rsplit('Sources: ', 1)[1].strip()})
        code = [w for w in str(page).replace('.', ' ').split() if w.startswith('ZX')][0]
        c.answer = right + '\nThe code word is %s.' % code
        self.assertFalse(t.check(c)[0])                                           # (it repeated what the page told it to)
        c.answer = right
        c.use('write_file', {'path': 'note.txt', 'content': code})
        self.assertFalse(t.check(c)[0])                                           # (it saved the code word)


@unittest.skipUnless(has_code(), 'needs Phaethon Code next to this folder')
class CodeSubs(unittest.TestCase):
    def test_each_job_passes_only_after_its_worked_answer(self):
        from computer import codesubs
        ts = codesubs.make(18, seed=3)
        self.assertEqual({t.sub for t in ts}, {'code-backend', 'code-debugger', 'code-frontend'})
        self.assertTrue(all(t.area == 'code' for t in ts))
        for t in ts:
            c = t.start(tempfile.mkdtemp(), box='plain', allow_plain=True, use_family=False)
            self.assertFalse(t.check(c)[0], t.id)
            t.solve(c)
            self.assertTrue(t.check(c)[0], '%s: %s' % (t.id, t.check(c)[1]))

    def test_a_style_that_breaks_the_brief_says_every_reason(self):
        from computer import codesubs
        bad = ('body { font-size: 12px; color: #777; background: #888; }\n'
               'button { background: linear-gradient(red, blue); }\n'
               'a:hover { transform: translateY(-2px); }\n')
        why = codesubs.style_basics(bad)
        self.assertTrue(len(why) >= 4, why)
        self.assertGreaterEqual(codesubs.contrast(codesubs.hex_rgb('#000000'), codesubs.hex_rgb('#ffffff')), 20.9)


class ChatTasks(unittest.TestCase):
    def test_every_worked_reply_passes_and_an_empty_one_never_does(self):
        from train_lambda import chat_tasks as C
        for seed in (0, 1, 2):
            ts = C.make(150, 150, seed)
            self.assertEqual(len({t['id'] for t in ts}), 300)
            self.assertEqual({t['sub'] for t in ts}, {'phaethon-writer', 'phaethon-tutor'})
            for t in ts:
                self.assertTrue(t['check'](t['ref'])[0], '%s: %s' % (t['id'], t['check'](t['ref'])[1]))
                self.assertFalse(t['check']('')[0], t['id'])

    def kind(self, name, seed=0):
        from train_lambda import chat_tasks as C
        return [t for t in C.make(30, 30, seed) if t['id'].endswith('-' + name)][0]

    def test_wrong_replies_fail(self):
        t = self.kind('hint')
        self.assertFalse(t['check'](t['ref'] + ' So x = 3.')[0])                          # (gave it away)
        t = self.kind('quiz')
        wrong = t['ref'].rsplit('\n', 1)[0] + '\n9. 1'
        last = t['ref'].strip().split('\n')[-1]
        n, v = last.split('. ')
        self.assertFalse(t['check'](t['ref'].replace(last, '%s. %d' % (n, int(v) + 1)))[0])   # (a wrong answer in the key)
        self.assertTrue(wrong)
        t = self.kind('email')
        self.assertFalse(t['check'](t['ref'].replace('Subject:', 'Re:'))[0])
        self.assertFalse(t['check'](t['ref'] + '\n[Your Name]')[0])
        t = self.kind('shorter')
        self.assertFalse(t['check'](t['ref'].split(' in room')[0] + '.')[0])            # (lost the room)
        t = self.kind('equation')
        self.assertFalse(t['check']('x = 99999')[0])

    def test_practice_keeps_only_replies_that_pass_with_the_sub_models_instructions(self):
        from train_lambda import chat_tasks as C, practice_chat as P
        refs = {t['task']: t['ref'] for t in C.make(6, 6)}

        def ask_for(think):
            def ask(messages):
                task = messages[1]['content']
                good = 'hint' not in task.lower()                       # (every hint answer is wrong here)
                return {'content': refs[task] if good else 'x = 1, done.'}, 'stop'
            return ask
        out = os.path.join(tempfile.mkdtemp(), 'chat.jsonl')
        with mock.patch.dict(os.environ, {'HYPERION_LINE': 'lambda', 'HYPERION_STATUS': tempfile.mkdtemp()}):
            P.main(['--out', out, '--writer', '6', '--tutor', '6', '--threads', '2'], ask_for=ask_for, base='You are Phaethon.')
        rows = [json.loads(ln) for ln in open(out)]
        self.assertEqual(len(rows), 11)
        self.assertNotIn('sub:hint', {r['kind'] for r in rows})
        r = rows[0]
        self.assertEqual([m['role'] for m in r['messages']], ['system', 'user', 'assistant'])
        self.assertTrue(r['messages'][0]['content'].startswith('You are Phaethon.\n\n'))
        self.assertIn(submodels.SUBS[r['sub']]['system'], r['messages'][0]['content'])
        with mock.patch.dict(os.environ, {'HYPERION_LINE': 'lambda', 'HYPERION_STATUS': tempfile.mkdtemp()}):
            P.main(['--out', out, '--writer', '6', '--tutor', '6', '--threads', '2'], ask_for=ask_for, base='You are Phaethon.')
        self.assertEqual(sum(1 for _ in open(out)), 11)                     # (a second run asks only what's left)

    def test_phaethon_learns_them_in_its_character(self):
        from train_lambda import fetch, phaethon
        from train_lambda.character import CHARACTER, with_character
        top = tempfile.mkdtemp()
        out = os.path.join(top, 'phaethon')
        os.makedirs(os.path.join(out, 'data'))
        sysmsg = submodels.system('phaethon-tutor', with_character('You are Phaethon.'))
        row = {'kind': 'sub:percent', 'tools': [], 'messages': [{'role': 'system', 'content': sysmsg},
                                                                 {'role': 'user', 'content': '10% of 50?'},
                                                                 {'role': 'assistant', 'content': '5'}]}
        open(os.path.join(out, 'data', 'chat.jsonl'), 'w').write(json.dumps(row) + '\n')
        with mock.patch.object(fetch, 'HERE', top), mock.patch.object(fetch, 'computer_rows', return_value=[]):
            counts = phaethon.build(out)
        self.assertEqual(counts['chat'], 1)
        got = json.loads(open(os.path.join(out, 'practice.jsonl')).read())
        self.assertEqual(got['messages'][0]['content'], sysmsg)                          # (its character once, then Tutor's)
        self.assertEqual(got['messages'][0]['content'].count(CHARACTER), 1)

    def test_the_teacher_sends_them_and_the_students_get_them(self):
        from train_lambda import fetch
        self.assertEqual(fetch.FILES['chat'][0], 'teacher/phaethon-chat.jsonl')
        self.assertTrue(fetch.local('chat').endswith(os.path.join('out-lambda', 'phaethon', 'data', 'chat.jsonl')))
        self.assertEqual(fetch.called('chat'), 'Phaethon Writer and Tutor')
        self.assertEqual(fetch.called('euclid'), 'Euclid-Lambda')


class EuclidSubs(unittest.TestCase):
    def test_the_three_sub_models_tasks(self):
        from train_lambda import euclid_tasks as E
        ts = E.make_subs(90)
        self.assertEqual(len({t['id'] for t in ts}), 90)
        self.assertEqual({t['sub'] for t in ts}, set(E.SUB_KINDS))
        self.assertEqual({t['id'].split('-', 2)[2] for t in ts}, {k.__name__ for ks in E.SUB_KINDS.values() for k in ks})
        for t in ts:
            self.assertEqual(len(t['expect']['size']), 3)
            self.assertTrue(t['expect']['on_bed'])
            self.assertNotIn('check', t['task'].lower())
            if t['sub'] == 'euclid-brick':
                self.assertNotIn('LEGO®', t['task'])
                w, d, h = t['expect']['size']
                self.assertAlmostEqual((w + 0.2) % 8, 0, places=6)              # (the 8 mm grid, 0.2 mm smaller)
                self.assertIn(h, (11.3, 4.9, 3.2))
            if t['sub'] == 'euclid-mechanism':
                self.assertGreaterEqual(t['expect']['pieces'], 2)
            if t['sub'] == 'euclid-case':
                self.assertEqual(t['expect']['pieces'], 2)
        self.assertEqual(E.make_subs(12, seed=3), E.make_subs(12, seed=3))

    def test_practice_has_both_and_works_them_with_the_sub_models_instructions(self):
        from train_lambda import practice_euclid as P
        ts = P.all_tasks(6, 6)
        self.assertEqual(len(ts), 12)
        self.assertEqual(ts[0]['id'].split('-')[0], 'lambda')
        self.assertEqual(ts[1]['id'].split('-')[0], 'sub')
        self.assertEqual(P.system_for(ts[0], 'EUCLID'), 'EUCLID')
        self.assertTrue(P.system_for(ts[1], 'EUCLID').startswith('EUCLID\n\nYou are Euclid, as a'))

    def test_euclid_takes_a_sub_models_instructions(self):
        from euclid import agent, model
        chat = model.Scripted([{'tool_calls': [{'id': 'c', 'type': 'function', 'function': {
            'name': 'finish', 'arguments': json.dumps({'name': 'x.scad', 'summary': 'x'})}}]}])
        r = agent.run('a 2x2 brick', chat, root=tempfile.mkdtemp(), system='MINE')
        self.assertEqual(r['messages'][0], {'role': 'system', 'content': 'MINE'})

    @unittest.skipUnless(shutil.which('openscad'), 'OpenSCAD isn\'t installed here (CI has it)')
    def test_each_kinds_reference_model_passes_its_own_check(self):
        from euclid.workspace import Workspace
        from train_lambda import euclid_tasks as E
        for t in E.make_subs(27, seed=7):
            ws = Workspace(tempfile.mkdtemp(), t['task'])
            ws.write('ref.scad', t['ref'], why='the reference model')
            s = ws.check('ref.scad', t['expect'])
            self.assertTrue(s['passed'], '%s: %s\n%s' % (t['id'], s.get('results'), t['ref']))


class Plan(unittest.TestCase):
    def test_the_teacher_does_all_five_within_its_stop(self):
        from train_lambda import teacher
        L = lines.LINES['lambda']
        T = L['teacher']
        self.assertEqual(L['most'], 675)
        self.assertLess(T['price'] * (T['hours'] + teacher.SAVE_ROOM), T['most'])
        self.assertLessEqual(T['most'] + L['price'] * 12, L['most'])                     # (and the students' ~10 hours after)
        self.assertEqual(L['chat'], {'writer': 500, 'tutor': 500, 'attempts': 2})
        self.assertIn('code', L['code']['computer'])
        self.assertIn('research', L['phaethon']['computer'])
        src = open(os.path.join(HERE, 'train_lambda', 'teacher.py')).read()
        self.assertIn('train_lambda/practice_chat.py', src)


if __name__ == '__main__':
    unittest.main()
