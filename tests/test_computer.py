"""Each model's own computer (computer/): its browser, its record, the everyday tasks and their checks, and how Lambda's
teacher practises on it. Needs Phaethon Code next to this folder (its box and file tools); skipped without it."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def has_code():
    try:
        from common.paths import repo
        repo('code')
        return True
    except SystemExit:
        return False


class Site:
    def __init__(self):
        self.got = []

    def handle(self, method, path, q):
        from computer.browser import NotFound
        if path == '/':
            return ('<title>Home</title><h1>Hello</h1><a href="/a">First</a> <a href="/b?x=1">Second</a>'
                    '<script>var hidden = 1;</script><table><tr><th>Name</th><th>Price</th></tr><tr><td>Mug</td><td>$4</td></tr></table>'
                    '<form method="post" action="/send"><input name="who"><input type="hidden" name="k" value="7">'
                    '<select name="size"><option value="s">Small</option><option value="l" selected>Large</option></select>'
                    '<input type="checkbox" name="t" value="a" checked><input type="checkbox" name="t" value="b">'
                    '<button>Send it</button></form>')
        if path == '/send':
            self.got.append((method, q))
            return '<title>Sent</title><p>thanks</p>'
        if path == '/go':
            return ('redirect', '/a')
        if path in ('/a', '/b'):
            return '<title>%s</title><p>%s</p>' % (path, q)
        raise NotFound()


@unittest.skipUnless(has_code(), 'needs Phaethon Code next to this folder')
class Browser(unittest.TestCase):
    def setUp(self):
        from computer import Computer
        self.d = tempfile.mkdtemp()
        self.site = Site()
        self.c = Computer(self.d, box='plain', allow_plain=True, use_family=False, sites={'home.test': self.site})

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_a_page_reads_as_text_with_numbered_links_tables_and_forms(self):
        out = self.c.use('open_page', {'url': 'home.test'})
        self.assertIn('Page: Home', out)
        self.assertIn('First [1]', out)
        self.assertIn('Name | Price', out)
        self.assertIn('Mug | $4', out)
        self.assertNotIn('hidden = 1', out)                           # (scripts aren't text)
        self.assertIn('form 1 (POST to /send)', out)
        self.assertIn('size (choose: Small, Large)', out)
        self.assertIn('[Send it] button', out)
        self.assertIn('Address: https://home.test/b?x=1', self.c.use('click', {'link': 2}))
        self.assertIn('Page: Home', self.c.use('back', {}))

    def test_a_form_keeps_what_it_had_and_takes_choices_by_name_or_words(self):
        self.c.use('open_page', {'url': 'home.test'})
        self.c.use('fill_form', {'fields': {'who': 'Ava', 'size': 'Small', 't': ['b']}})
        method, q = self.site.got[-1]
        self.assertEqual((method, q['who'], q['k'], q['size'], q['t']), ('POST', ['Ava'], ['7'], ['s'], ['b']))
        self.c.use('back', {})
        self.c.use('fill_form', {'fields': {'who': 'Ben'}})
        self.assertEqual((self.site.got[-1][1]['size'], self.site.got[-1][1]['t']), (['l'], ['a']))   # (as they were)
        self.assertIn('this page has no forms', self.c.use('fill_form', {'fields': {'who': 'x'}}))   # (the thank-you page)
        self.c.use('back', {})
        self.assertIn('no field nope', self.c.use('fill_form', {'fields': {'nope': 1}}))
        self.assertIn('size can be Small, Large, not huge', self.c.use('fill_form', {'fields': {'size': 'huge'}}))

    def test_offline_it_opens_only_its_own_sites_and_online_never_a_private_address(self):
        from computer.browser import Browser as B, _public
        self.assertIn('isn\'t online', self.c.use('open_page', {'url': 'https://example.org'}))
        self.assertIn('only web addresses', self.c.use('open_page', {'url': 'file:///etc/passwd'}))
        for host in ('127.0.0.1', 'localhost', '10.1.2.3', '169.254.169.254', '192.168.0.1'):
            with self.assertRaises(ValueError):
                _public(host)
        b = B(internet=True, fetch=lambda url, method, params: '<title>Out there</title><p>%s</p>' % url)
        self.assertIn('Page: Out there', b.open('https://example.org/x'))
        self.assertIn('Address: https://home.test/a', self.c.use('open_page', {'url': 'home.test/go'}))  # (a redirect)
        self.assertIn('Status: 404', self.c.use('open_page', {'url': 'home.test/nothing'}))


@unittest.skipUnless(has_code(), 'needs Phaethon Code next to this folder')
class TheComputer(unittest.TestCase):
    def test_every_step_is_recorded_where_the_model_cant_change_it(self):
        from computer import Computer
        d = tempfile.mkdtemp()
        c = Computer(d, box='plain', allow_plain=True, use_family=False, sites={'home.test': Site()})
        self.assertIn('exit code 0', c.use('run', {'command': 'mkdir -p a && echo hi > a/b.txt'}))
        c.use('read_file', {'path': 'a/b.txt'})
        c.use('open_page', {'url': 'home.test'})
        self.assertIn('outside', c.use('read_file', {'path': '../record.json'}))
        self.assertIn('no tool called', c.use('nope', {}))
        c.use('done', {'summary': 'made a/b.txt'})
        rec = json.load(open(c.save()))
        self.assertEqual([s['kind'] for s in rec['steps']], ['terminal', 'files', 'browser', 'files', 'models', 'done'])
        self.assertEqual(rec['steps'][2]['page']['title'], 'Home')
        self.assertEqual(rec['files'], [{'path': 'a/', 'size': None}, {'path': 'a/b.txt', 'size': 3}])
        self.assertEqual((rec['done'], rec['kind'], rec['online']), ('made a/b.txt', 'computer', False))
        self.assertFalse(os.path.exists(os.path.join(c.home, 'record.json')))
        shutil.rmtree(d)

    def test_it_wont_run_commands_unboxed_unless_told_it_may(self):
        from computer import Computer
        with self.assertRaises(ValueError):
            Computer(tempfile.mkdtemp(), box='plain')

    def test_a_model_works_until_it_has_said_done_and_told_the_person(self):
        from computer import Computer, agent
        replies = iter([
            {'content': '', 'tool_calls': [{'id': 'c1', 'function': {'name': 'write_file', 'arguments': '{"path": "x.txt", "content": "1"}'}}]},
            {'content': '', 'tool_calls': [{'id': 'c2', 'function': {'name': 'done', 'arguments': {'summary': 'wrote x.txt'}}}]},
            {'content': 'I wrote x.txt for you.'}])
        c = Computer(tempfile.mkdtemp(), box='plain', allow_plain=True, use_family=False)
        r = agent.run('write x.txt', lambda m, s: next(replies), c)
        self.assertEqual((r['done'], r['answer'], r['steps']), ('wrote x.txt', 'I wrote x.txt for you.', 3))
        self.assertEqual([m['role'] for m in r['messages']], ['system', 'user', 'assistant', 'tool', 'assistant', 'tool', 'assistant'])
        self.assertEqual(open(os.path.join(c.home, 'x.txt')).read().strip(), '1')


@unittest.skipUnless(has_code(), 'needs Phaethon Code next to this folder')
class Tasks(unittest.TestCase):
    def test_every_kind_passes_its_check_only_once_its_worked_answer_is_done(self):
        from computer import tasks
        mode, problems = tasks.selftest(count=2 * len(tasks.KINDS), seed=3, box='plain')
        self.assertEqual(problems, [])

    def test_the_same_seed_makes_the_same_tasks_and_every_kind_comes_up(self):
        from computer import tasks
        a, b = tasks.make(40, seed=5), tasks.make(40, seed=5)
        self.assertEqual([(t.id, t.task) for t in a], [(t.id, t.task) for t in b])
        self.assertEqual({t.kind for t in a} | ({'git'} if not shutil.which('git') else set()), set(tasks.NAMES))
        self.assertTrue(all(t.area in ('web', 'files', 'terminal') for t in a))
        self.assertTrue(all('.test' not in t.task or t.area == 'web' for t in a))

    def test_a_wrong_answer_doesnt_pass(self):
        from computer import tasks
        t = [x for x in tasks.make(16, seed=4) if x.kind == 'clinic'][0]
        c = t.start(tempfile.mkdtemp(), box='plain', allow_plain=True, use_family=False)
        c.use('open_page', {'url': 'clinic.test/book'})
        c.use('fill_form', {'fields': {'name': 'Someone Else', 'day': 'Friday', 'time': '16:30'}})
        self.assertFalse(t.check(c)[0])


@unittest.skipUnless(has_code(), 'needs Phaethon Code next to this folder')
class Practice(unittest.TestCase):
    def test_only_finished_checked_runs_are_kept_with_the_persons_words(self):
        from train_lambda import practice_computer as P

        def chat(messages, specs):                     # (says the clinic is shut: right only for that kind)
            if messages[-1]['role'] == 'user':
                return {'content': '', 'tool_calls': [{'id': 'd', 'function': {'name': 'done', 'arguments': json.dumps(
                    {'summary': 'The clinic is closed at weekends, so nothing was booked.'})}}]}
            return {'content': 'The clinic is closed at weekends, so I couldn\'t book it.'}
        out = tempfile.mkdtemp()
        with mock.patch.dict(os.environ, {'HYPERION_LINE': 'lambda', 'HYPERION_STATUS': tempfile.mkdtemp()}):
            P.main(['--out', out, '--count', '16', '--research', '0', '--code', '0', '--attempts', '1', '--threads', '2', '--box', 'plain'],
                   chat=chat)
        rows = [json.loads(ln) for ln in open(os.path.join(out, 'practice.jsonl'))]
        self.assertEqual([(r['kind'], r['area']) for r in rows], [('clinic-closed', 'web')])
        m = rows[0]['messages']
        self.assertEqual([x['role'] for x in m], ['system', 'user', 'assistant', 'tool', 'assistant'])
        self.assertTrue(m[1]['content'].startswith('Book a'))
        self.assertIsInstance(m[2]['tool_calls'][0]['function']['arguments'], dict)
        self.assertIn('open_page', [s['function']['name'] for s in rows[0]['tools']])

    def test_phaethon_learns_every_area_and_phaethon_code_the_terminal_ones(self):
        from train_lambda import fetch
        top = tempfile.mkdtemp()
        p = os.path.join(top, 'out-lambda', 'computer', 'practice.jsonl')
        os.makedirs(os.path.dirname(p))
        with open(p, 'w') as f:
            for area in ('web', 'files', 'terminal', 'terminal'):
                f.write(json.dumps({'area': area, 'messages': [], 'tools': []}) + '\n')
        with mock.patch.object(fetch, 'HERE', top):
            self.assertEqual(len(fetch.computer_rows('phaethon')), 4)
            self.assertEqual([r['area'] for r in fetch.computer_rows('code')], ['terminal', 'terminal'])
            self.assertEqual(fetch.computer_rows('euclid'), [])
            self.assertEqual(fetch.computer_rows('code', 'aether'), [])


    def test_phaethons_learning_data_has_its_computer_jobs_in_its_character(self):
        from train_lambda import fetch, phaethon
        from train_lambda.character import CHARACTER
        top = tempfile.mkdtemp()
        p = os.path.join(top, 'out-lambda', 'computer', 'practice.jsonl')
        os.makedirs(os.path.dirname(p))
        row = {'area': 'files', 'tools': [{'type': 'function', 'function': {'name': 'run'}}], 'messages': [
            {'role': 'system', 'content': 'You have your own computer.'}, {'role': 'user', 'content': 'sort my photos'},
            {'role': 'assistant', 'content': 'Done: they are in Photos/.'}]}
        open(p, 'w').write(json.dumps(row) + '\n')
        out = os.path.join(top, 'phaethon')
        os.makedirs(out)
        with mock.patch.object(fetch, 'HERE', top):
            counts = phaethon.build(out)
        self.assertEqual(counts['computer'], 1)
        got = json.loads(open(os.path.join(out, 'practice.jsonl')).read())
        self.assertIn(CHARACTER[:40], got['messages'][0]['content'])
        self.assertIn('You have your own computer.', got['messages'][0]['content'])


@unittest.skipUnless(has_code(), 'needs Phaethon Code next to this folder')
class Hosted(unittest.TestCase):
    """Helios's computers: one step per request, saved in between, on whichever worker gets the next one."""
    def setUp(self):
        self.top = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {'HYPERION_COMPUTERS': self.top})
        self.env.start()
        from computer import host
        self.host = host
        self.cid = 'chat-0123456789abcdef'

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.top, ignore_errors=True)

    def step(self, name, args, cid=None):
        return self.host.handle({'computer': cid or self.cid, 'name': name, 'args': args}, box='plain', allow_plain=True)

    def test_it_carries_on_from_one_request_to_the_next(self):
        self.step('run', {'command': 'mkdir notes && echo milk > notes/list.txt'})
        out = self.step('read_file', {'path': 'notes/list.txt'})
        self.assertIn('milk', out['text'])
        self.assertEqual(out['step']['n'], 2)
        self.assertEqual([f['path'] for f in out['files']], ['notes/', 'notes/list.txt'])
        rec = self.host.handle({'computer': self.cid, 'look': True})['record']
        self.assertEqual([s['tool'] for s in rec['steps']], ['run', 'read_file'])
        self.assertTrue(rec['online'])
        self.assertIn('outside', self.step('read_file', {'path': '../state.json'})['text'])
        self.assertIn('outside', self.step('read_file', {'path': '../../' + self.cid + '/record.json'})['text'])
        self.assertEqual(self.host.handle({'computer': 'chat-0000000000000000', 'look': True})['record'], None)   # (another one: empty)

    def test_its_browser_carries_on_too(self):
        from computer import Computer
        d = tempfile.mkdtemp()
        c = Computer(d, box='plain', allow_plain=True, use_family=False, sites={'home.test': Site()})
        c.use('open_page', {'url': 'home.test'})
        c.use('click', {'link': 1})
        c.save()
        again = Computer(d, box='plain', allow_plain=True, use_family=False, sites={'home.test': Site()})
        self.assertTrue(again.carry_on())
        self.assertIn('Page: Home', again.use('back', {}))
        self.assertEqual(len(again.steps), 3)

    def test_it_says_no_to_what_it_shouldnt_do(self):
        with self.assertRaises(ValueError):
            self.step('run', {'command': 'ls'}, cid='../etc')
        with self.assertRaises(ValueError):
            self.step('kepler_sum', {})
        self.assertIn('private network', self.step('open_page', {'url': 'http://127.0.0.1:8080'})['text'])
        with mock.patch.object(self.host, 'MOST_HOME_MB', 0):
            self.step('run', {'command': 'echo x > a.txt'})
            self.assertIn('over 0 MB', self.step('write_file', {'path': 'b.txt', 'content': 'y'})['text'])
            self.assertIn('exit code 0', self.step('run', {'command': 'rm a.txt'})['text'])   # (cleaning up still works)
        self.assertEqual(self.host.handle({'computer': self.cid, 'forget': True}), {'forgot': True})
        self.assertFalse(os.path.exists(os.path.join(self.top, self.cid)))

    def test_a_computer_nobody_has_used_for_a_month_goes(self):
        self.step('run', {'command': 'true'})
        self.step('run', {'command': 'true'}, cid='chat-ffffffffffffffff')
        old = time_ago = __import__('time').time() - 31 * 86400
        os.utime(os.path.join(self.top, self.cid, 'state.json'), (old, time_ago))
        self.assertEqual(self.host.sweep(self.top), 1)
        self.assertEqual(sorted(os.listdir(self.top)), ['chat-ffffffffffffffff'])

    def test_the_api_lists_the_computers_tools_when_it_keeps_computers(self):
        from serve import handler
        kit = handler._computer_kit()
        self.assertIn('open_page', [s['function']['name'] for s in kit['tools']])
        self.assertIn('own computer', kit['system'])
        with mock.patch.dict(os.environ, {'HYPERION_COMPUTERS': ''}), mock.patch('os.path.isdir', lambda p: False if p == '/runpod-volume' else os.path.exists(p)):
            self.assertIsNone(handler._computer_kit())

    def test_it_searches_the_web_only_with_a_search_key(self):
        from computer import web
        with mock.patch.dict(os.environ, {'TAVILY_API_KEY': ''}):
            self.assertNotIn('search_web', self.host.names())
            self.assertIsNone(self.host.web_kit())
            with self.assertRaises(ValueError):
                self.host.web_step({'name': 'search_web', 'args': {'query': 'x'}})
        with mock.patch.dict(os.environ, {'TAVILY_API_KEY': 'tvly-test'}):
            self.assertIn('search_web', self.host.names())
            self.assertEqual([t['function']['name'] for t in self.host.web_kit()['tools']], ['search_web', 'open_page'])
            engine = web.Practice([('a.test/x', 'Harbor Bridge', 'The Harbor Bridge opened in 1931.')])
            with mock.patch.object(web, 'from_env', return_value=engine):
                out = self.step('search_web', {'query': 'harbor bridge'})
                self.assertIn('a.test/x', out['text'])
                self.assertEqual(out['step']['results'][0]['url'], 'a.test/x')
            out = self.host.web_step({'name': 'search_web', 'args': {'query': 'harbor bridge'}}, search=engine)
            self.assertEqual(out['results'][0]['url'], 'a.test/x')

    def test_a_search_that_fails_says_why_to_the_model(self):
        class Down:
            def search(self, q, n):
                raise ValueError('the search service\'s limit for this month or minute is used up; try again later')
        out = self.host.web_step({'name': 'search_web', 'args': {'query': 'x'}}, search=Down())
        self.assertTrue(out['text'].startswith('error: the search service'))
        with self.assertRaises(ValueError):
            self.host.web_step({'name': 'run', 'args': {}}, search=Down())


class SubModelKit(unittest.TestCase):
    def test_lambda_lists_its_sub_models_and_older_lines_dont(self):
        from common import lines
        self.assertTrue(lines.get('lambda').get('submodels'))
        self.assertFalse(lines.get('aether').get('submodels'))
        src = open(os.path.join(HERE, 'serve', 'handler.py')).read()
        self.assertIn("lines.get(line).get('submodels')", src)
        self.assertIn("if do == 'web':", src)

if __name__ == '__main__':
    unittest.main()
