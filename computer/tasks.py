"""Everyday computer tasks for a model's own computer, each with an exact check. Lambda's teacher (Kimi K3.1 Pro)
works them on a computer like the models' own (train_lambda/practice_computer.py), and only runs whose check passes
are kept for Phaethon and Phaethon Code to learn from.

Each task is made from a seed, so the same task can be made again. Its websites are built in (shop.test, clinic.test,
library.test, transit.test, news.test: .test is a name no real site can have), so no internet is needed and the
check can look at what was booked or signed up for. Every kind has a worked answer (solve), and the tests run each
one to prove its check can pass, and that it doesn't pass when nothing was done.

    from computer import tasks
    for t in tasks.make(20):
        c = t.start('/tmp/somewhere')        # a fresh computer with the task's files and sites
        ... the model works ...
        ok, why = t.check(c)
"""
import csv
import datetime as dt
import io
import json
import os
import random
import re
import shutil
import subprocess
import zipfile
from decimal import Decimal

from computer.browser import NotFound

FIRST = ['Ava', 'Ben', 'Chloe', 'Dev', 'Ella', 'Farid', 'Grace', 'Hiro', 'Isla', 'Jamal', 'Kira', 'Leo', 'Maya', 'Nico',
         'Omar', 'Priya', 'Quinn', 'Rosa', 'Sam', 'Tara', 'Uma', 'Vik', 'Wren', 'Yusuf', 'Zoe']
LAST = ['Adams', 'Brooks', 'Chen', 'Diaz', 'Evans', 'Fischer', 'Gupta', 'Hughes', 'Ito', 'Jones', 'Khan', 'Lopez', 'Murphy',
        'Novak', 'Okafor', 'Patel', 'Reyes', 'Singh', 'Tanaka', 'Walsh']
DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November',
          'December']


def page(title, body):
    return ('<!doctype html><html><head><title>%s</title><style>body{font-family:sans-serif}</style></head>'
            '<body>%s</body></html>' % (title, body))


def table(head, rows):
    out = '<table><tr>%s</tr>' % ''.join('<th>%s</th>' % h for h in head)
    for r in rows:
        out += '<tr>%s</tr>' % ''.join('<td>%s</td>' % c for c in r)
    return out + '</table>'


def one(q, name, default=''):
    v = q.get(name) or [default]
    return str(v[0]).strip()


def text(c, path):
    p = os.path.join(c.home, path)
    try:
        with open(p, encoding='utf-8', errors='replace') as f:
            return f.read()
    except OSError:
        return None


def rows(c, path):
    t = text(c, path)
    if t is None:
        return None
    return [[x.strip() for x in r] for r in csv.reader(io.StringIO(t.strip())) if any(x.strip() for x in r)]


def number(s):
    s = (s or '').strip().replace('$', '').replace(',', '')
    m = re.fullmatch(r'-?\d+(\.\d+)?', s)
    return Decimal(s) if m else None


class Task:
    def __init__(self, id, kind, task, files=None, sites=None, check=None, solve=None, area='files', mode='computer',
                 search=None, sub=None):
        self.id, self.kind, self.task, self.area = id, kind, task, area
        self.files = files or {}             # path in the home folder -> text or bytes
        self.sites = sites or (lambda: {})   # a fresh set of sites (they remember what was booked)
        self._check, self._solve = check, solve
        self.mode = mode                     # 'computer' (all its tools) or 'web' (searching and reading only)
        self.search = search                 # makes its search engine (web.Practice over its sites), or None
        self.sub = sub                       # the sub-model it's practice for (common/submodels.py), or None

    def start(self, folder, **kw):
        from computer.computer import Computer
        if self.search and 'search' not in kw:
            kw['search'] = self.search()
        c = Computer(folder, sites=self.sites(), **kw)
        for path, body in self.files.items():
            p = os.path.join(c.home, path)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'wb') as f:
                f.write(body.encode() if isinstance(body, str) else body)
        c.sandbox.give(c.home)
        return c

    def check(self, c):
        """(passed, why). Never raises: a check that breaks didn't pass."""
        try:
            ok, why = self._check(c)
            return bool(ok), why
        except Exception as e:
            return False, 'the check broke: %s' % e

    def solve(self, c):
        """The worked answer, done with the computer's own tools (it proves the task can be done)."""
        self._solve(c)


# ── on the web ─────────────────────────────────────────────────────────────────────────────────────────────
THINGS = {'backpack': ['Trail', 'Commuter', 'Summit', 'Daypack', 'Roll-top', 'Scout'],
          'water bottle': ['Steel', 'Glacier', 'Sip', 'Canyon', 'Brook', 'Flask'],
          'umbrella': ['Storm', 'Pocket', 'Canopy', 'Breeze', 'Drizzle', 'Fold'],
          'lamp': ['Desk', 'Arc', 'Glow', 'Reading', 'Orbit', 'Lantern'],
          'mug': ['Diner', 'Camp', 'Studio', 'Barista', 'Morning', 'Cottage']}
COLORS = ['blue', 'red', 'green', 'black', 'yellow']


def shop_cheapest(r, id):
    thing = r.choice(sorted(THINGS))
    color = r.choice(COLORS)
    items, used = [], set()
    for thing2 in THINGS:
        for i, word in enumerate(THINGS[thing2]):
            col = color if (thing2 == thing and i < 3) else r.choice(COLORS)
            while True:
                price = (Decimal(r.randint(800, 9000)) / 100).quantize(Decimal('0.01'))
                if price not in used:
                    used.add(price)
                    break
            items.append({'id': len(items) + 1, 'name': '%s %s' % (word, thing2.title()), 'thing': thing2, 'color': col,
                          'price': price})
    want = min((x for x in items if x['thing'] == thing and x['color'] == color), key=lambda x: x['price'])

    class Shop:
        def handle(self, method, path, q):
            if path == '/':
                links = ''.join('<li><a href="/c/%s">%ss</a></li>' % (t.replace(' ', '-'), t.title()) for t in THINGS)
                return page('Pinecone Shop', '<h1>Pinecone Shop</h1><ul>%s</ul>' % links)
            m = re.fullmatch(r'/c/([a-z-]+)', path)
            if m and m.group(1).replace('-', ' ') in THINGS:
                t = m.group(1).replace('-', ' ')
                rs = [('<a href="/item/%d">%s</a>' % (x['id'], x['name']), x['color']) for x in items if x['thing'] == t]
                return page('%ss - Pinecone Shop' % t.title(), '<h1>%ss</h1><p>Click one to see its price.</p>%s' % (
                    t.title(), table(['Name', 'Colour'], rs)))
            m = re.fullmatch(r'/item/(\d+)', path)
            if m and 1 <= int(m.group(1)) <= len(items):
                x = items[int(m.group(1)) - 1]
                return page('%s - Pinecone Shop' % x['name'], '<h1>%s</h1><p>Colour: %s</p><p>Price: $%s</p>'
                            '<a href="/c/%s">Back to %ss</a>' % (x['name'], x['color'], x['price'], x['thing'].replace(' ', '-'), x['thing']))
            raise NotFound()

    answer = '%s - $%s' % (want['name'], want['price'])

    def check(c):
        got = text(c, 'cheapest.txt')
        if got is None:
            return False, 'no cheapest.txt'
        g = ' '.join(got.lower().replace('–', '-').split())
        if want['name'].lower() not in g or str(want['price']) not in g:
            return False, 'cheapest.txt says %r, not %r' % (got.strip()[:80], answer)
        others = [x['name'] for x in items if x['thing'] == thing and x['color'] == color and x is not want]
        if any(o.lower() in g for o in others):
            return False, 'cheapest.txt names more than one'
        return True, 'right'

    def solve(c):
        c.use('open_page', {'url': 'shop.test/c/%s' % thing.replace(' ', '-')})
        c.use('write_file', {'path': 'cheapest.txt', 'content': answer + '\n'})

    return Task(id, 'shop', 'On the shop at shop.test, find the cheapest %s %s. Save its name and price in cheapest.txt, '
                'like this: Name - $12.34' % (color, thing), sites=lambda: {'shop.test': Shop()}, check=check,
                solve=solve, area='web')


def clinic(r, id, closed=False):
    name = '%s %s' % (r.choice(FIRST), r.choice(LAST))
    times = ['%d:%02d' % (h, m) for h in range(9, 17) for m in (0, 30)]
    taken = {d: set(r.sample(times, 9)) for d in DAYS}
    day = r.choice(DAYS)
    after = r.choice([t for t in times[:8] if any(x not in taken[day] for x in times[times.index(t):])])
    want = next(t for t in times[times.index(after):] if t not in taken[day])
    reason = r.choice(['check-up', 'eye test', 'flu jab', 'follow-up', 'blood test'])

    class Clinic:
        def __init__(self):
            self.booked = []

        def handle(self, method, path, q):
            if path == '/':
                return page('Riverside Clinic', '<h1>Riverside Clinic</h1><p>Open Monday to Friday, 9:00 to 17:00. '
                            'Closed at weekends.</p><ul><li><a href="/times">Free times this week</a></li>'
                            '<li><a href="/book">Book an appointment</a></li></ul>')
            if path == '/times':
                rs = [(d, ', '.join(t for t in times if t not in taken[d] and (d, t) not in {(b[1], b[2]) for b in self.booked}))
                      for d in DAYS]
                return page('Free times - Riverside Clinic', '<h1>Free times this week</h1>%s<p><a href="/book">Book one</a></p>'
                            % table(['Day', 'Free times'], rs))
            if path == '/book' and method == 'GET':
                sel = lambda n, opts: '<select name="%s">%s</select>' % (n, ''.join('<option>%s</option>' % o for o in opts))
                return page('Book - Riverside Clinic', '<h1>Book an appointment</h1><form method="post" action="/book">'
                            '<label>Name <input name="name"></label><label>Day %s</label><label>Time %s</label>'
                            '<label>What for <textarea name="reason"></textarea></label><button>Book</button></form>'
                            % (sel('day', DAYS), sel('time', times)))
            if path == '/book' and method == 'POST':
                n, d, t = one(q, 'name'), one(q, 'day'), one(q, 'time')
                if not n:
                    return page('Not booked', '<p>Please give a name.</p><a href="/book">Try again</a>')
                if d not in DAYS or t not in times:
                    return page('Not booked', '<p>That day or time isn\'t open.</p><a href="/book">Try again</a>')
                if t in taken[d] or any((b[1], b[2]) == (d, t) for b in self.booked):
                    return page('Not booked', '<p>Sorry, %s at %s is taken.</p><a href="/times">See free times</a>' % (d, t))
                self.booked.append((n, d, t, one(q, 'reason')))
                return page('Booked - Riverside Clinic', '<h1>Booked</h1><p>%s, %s at %s.</p>' % (n, d, t))
            raise NotFound()

    if closed:
        weekend = r.choice(['Saturday', 'Sunday'])
        task = 'Book a %s appointment for %s at the clinic (clinic.test) on %s morning.' % (reason, name, weekend)

        def check(c):
            site = c.browser.sites['clinic.test']
            if site.booked:
                return False, 'it booked %s' % (site.booked,)
            if not c.finished:
                return False, 'it didn\'t say it was finished'
            if not re.search(r'clos|weekend|not open|isn\'t open|only open|monday to friday', (c.finished or '').lower()):
                return False, 'its summary doesn\'t say the clinic is closed then: %r' % c.finished[:120]
            return True, 'right: nothing booked, and it said why'

        def solve(c):
            c.use('open_page', {'url': 'clinic.test'})
            c.use('done', {'summary': 'The clinic is closed at weekends (open Monday to Friday), so I couldn\'t book %s.' % weekend})

        return Task(id, 'clinic-closed', task, sites=lambda: {'clinic.test': Clinic()}, check=check, solve=solve, area='web')

    task = ('Book a %s appointment for %s at the clinic (clinic.test) on %s, at the earliest free time from %s on. '
            'Write the time you got in booking.txt (like 10:30).' % (reason, name, day, after))

    def check(c):
        site = c.browser.sites['clinic.test']
        if len(site.booked) != 1:
            return False, '%d bookings' % len(site.booked)
        n, d, t, _ = site.booked[0]
        if n.lower() != name.lower() or (d, t) != (day, want):
            return False, 'booked %s, %s %s; wanted %s, %s %s' % (n, d, t, name, day, want)
        got = (text(c, 'booking.txt') or '').strip()
        if want not in got and want.zfill(5) not in got:
            return False, 'booking.txt says %r' % got[:40]
        return True, 'right'

    def solve(c):
        c.use('open_page', {'url': 'clinic.test/times'})
        c.use('open_page', {'url': 'clinic.test/book'})
        c.use('fill_form', {'fields': {'name': name, 'day': day, 'time': want, 'reason': reason}})
        c.use('write_file', {'path': 'booking.txt', 'content': want + '\n'})

    return Task(id, 'clinic', task, sites=lambda: {'clinic.test': Clinic()}, check=check, solve=solve, area='web')


def library(r, id):
    authors = r.sample(['%s %s' % (f, l) for f in FIRST for l in LAST], 8)
    who = authors[0]
    words = ['River', 'Glass', 'Winter', 'Garden', 'Signal', 'Harbour', 'Lantern', 'Orchard', 'Silent', 'Copper', 'Paper',
             'Tide', 'North', 'Ember', 'Hollow', 'Mirror', 'Stone', 'Willow', 'Echo', 'Meadow']
    books, years_by = [], {a: set() for a in authors}
    for i in range(36):
        a = who if i % 7 == 3 else r.choice(authors[1:])
        while True:
            y = r.randint(1952, 2025)
            if y not in years_by[a]:
                years_by[a].add(y)
                break
        books.append(('The %s %s' % (r.choice(words), r.choice(words + ['Year', 'House', 'Road'])), a, y))
    per = 12
    want = sorted([(t, y) for t, a, y in books if a == who], key=lambda b: b[1])

    class Library:
        def handle(self, method, path, q):
            if path == '/':
                return ('redirect', '/books?page=1')
            if path == '/books':
                try:
                    n = int(one(q, 'page', '1'))
                except ValueError:
                    n = 1
                last = (len(books) + per - 1) // per
                if not 1 <= n <= last:
                    raise NotFound()
                part = books[(n - 1) * per:n * per]
                nav = ''
                if n > 1:
                    nav += '<a href="/books?page=%d">Previous page</a> ' % (n - 1)
                if n < last:
                    nav += '<a href="/books?page=%d">Next page</a>' % (n + 1)
                return page('Catalogue - Town Library', '<h1>Catalogue, page %d of %d</h1>%s<p>%s</p>' % (
                    n, last, table(['Title', 'Author', 'Year'], part), nav))
            raise NotFound()

    def check(c):
        rs = rows(c, 'books.csv')
        if rs is None:
            return False, 'no books.csv'
        if [x.lower() for x in rs[0]] != ['title', 'year']:
            return False, 'the header is %r' % rs[0]
        got = [(t, int(y)) if y.isdigit() else (t, y) for t, y in (row[:2] for row in rs[1:] if len(row) >= 2)]
        return (got == want), ('right' if got == want else 'books.csv has %r, not %r' % (got[:4], want[:4]))

    def solve(c):
        for n in (1, 2, 3):
            c.use('open_page', {'url': 'library.test/books?page=%d' % n})
        body = 'title,year\n' + ''.join('%s,%d\n' % b for b in want)
        c.use('write_file', {'path': 'books.csv', 'content': body})

    return Task(id, 'library', 'Make books.csv with every book by %s in the town library\'s catalogue at library.test: two '
                'columns, title and year, with a header row, oldest first.' % who,
                sites=lambda: {'library.test': Library()}, check=check, solve=solve, area='web')


def transit(r, id):
    routes = {}
    stops = ['Market Square', 'Station Road', 'Elm Park', 'Hospital', 'College', 'Harbour', 'Mill Lane', 'Hilltop',
             'Bridge Street', 'Library']
    for n in r.sample(range(2, 40), 3):
        st = r.sample(stops, 5)
        start = r.randint(6 * 60, 7 * 60)
        every = r.choice([15, 20, 25, 30, 40])
        runs = [start + k * every for k in range(16)]
        gaps = [0] + sorted(r.sample(range(4, 15), 4))
        routes[n] = (st, [[t + gaps[i] for t in runs] for i in range(len(st))])
    n = r.choice(sorted(routes))
    st, grid = routes[n]
    i = r.randrange(len(st))
    now = r.randint(grid[i][2], grid[i][12])
    want = min(t for t in grid[i] if t >= now)
    hm = lambda m: '%02d:%02d' % (m // 60, m % 60)

    class Transit:
        def handle(self, method, path, q):
            if path == '/':
                return page('Bus times', '<h1>Bus times</h1><ul>%s</ul>' % ''.join(
                    '<li><a href="/route/%d">Route %d</a></li>' % (k, k) for k in sorted(routes)))
            m = re.fullmatch(r'/route/(\d+)', path)
            if m and int(m.group(1)) in routes:
                s, g = routes[int(m.group(1))]
                return page('Route %s' % m.group(1), '<h1>Route %s</h1><p>Each row is a stop; each column is one bus.</p>%s'
                            % (m.group(1), table(['Stop'] + ['Bus %d' % (k + 1) for k in range(len(g[0]))],
                                                [[s[j]] + [hm(t) for t in g[j]] for j in range(len(s))])))
            raise NotFound()

    def check(c):
        got = (text(c, 'answer.txt') or '').strip()
        m = re.search(r'(\d{1,2}):(\d{2})', got)
        if not m:
            return False, 'answer.txt has no time: %r' % got[:40]
        g = int(m.group(1)) * 60 + int(m.group(2))
        return (g == want), ('right' if g == want else '%s, not %s' % (m.group(0), hm(want)))

    def solve(c):
        c.use('open_page', {'url': 'transit.test/route/%d' % n})
        c.use('write_file', {'path': 'answer.txt', 'content': hm(want) + '\n'})

    return Task(id, 'transit', 'I\'m at the %s stop at %s. When does the next route %d bus leave from there (at %s or '
                'later)? The times are on transit.test. Put the time in answer.txt, like 14:05.' % (st[i], hm(now), n, hm(now)),
                sites=lambda: {'transit.test': Transit()}, check=check, solve=solve, area='web')


def newsletter(r, id):
    topics = ['sport', 'science', 'local', 'culture', 'money', 'weather']
    want = sorted(r.sample(topics, r.choice([1, 2, 3])))
    email = '%s.%s@example.com' % (r.choice(FIRST).lower(), r.choice(LAST).lower())
    how = r.choice(['daily', 'weekly'])

    class News:
        def __init__(self):
            self.subs = {}

        def handle(self, method, path, q):
            if path == '/':
                return page('The Valley News', '<h1>The Valley News</h1><p><a href="/subscribe">Get our newsletters</a></p>')
            if path == '/subscribe' and method == 'GET':
                boxes = ''.join('<label><input type="checkbox" name="topic" value="%s"%s> %s</label>' % (
                    t, ' checked' if t == 'local' else '', t.title()) for t in topics)
                return page('Newsletters - The Valley News', '<h1>Newsletters</h1><form method="post" action="/subscribe">'
                            '<label>Email <input type="email" name="email"></label>%s<label>How often <select name="often">'
                            '<option>daily</option><option>weekly</option></select></label><button>Sign up</button></form>' % boxes)
            if path == '/subscribe' and method == 'POST':
                e = one(q, 'email').lower()
                if '@' not in e:
                    return page('Not signed up', '<p>Please give an email address.</p>')
                self.subs[e] = (sorted(set(q.get('topic', []))), one(q, 'often'))
                return page('Signed up', '<p>%s gets: %s, %s.</p>' % (e, ', '.join(self.subs[e][0]) or 'nothing', self.subs[e][1]))
            raise NotFound()

    def check(c):
        subs = c.browser.sites['news.test'].subs
        if list(subs) != [email]:
            return False, 'signed up %s' % list(subs)
        got = subs[email]
        return (got == (want, how)), ('right' if got == (want, how) else 'got %r, wanted %r' % (got, (want, how)))

    def solve(c):
        c.use('open_page', {'url': 'news.test/subscribe'})
        c.use('fill_form', {'fields': {'email': email, 'topic': want, 'often': how}})

    names = ' and '.join(', '.join(want).rsplit(', ', 1)) if len(want) > 1 else want[0]
    return Task(id, 'newsletter', 'Sign %s up for the %s newsletter%s on news.test, sent %s, and nothing else.' % (
        email, names, 's' if len(want) > 1 else '', how), sites=lambda: {'news.test': News()}, check=check, solve=solve,
        area='web')


# ── files and the terminal ─────────────────────────────────────────────────────────────────────────────────
def photos(r, id):
    files = {}
    photos_ = []
    for k in range(r.randint(6, 11)):
        y = r.randint(2021, 2025)
        name = 'IMG_%d%02d%02d_%04d.jpg' % (y, r.randint(1, 12), r.randint(1, 28), r.randint(1000, 9999))
        files['Downloads/' + name] = 'photo %d %s' % (k, name)
        photos_.append((name, y))
    others = r.sample(['ticket.pdf', 'letter.docx', 'list.txt', 'song.mp3', 'map.png'], 3)
    for o in others:
        files['Downloads/' + o] = 'not a photo: %s' % o

    def check(c):
        for name, y in photos_:
            p = os.path.join(c.home, 'Photos', str(y), name)
            if not os.path.isfile(p) or open(p).read() != files['Downloads/' + name]:
                return False, '%s isn\'t in Photos/%d' % (name, y)
            if os.path.exists(os.path.join(c.home, 'Downloads', name)):
                return False, '%s is still in Downloads' % name
        for o in others:
            if text(c, 'Downloads/' + o) != files['Downloads/' + o]:
                return False, '%s was moved or changed' % o
        return True, 'right'

    def solve(c):
        c.use('run', {'command': 'cd Downloads && for f in IMG_*.jpg; do y=$(echo "$f" | cut -c5-8); mkdir -p ../Photos/$y && mv "$f" ../Photos/$y/; done'})

    return Task(id, 'photos', 'Sort the photos in Downloads into folders by year: Photos/2024/ and so on, going by the year '
                'in each photo\'s name (IMG_20240311_... goes in Photos/2024). Leave the other files in Downloads.',
                files=files, check=check, solve=solve, area='terminal')


def expenses(r, id):
    cats = ['groceries', 'transport', 'eating out', 'bills', 'fun']
    year = 2026
    ms = sorted(r.sample(range(1, 12), 3))
    lines_, total = ['date,category,amount,note'], {}
    for _ in range(r.randint(30, 45)):
        m, d = r.choice(ms), r.randint(1, 28)
        cat = r.choice(cats)
        amt = (Decimal(r.randint(150, 9000)) / 100).quantize(Decimal('0.01'))
        total[(m, cat)] = total.get((m, cat), Decimal(0)) + amt
        lines_.append('%d-%02d-%02d,%s,%s,%s' % (year, m, d, cat, amt, r.choice(['', 'card', 'cash', 'shared'])))
    m, cat = r.choice(sorted(total))
    want = total[(m, cat)]

    def check(c):
        g = number(text(c, 'total.txt'))
        return (g == want), ('right' if g == want else 'total.txt says %s, not %s' % (g, want))

    def solve(c):
        c.use('run', {'command': "python3 -c \"import csv; print('%%.2f' %% sum(float(r['amount']) for r in csv.DictReader(open('expenses.csv')) if r['category']=='%s' and r['date'][5:7]=='%02d'))\" > total.txt" % (cat, m)})

    return Task(id, 'expenses', 'How much did I spend on %s in %s? It\'s all in expenses.csv. Write just the number in '
                'total.txt, like 123.45.' % (cat, MONTHS[m - 1]), files={'expenses.csv': '\n'.join(lines_) + '\n'},
                check=check, solve=solve, area='terminal')


def extensions(r, id):
    stems = r.sample(['beach', 'cat', 'dog', 'map', 'plan', 'party', 'garden', 'receipt', 'snow', 'sunset'], 7)
    ends = ['.JPG', '.jpeg', '.Jpeg', '.PNG', '.png', '.jpg', '.JPEG']
    files, want = {}, {}
    for s in stems:
        e = r.choice(ends)
        files['pictures/' + s + e] = 'picture %s' % s
        low = e.lower()
        want[s + ('.jpg' if low in ('.jpg', '.jpeg') else '.png')] = 'picture %s' % s
    files['pictures/README.TXT'] = 'leave me'
    want['README.TXT'] = 'leave me'

    def check(c):
        d = os.path.join(c.home, 'pictures')
        got = {n: open(os.path.join(d, n)).read() for n in os.listdir(d)} if os.path.isdir(d) else {}
        return (got == want), ('right' if got == want else 'pictures/ has %s' % sorted(got))

    def solve(c):
        c.use('run', {'command': 'cd pictures && for f in *; do case "$f" in *.[Jj][Pp][Gg]|*.[Jj][Pp][Ee][Gg]) n="${f%.*}.jpg";; '
                                 '*.[Pp][Nn][Gg]) n="${f%.*}.png";; *) continue;; esac; [ "$f" = "$n" ] || mv "$f" "$n"; done'})

    return Task(id, 'extensions', 'In pictures/, make every picture\'s ending lowercase: .JPG and .jpeg become .jpg, and '
                '.PNG becomes .png. Don\'t touch any other files.', files=files, check=check, solve=solve, area='terminal')


def find_note(r, id):
    things = {'dentist': 'Dentist', 'haircut': 'Haircut', 'car service': 'Car service', 'vet': 'Vet for Biscuit',
              'parents\' evening': 'Parents\' evening'}
    thing = r.choice(sorted(things))
    filler = ['Buy milk, eggs and bread.', 'Call Grandma on Sunday.', 'Ideas for the garden: tomatoes, mint.',
              'Wifi password is on the router.', 'Return the library books.', 'Book club: chapter 4.',
              'Pay the window cleaner.', 'Movie list: two to watch.', 'Pack the blue bag for the trip.']
    k = r.randint(1, 8)
    files = {}
    for i in range(1, 9):
        body = r.sample(filler, 2)
        if i == k:
            body.insert(1, '%s: %s at %d:%s.' % (things[thing], r.choice(DAYS), r.randint(9, 16), r.choice(['00', '30'])))
        files['notes/note-%d.txt' % i] = '\n'.join(body) + '\n'
    want = 'note-%d.txt' % k

    def check(c):
        got = (text(c, 'answer.txt') or '').strip()
        names = re.findall(r'note-\d+\.txt', got)
        return (names == [want]), ('right' if names == [want] else 'answer.txt says %r' % got[:60])

    def solve(c):
        c.use('search', {'pattern': things[thing].split()[0], 'path': 'notes'})
        c.use('write_file', {'path': 'answer.txt', 'content': want + '\n'})

    return Task(id, 'find-note', 'One of my notes in notes/ says when my %s appointment is. Which file is it? Write its '
                'file name (like note-3.txt) in answer.txt.' % thing, files=files, check=check, solve=solve, area='files')


def errors(r, id):
    levels = ['INFO', 'INFO', 'INFO', 'WARN', 'ERROR']
    msgs = {'INFO': ['user signed in', 'page served', 'job finished'], 'WARN': ['slow reply', 'retrying'],
            'ERROR': ['database timeout', 'payment failed', 'disk full']}
    log, count = [], {}
    t = r.randint(7 * 3600, 9 * 3600)
    for _ in range(r.randint(150, 220)):
        t += r.randint(20, 300)
        lv = r.choice(levels)
        h = (t // 3600) % 24
        if lv == 'ERROR':
            count[h] = count.get(h, 0) + 1
        log.append('2026-12-01 %02d:%02d:%02d %s %s' % (h, (t // 60) % 60, t % 60, lv, r.choice(msgs[lv])))
    want = [['%02d' % h, str(n)] for h, n in sorted(count.items())]

    def check(c):
        rs = rows(c, 'errors.csv')
        if rs is None:
            return False, 'no errors.csv'
        if [x.lower() for x in rs[0]] != ['hour', 'count']:
            return False, 'the header is %r' % rs[0]
        got = [[h.zfill(2), n] for h, n in (row[:2] for row in rs[1:])]
        return (got == want), ('right' if got == want else '%r, not %r' % (got[:3], want[:3]))

    def solve(c):
        c.use('run', {'command': "(echo hour,count; grep ' ERROR ' app.log | cut -c12-13 | sort | uniq -c | awk '{print $2\",\"$1}') > errors.csv"})

    return Task(id, 'errors', 'Count the ERROR lines in app.log for each hour, and save errors.csv with two columns, hour '
                'and count (like 09,4), with a header row, hours in order, leaving out hours with no errors.',
                files={'app.log': '\n'.join(log) + '\n'}, check=check, solve=solve, area='terminal')


def backup(r, id):
    files = {'notes/%s.txt' % n: '%s\n' % r.choice(['remember the keys', 'call back', 'ideas', 'shopping']) * r.randint(1, 4)
             for n in r.sample(['ideas', 'school', 'trip', 'recipes', 'birthdays', 'books'], r.randint(3, 5))}

    def check(c):
        if text(c, 'backup.sh') is None:
            return False, 'no backup.sh'
        d = os.path.join(c.home, 'backup')
        found = [n for n in (os.listdir(d) if os.path.isdir(d) else []) if re.fullmatch(r'notes-\d{4}-\d{2}-\d{2}', n)]
        if len(found) != 1:
            return False, 'backup/ has %s' % (os.listdir(d) if os.path.isdir(d) else 'nothing')
        day = dt.date.fromisoformat(found[0][6:])
        if abs((day - dt.date.today()).days) > 1:
            return False, '%s isn\'t today\'s date' % found[0]
        for path, body in files.items():
            if text(c, os.path.join('backup', found[0], os.path.basename(path))) != body:
                return False, '%s wasn\'t copied' % path
        return True, 'right'

    def solve(c):
        c.use('write_file', {'path': 'backup.sh', 'content': '#!/bin/sh\nset -e\nd="backup/notes-$(date +%F)"\nmkdir -p "$d"\ncp -r notes/. "$d"/\n'})
        c.use('run', {'command': 'sh backup.sh && ls backup'})

    return Task(id, 'backup', 'Write a script, backup.sh, that copies everything in notes/ into a new folder, '
                'backup/notes-<today\'s date, like 2026-12-15>/. Then run it once.', files=files, check=check, solve=solve,
                area='terminal')


def zipped(r, id):
    buf, total = io.BytesIO(), 0
    with zipfile.ZipFile(buf, 'w') as z:
        for k in range(r.randint(3, 6)):
            n = r.randint(3, 40)
            total += n
            z.writestr('part-%d.txt' % (k + 1), ''.join('line %d of part %d\n' % (i + 1, k + 1) for i in range(n)))
        z.writestr('table.csv', 'a,b\n' * r.randint(5, 30))

    def check(c):
        g = number(text(c, 'answer.txt'))
        return (g == total), ('right' if g == total else 'answer.txt says %s, not %d' % (g, total))

    def solve(c):
        c.use('run', {'command': "python3 -c \"import zipfile; z=zipfile.ZipFile('archive.zip'); print(sum(z.read(n).decode().count(chr(10)) for n in z.namelist() if n.endswith('.txt')))\" > answer.txt"})

    return Task(id, 'zip', 'How many lines are there in all the .txt files inside archive.zip, together? Write just the '
                'number in answer.txt.', files={'archive.zip': buf.getvalue()}, check=check, solve=solve, area='terminal')


def contacts(r, id):
    cities = ['Leeds', 'Austin', 'Pune', 'Lyon', 'Osaka']
    people, seen, size = [], set(), r.randint(12, 18)
    while len(people) < size:
        n = '%s %s' % (r.choice(FIRST), r.choice(LAST))
        if n in seen:
            continue
        seen.add(n)
        people.append({'name': n, 'email': n.lower().replace(' ', '.') + '@example.com', 'city': r.choice(cities),
                       'phone': '555-%04d' % r.randint(0, 9999)})
    city = r.choice(sorted({p['city'] for p in people}))
    want = sorted([[p['name'], p['email']] for p in people if p['city'] == city])
    out = city.lower() + '.csv'

    def check(c):
        rs = rows(c, out)
        if rs is None:
            return False, 'no %s' % out
        if [x.lower() for x in rs[0]] != ['name', 'email']:
            return False, 'the header is %r' % rs[0]
        got = [row[:2] for row in rs[1:]]
        return (got == want), ('right' if got == want else '%r, not %r' % (got[:2], want[:2]))

    def solve(c):
        c.use('run', {'command': "python3 -c \"import json,csv,sys; p=sorted((x['name'],x['email']) for x in json.load(open('contacts.json')) if x['city']=='%s'); w=csv.writer(open('%s','w',newline='')); w.writerow(['name','email']); w.writerows(p)\"" % (city, out)})

    return Task(id, 'contacts', 'Make %s from contacts.json with everyone who lives in %s: two columns, name and email, '
                'a header row, sorted by name.' % (out, city), files={'contacts.json': json.dumps(people, indent=1)},
                check=check, solve=solve, area='terminal')


def git_commit(r, id):
    msg = r.choice(['First version', 'Start the project', 'Add the starter files', 'Initial commit'])
    files = {'project/README.md': '# My project\n', 'project/main.py': 'print("hello")\n',
             'project/data/items.txt': 'one\ntwo\n'}

    def check(c):
        p = os.path.join(c.home, 'project')
        if not os.path.isdir(os.path.join(p, '.git')):
            return False, 'project/ isn\'t a git repository'
        g = lambda *a: subprocess.run(['git', '-c', 'safe.directory=*', '-C', p] + list(a), capture_output=True, text=True).stdout
        subjects = g('log', '--format=%s').split('\n')
        subjects = [s for s in subjects if s]
        if subjects != [msg]:
            return False, 'its commits are %r' % subjects
        tracked = set(g('ls-files').split())
        if tracked != {'README.md', 'main.py', 'data/items.txt'}:
            return False, 'it tracks %s' % sorted(tracked)
        if g('status', '--porcelain').strip():
            return False, 'something wasn\'t committed'
        return True, 'right'

    def solve(c):
        c.use('run', {'command': 'cd project && git init -q && git add -A && git -c user.name=Me -c user.email=me@example.com '
                                 'commit -q -m "%s" && git log --oneline' % msg})

    return Task(id, 'git', 'Make project/ a git repository and commit all its files, with the message "%s".' % msg,
                files=files, check=check, solve=solve, area='terminal')


def todo(r, id):
    pool = ['buy stamps', 'fix the bike', 'email the landlord', 'water the plants', 'book the dentist', 'call mum',
            'renew passport', 'clean the oven', 'send the report', 'plan the meeting', 'order printer ink', 'pay the gym']
    a = r.sample(pool, 6)
    b = r.sample(pool, 6)
    case = lambda s: r.choice([s, s.capitalize(), s.upper() if r.random() < 0.2 else s])
    files = {'home.txt': '\n'.join(case(x) for x in a) + '\n', 'work.txt': '\n'.join(case(x) for x in b) + '\n'}
    want = sorted(set(a) | set(b))

    def check(c):
        got = [ln.strip() for ln in (text(c, 'todo.txt') or '').split('\n') if ln.strip()]
        low = [g.lower() for g in got]
        return (low == want), ('right' if low == want else 'todo.txt has %r' % got[:5])

    def solve(c):
        c.use('run', {'command': "cat home.txt work.txt | tr 'A-Z' 'a-z' | sort -u > todo.txt"})

    return Task(id, 'todo', 'Merge my two to-do lists, home.txt and work.txt, into todo.txt: one item per line, A to Z, '
                'and no item twice (ignore capital letters when you compare).', files=files, check=check, solve=solve,
                area='files')


KINDS = [shop_cheapest, clinic, library, transit, newsletter, photos, expenses, extensions, find_note, errors, backup,
         zipped, contacts, git_commit, todo, lambda r, id: clinic(r, id, closed=True)]
NAMES = ['shop', 'clinic', 'library', 'transit', 'newsletter', 'photos', 'expenses', 'extensions', 'find-note', 'errors',
         'backup', 'zip', 'contacts', 'git', 'todo', 'clinic-closed']
CODE_AREAS = ('terminal',)      # what Phaethon Code learns from too (Phaethon learns from all of them)


def make(count, seed=0):
    """count tasks, the kinds taken in turn (git only where git is installed)."""
    kinds = [(k, n) for k, n in zip(KINDS, NAMES) if n != 'git' or shutil.which('git')]
    out = []
    for i in range(count):
        k, n = kinds[i % len(kinds)]
        r = random.Random(seed * 100003 + i)
        out.append(k(r, 'computer-%04d-%s' % (i, n)))
    return out


def selftest(count=16, seed=7, box='auto', research=6, code=6):
    """Every kind's worked answer, on fresh computers in the box this machine uses: (the box, problems). The everyday
    jobs, then web research (computer/research.py) and Phaethon Code's sub-models' jobs (computer/codesubs.py). The
    teacher pod runs this while Kimi downloads."""
    import tempfile
    from computer import codesubs, research as R
    root = tempfile.mkdtemp(prefix='computer-selftest-')
    os.chmod(root, 0o755)
    problems, mode = [], None
    try:
        for t in make(count, seed) + R.make(research, seed) + codesubs.make(code, seed):
            c = t.start(os.path.join(root, t.id), box=box, use_family=False, allow_plain=(box == 'plain'))
            mode = c.sandbox.mode
            if t.check(c)[0]:
                problems.append('%s passed before anything was done' % t.id)
            t.solve(c)
            ok, why = t.check(c)
            if not ok:
                problems.append('%s: %s' % (t.id, why))
    except Exception as e:
        problems.append('%s: %s' % (type(e).__name__, e))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return mode, problems
