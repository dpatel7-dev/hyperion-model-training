"""Searching the web, for a model's computer and for Phaethon Research.

Two search engines with one shape (search(query, n) -> [Result]):
    Practice(pages)     searches a practice task's own made-up sites (training: no internet, exact checks)
    Tavily(key)         the real web, through Tavily (https://tavily.com: 1,000 free searches a month). The key is
                        TAVILY_API_KEY on the server; it's never in this repo, never sent to a model.

    from computer import web
    engine = web.from_env()                       # Tavily if TAVILY_API_KEY is set, else None
    print(web.show('opening hours', engine.search('opening hours')))

The model sees results as text: numbered, each with its title, its address and a few words from it; it opens one
with open_page. The tools themselves are SEARCH (search_web) and, for a model without a computer, WEB (search_web and
open_page): see computer.py.
"""
import json
import math
import os
import re
import urllib.error
import urllib.request

MOST_RESULTS = 8
STOP = set('a an and are as at be by for from has have how i in is it its of on or that the this to was were what when '
           'where which who why will with you your does did do can there their they them we our'.split())


class Result:
    def __init__(self, title, url, snippet):
        self.title, self.url, self.snippet = title, url, snippet

    def dump(self):
        return {'title': self.title, 'url': self.url, 'snippet': self.snippet}


def words(s):
    return [w for w in re.findall(r'[a-z0-9]+', (s or '').lower()) if w not in STOP]


class Practice:
    """A small search engine over pages [(url, title, text)]: words in the title count three times; rarer words count
    more. The same query always gives the same results."""

    def __init__(self, pages):
        self.pages = list(pages)
        df = {}
        for _, title, text in self.pages:
            for w in set(words(title) + words(text)):
                df[w] = df.get(w, 0) + 1
        n = max(1, len(self.pages))
        self.idf = {w: math.log(1 + n / c) for w, c in df.items()}

    def search(self, query, n=5):
        q = set(words(query))
        if not q:
            return []
        scored = []
        for i, (url, title, text) in enumerate(self.pages):
            tw, xw = words(title), words(text)
            s = sum(self.idf.get(w, 0) * (3 * tw.count(w) + math.log(1 + xw.count(w))) for w in q)
            if s > 0:
                scored.append((-s, i))
        out = []
        for _, i in sorted(scored)[:max(1, min(int(n), MOST_RESULTS))]:
            url, title, text = self.pages[i]
            out.append(Result(title, url, snippet(text, q, title)))
        return out


def snippet(text, q, title='', most=200):
    """The sentence with the most of the query's words (not the title again), cut to about most characters."""
    best, score = '', -1
    for sent in re.split(r'(?<=[.!?])\s+|\n+', text or ''):
        sent = sent.strip()
        if not sent or sent == title or sent in title:
            continue
        s = len(q & set(words(sent))) + min(len(sent), 200) / 1000.0
        if s > score:
            best, score = sent, s
    return best if len(best) <= most else best[:most].rsplit(' ', 1)[0] + '...'


class Tavily:
    URL = 'https://api.tavily.com/search'

    def __init__(self, key, opener=None):
        self.key = key
        self._open = opener or urllib.request.urlopen

    def search(self, query, n=5):
        body = json.dumps({'query': str(query)[:400], 'max_results': max(1, min(int(n), MOST_RESULTS)),
                           'search_depth': 'basic'}).encode()
        req = urllib.request.Request(self.URL, data=body, headers={'Content-Type': 'application/json',
                                                                   'Authorization': 'Bearer ' + self.key})
        try:
            with self._open(req, timeout=20) as r:
                got = json.loads(r.read().decode('utf-8', 'replace'))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise ValueError('the search service turned the key down (is TAVILY_API_KEY right?)')
            if e.code == 429 or e.code == 432:
                raise ValueError('the search service\'s limit for this month or minute is used up; try again later')
            raise ValueError('the search service answered %d' % e.code)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ValueError('couldn\'t reach the search service (%s)' % e)
        return [Result(x.get('title') or x.get('url', ''), x.get('url', ''), ' '.join((x.get('content') or '').split())[:300])
                for x in got.get('results') or [] if x.get('url')]


def from_env():
    key = os.environ.get('TAVILY_API_KEY', '').strip()
    return Tavily(key) if key else None


def show(query, results):
    """What the model sees."""
    if not results:
        return 'Search: %s\n\nNothing found. Try other words.' % query
    out = ['Search: %s' % query, '']
    for i, r in enumerate(results, 1):
        out += ['%d. %s' % (i, r.title), '   %s' % r.url]
        if r.snippet:
            out.append('   %s' % r.snippet)
    out += ['', '(Open one with open_page and its address.)']
    return '\n'.join(out)
