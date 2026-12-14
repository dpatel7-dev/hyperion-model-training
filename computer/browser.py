"""The computer's web browser. Pages come back as text a model can read: the title, the address, the words on the
page (tables as rows of cells), every link numbered, and every form with its fields. It can open an address, click a
numbered link, fill in and send a form, and go back.

Sites can be built in (a host name and a small app: how practice tasks get their own shop, clinic or library, with
no internet needed), or the real web when the computer is allowed online. Online, it only fetches http and https,
never this machine's own network (private, loopback and link-local addresses are refused, after every redirect too),
waits at most 20 seconds, and reads at most 2 MB of a page.
"""
import html.parser
import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request

MOST_PAGE = 12000               # characters of a page's text the model sees
MOST_BYTES = 2 * 1024 * 1024
BLOCK = {'p', 'div', 'br', 'li', 'ul', 'ol', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'section', 'article', 'header', 'footer',
         'nav', 'main', 'table', 'tr', 'form', 'fieldset', 'blockquote', 'pre', 'hr', 'dl', 'dt', 'dd', 'label'}
SKIP = {'script', 'style', 'noscript', 'template', 'svg', 'head'}


class NotFound(Exception):
    pass


class Page:
    def __init__(self, url, title, text, links, forms, status=200):
        self.url, self.title, self.text, self.links, self.forms, self.status = url, title, text, links, forms, status

    def dump(self):
        return {'url': self.url, 'title': self.title, 'text': self.text, 'links': [list(x) for x in self.links],
                'forms': self.forms, 'status': self.status}

    @classmethod
    def load(cls, d):
        return cls(d['url'], d['title'], d['text'], [tuple(x) for x in d['links']], d['forms'], d.get('status', 200))


class _Parse(html.parser.HTMLParser):
    def __init__(self, base):
        super().__init__(convert_charrefs=True)
        self.base = base
        self.out, self.title, self.links, self.forms = [], '', [], []
        self.skip = 0
        self.in_title = False
        self.link = None                    # [href, words] while inside <a>
        self.form = None
        self.select = None
        self.textarea = None
        self.cell = False

    def handle_starttag(self, tag, attrs):
        a = {k: (v if v is not None else '') for k, v in attrs}
        if tag in SKIP:
            if tag == 'head':
                return
            self.skip += 1
            return
        if tag == 'title':
            self.in_title = True
        if self.skip:
            return
        if tag in BLOCK and tag != 'tr':                      # (a table's rows: one line each, no blank between)
            self.out.append('\n')
        if tag in ('td', 'th'):
            self.out.append(' | ' if self.cell else '')
            self.cell = True
        if tag == 'tr':
            self.cell = False
        if tag == 'li':
            self.out.append('- ')
        if tag == 'a' and a.get('href') and not a['href'].startswith(('javascript:', 'mailto:', '#')):
            self.link = [urllib.parse.urljoin(self.base, a['href']), []]
        if tag == 'img' and a.get('alt'):
            self.out.append('[picture: %s]' % a['alt'])
        if tag == 'form':
            self.form = {'action': urllib.parse.urljoin(self.base, a.get('action') or self.base),
                         'method': (a.get('method') or 'get').lower(), 'fields': []}
            self.forms.append(self.form)
        if self.form is not None:
            if tag == 'input':
                kind = (a.get('type') or 'text').lower()
                f = {'name': a.get('name', ''), 'type': kind, 'value': a.get('value', ''),
                     'checked': 'checked' in a, 'label': a.get('placeholder') or a.get('aria-label') or ''}
                if kind in ('submit', 'button', 'image', 'reset'):
                    f['label'] = a.get('value') or 'Send'
                self.form['fields'].append(f)
                if kind not in ('hidden', 'submit', 'button', 'image', 'reset'):
                    self.out.append('[%s field %s] ' % (kind, f['name']))
            elif tag == 'select':
                self.select = {'name': a.get('name', ''), 'type': 'select', 'options': [], 'value': None,
                               'multiple': 'multiple' in a}
                self.form['fields'].append(self.select)
            elif tag == 'option' and self.select is not None:
                self.select['options'].append([a.get('value'), [], 'selected' in a])
            elif tag == 'textarea':
                self.textarea = {'name': a.get('name', ''), 'type': 'textarea', 'value': []}
                self.form['fields'].append(self.textarea)
            elif tag == 'button':
                self.form['fields'].append({'name': a.get('name', ''), 'type': 'submit', 'value': a.get('value', ''),
                                            'label': ''})

    def handle_endtag(self, tag):
        if tag in SKIP and tag != 'head':
            self.skip = max(0, self.skip - 1)
            return
        if tag == 'title':
            self.in_title = False
        if self.skip:
            return
        if tag == 'a' and self.link:
            href, words = self.link
            words = ' '.join(''.join(words).split()) or href
            self.links.append((words, href))
            self.out.append(' [%d]' % len(self.links))
            self.link = None
        if tag == 'select' and self.select is not None:
            opts = []
            for value, words, sel in self.select['options']:
                words = ' '.join(''.join(words).split())
                opts.append((value if value is not None else words, words, sel))
            self.select['options'] = opts
            chosen = [o[0] for o in opts if o[2]] or ([opts[0][0]] if opts and not self.select['multiple'] else [])
            self.select['value'] = chosen if self.select['multiple'] else (chosen[0] if chosen else '')
            self.out.append('[choice %s] ' % self.select['name'])
            self.select = None
        if tag == 'textarea' and self.textarea is not None:
            self.textarea['value'] = ''.join(self.textarea['value'])
            self.out.append('[text box %s] ' % self.textarea['name'])
            self.textarea = None
        if tag == 'form':
            self.form = None
        if tag in BLOCK:
            self.out.append('\n')

    def handle_data(self, data):
        if self.in_title:
            self.title += data
            return
        if self.skip:
            return
        if self.select is not None and self.select['options']:
            self.select['options'][-1][1].append(data)
            return
        if self.textarea is not None:
            self.textarea['value'].append(data)
            return
        if self.form is not None and self.form['fields'] and self.form['fields'][-1]['type'] == 'submit' \
                and not self.form['fields'][-1]['label'] and data.strip():
            self.form['fields'][-1]['label'] = data.strip()
        if self.link:
            self.link[1].append(data)
        self.out.append(data)

    def text(self):
        lines = []
        for ln in ''.join(self.out).split('\n'):
            ln = ' '.join(ln.split())
            if ln or (lines and lines[-1]):
                lines.append(ln)
        return '\n'.join(lines).strip()


def read(url, body, status=200):
    p = _Parse(url)
    p.feed(body)
    p.close()
    return Page(url, ' '.join(p.title.split()), p.text(), p.links, p.forms, status)


def _public(host):
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise ValueError('couldn\'t find %s (no such site, or no internet)' % host)
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split('%')[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise ValueError('%s is on a private network: this computer can only open public websites' % host)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


class Browser:
    """open(url), click(n), fill(form, fields), back(): each returns what the model sees (text)."""

    def __init__(self, sites=None, internet=False, fetch=None):
        self.sites = dict(sites or {})       # host -> an app with handle(method, path, params) -> html, or ('redirect', url)
        self.internet = internet
        self._fetch = fetch                  # (tests: a stand-in for the real web)
        self.page = None
        self.history = []

    # ── getting pages ─────────────────────────────────────────────────────────────────────────────────────
    def _get(self, url, method='get', params=None, hops=0):
        if hops > 5:
            raise ValueError('too many redirects')
        if method == 'get' and params:
            url = url.split('#')[0] + ('&' if '?' in url else '?') + urllib.parse.urlencode(params, doseq=True)
            params = None
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ('http', 'https'):
            raise ValueError('only web addresses (http:// or https://) open here; for files, use read_file')
        host = (u.hostname or '').lower()
        if host in self.sites:
            q = urllib.parse.parse_qs(u.query, keep_blank_values=True)
            for k, v in (params or {}).items():
                q.setdefault(k, []).extend(v)
            try:
                got = self.sites[host].handle(method.upper(), u.path or '/', q)
            except NotFound:
                return read(url, '<title>Not found</title><p>There is no page at %s.</p>' % u.path, 404)
            if isinstance(got, tuple) and got[0] == 'redirect':
                return self._get(urllib.parse.urljoin(url, got[1]), 'get', None, hops + 1)
            return read(url, got)
        if not self.internet:
            here = ', '.join(sorted(self.sites)) or 'none'
            raise ValueError('this computer isn\'t online, so it can only open its own sites (%s)' % here)
        if self._fetch:
            return read(url, self._fetch(url, method, params))
        _public(host)
        data = None
        if method == 'post':
            data = urllib.parse.urlencode(params or {}, doseq=True).encode()
        req = urllib.request.Request(url, data=data, headers={'User-Agent': 'Mozilla/5.0 (Hyperion computer)'})
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            r = opener.open(req, timeout=20)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get('Location'):
                return self._get(urllib.parse.urljoin(url, e.headers['Location']), 'get', None, hops + 1)
            return read(url, e.read(MOST_BYTES).decode('utf-8', 'replace'), e.code)
        kind = r.headers.get('Content-Type', '')
        body = r.read(MOST_BYTES)
        if 'html' not in kind and 'text' not in kind:
            return Page(r.geturl(), url, '(this address is a %s file, not a page: %d bytes)' % (kind or 'binary', len(body)), [], [])
        charset = r.headers.get_content_charset() or 'utf-8'
        return read(r.geturl(), body.decode(charset, 'replace'), r.status)

    def _go(self, page):
        if self.page:
            self.history.append(self.page)
        self.page = page
        return self.show()

    # ── what the model can do ─────────────────────────────────────────────────────────────────────────────
    def open(self, url):
        url = str(url).strip()
        if '://' not in url:
            url = 'https://' + url
        return self._go(self._get(url))

    def click(self, link):
        if not self.page:
            raise ValueError('no page is open: use open_page first')
        n = int(link)
        if not 1 <= n <= len(self.page.links):
            raise ValueError('this page has links 1 to %d' % len(self.page.links))
        return self._go(self._get(self.page.links[n - 1][1]))

    def fill(self, form=1, fields=None, button=None):
        if not self.page:
            raise ValueError('no page is open: use open_page first')
        n = int(form or 1)
        if not 1 <= n <= len(self.page.forms):
            raise ValueError('this page has %s' % ('no forms' if not self.page.forms else 'forms 1 to %d' % len(self.page.forms)))
        f = self.page.forms[n - 1]
        fields = dict(fields or {})
        names = {x['name'] for x in f['fields'] if x.get('name')}
        unknown = [k for k in fields if k not in names]
        if unknown:
            raise ValueError('form %d has no field %s (its fields: %s)' % (n, ', '.join(unknown), ', '.join(sorted(names))))
        out = {}
        for x in f['fields']:
            name, kind = x.get('name'), x['type']
            if not name or kind in ('submit', 'button', 'image', 'reset'):
                continue
            if kind in ('checkbox', 'radio'):
                want = fields.get(name)
                if want is None:
                    on = x.get('checked')
                elif isinstance(want, list):
                    on = x['value'] in [str(w) for w in want]
                elif isinstance(want, bool):
                    on = want if kind == 'checkbox' else (want and x.get('checked'))
                else:
                    on = str(want) == x['value'] or (str(want).lower() in ('true', 'yes', 'on') and kind == 'checkbox')
                if on:
                    out.setdefault(name, []).append(x['value'] or 'on')
            elif kind == 'select':
                want = fields.get(name, x['value'])
                wants = want if isinstance(want, list) else [want]
                got = []
                for w in wants:
                    w = str(w)
                    match = [o[0] for o in x['options'] if o[0] == w or o[1].lower() == w.lower()]
                    if not match:
                        raise ValueError('%s can be %s, not %s' % (name, ', '.join(o[1] or o[0] for o in x['options']), w))
                    got.append(match[0])
                if got:
                    out[name] = got
            else:
                v = fields.get(name, x.get('value', ''))
                out[name] = [str(v)]
        pressed = [x for x in f['fields'] if x['type'] in ('submit', 'image')]
        if button:
            pressed = [x for x in pressed if (x.get('label') or '').lower() == str(button).lower() or x.get('value') == button] or pressed
        if pressed and pressed[0].get('name'):
            out[pressed[0]['name']] = [pressed[0].get('value') or 'on']
        return self._go(self._get(f['action'], f['method'], out))

    def back(self):
        if not self.history:
            raise ValueError('there is no page to go back to')
        self.page = self.history.pop()
        return self.show()

    def show(self, most=MOST_PAGE):
        p = self.page
        text = p.text if len(p.text) <= most else p.text[:most] + '\n... (the rest of the page is cut off)'
        out = ['Page: %s' % (p.title or '(no title)'), 'Address: %s' % p.url]
        if p.status != 200:
            out.append('Status: %d' % p.status)
        out += ['', text or '(the page has no words)']
        if p.forms:
            out += ['', 'Forms on this page (fill_form):']
            for i, f in enumerate(p.forms, 1):
                parts = []
                for x in f['fields']:
                    if x['type'] == 'hidden' or not x.get('name') and x['type'] != 'submit':
                        continue
                    if x['type'] == 'submit':
                        parts.append('[%s] button' % (x.get('label') or 'Send'))
                    elif x['type'] == 'select':
                        parts.append('%s (choose%s: %s)' % (x['name'], ' any' if x['multiple'] else '',
                                                           ', '.join(o[1] or o[0] for o in x['options'])))
                    elif x['type'] in ('checkbox', 'radio'):
                        parts.append('%s=%s (%s%s)' % (x['name'], x['value'], x['type'], ', ticked' if x.get('checked') else ''))
                    else:
                        parts.append('%s (%s%s)' % (x['name'], x['type'], ': ' + x['label'] if x.get('label') else ''))
                out.append('  form %d (%s to %s): %s' % (i, f['method'].upper(), urllib.parse.urlsplit(f['action']).path or '/',
                                                       '; '.join(parts)))
        return '\n'.join(out)

    def dump(self, keep=10):
        """The open page and the last few before it, to carry on later (a computer kept between requests)."""
        return {'page': self.page.dump() if self.page else None, 'history': [p.dump() for p in self.history[-keep:]]}

    def restore(self, d):
        self.page = Page.load(d['page']) if d.get('page') else None
        self.history = [Page.load(x) for x in d.get('history') or []]

    def state(self):
        """What Helios shows of the browser now."""
        if not self.page:
            return None
        return {'url': self.page.url, 'title': self.page.title, 'text': self.page.text[:4000],
                'links': len(self.page.links), 'forms': len(self.page.forms)}
