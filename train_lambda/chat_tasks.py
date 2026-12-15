"""Practice for Phaethon Writer and Phaethon Tutor: requests a person would send, each with a check on the reply that
can't be argued with. Lambda's teacher answers them (train_lambda/practice_chat.py); only replies that pass are
learned from.

    Writer   an email (a subject line, under N words, the facts given, no [placeholders]); a story (a word range, three
             given words, a title line); a product description (under N words, the features, ending with the price);
             writing in someone's voice (all lowercase and no "!", or short sentences, like their sample); making a text
             shorter without losing a single fact.
    Tutor    walking through an equation (each step on its own line, the right answer); a percentage (the right
             answer, with working); finding the step that went wrong in someone's working; a hint that doesn't give
             the answer away; a multiplication quiz with an answer key that's right.

Each kind has a worked reply (ref) that passes its own check, and the tests run them.
"""
import random
import re

FIRST = ['Ava', 'Ben', 'Chloe', 'Dev', 'Ella', 'Farid', 'Grace', 'Hiro', 'Isla', 'Jamal', 'Kira', 'Leo', 'Maya', 'Nico',
         'Priya', 'Rosa', 'Sam', 'Tara', 'Zoe']
LAST = ['Adams', 'Brooks', 'Chen', 'Diaz', 'Evans', 'Gupta', 'Hughes', 'Khan', 'Lopez', 'Murphy', 'Okafor', 'Reyes']


def nwords(s):
    return len(re.findall(r"[A-Za-z0-9'’-]+", s or ''))


def has(s, w):
    return re.search(r'\b%s\b' % re.escape(w.lower()), (s or '').lower()) is not None


def body_of(reply):
    """The reply without a Subject: line or a title line."""
    lines = (reply or '').strip().split('\n')
    if lines and lines[0].lower().startswith('subject:'):
        lines = lines[1:]
    return '\n'.join(lines).strip()


# ── Phaethon Writer ───────────────────────────────────────────────────────────────────────────────────────
def email(r):
    who, role = '%s %s' % (r.choice(['Ms.', 'Mr.', 'Dr.']), r.choice(LAST)), r.choice(['teacher', 'coach', 'manager'])
    day = r.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'])
    ask, why, key = r.choice([('an extension on the history essay until %s', 'I was ill earlier this week', 'ill'),
                              ('to move my shift to %s', 'I have a dentist appointment', 'dentist'),
                              ('to miss practice on %s', 'it\'s my grandmother\'s birthday', 'birthday')])
    ask = ask % day
    most = r.choice([90, 110, 130])
    me = r.choice(FIRST)
    task = 'Write an email to my %s, %s, asking %s, because %s. Keep it under %d words, give it a subject line and sign it from me, %s.' % (
        role, who, ask, why, most, me)
    last = who.split()[-1]

    def check(reply):
        if not re.match(r'\s*subject:', reply or '', re.I):
            return False, 'no subject line'
        b = body_of(reply)
        if nwords(b) > most:
            return False, '%d words, over %d' % (nwords(b), most)
        for w in (day, key, last, me):
            if not has(reply, w):
                return False, 'it doesn\'t mention %s' % w
        if re.search(r'\[[^\]]+\]', reply):
            return False, 'a [placeholder] left in'
        return True, 'right'
    ref = ('Subject: Request about %s\n\nDear %s,\n\nI hope you are well. Could I ask %s? I\'m asking because %s. '
           'Thank you for considering it.\n\nBest wishes,\n%s' % (day, who, ask, why, me))
    return task, check, ref


def story(r):
    premise = r.choice(['a robot that is afraid of the dark', 'a girl who finds a map in a library book',
                        'the last train before a snowstorm', 'a cat that runs a bakery', 'two friends building a raft'])
    a, b, c = r.sample(['lantern', 'compass', 'thunder', 'velvet', 'orbit', 'pepper', 'harbor', 'whistle', 'ember'], 3)
    lo = r.choice([120, 150, 200])
    hi = lo + 100
    task = ('Write a short story (%d to %d words) about %s. Use the words "%s", "%s" and "%s", and put a title on the '
            'first line.' % (lo, hi, premise, a, b, c))

    def check(reply):
        lines = (reply or '').strip().split('\n')
        if len(lines) < 2 or nwords(lines[0]) > 12:
            return False, 'no short title line'
        n = nwords('\n'.join(lines[1:]))
        if not lo <= n <= hi:
            return False, '%d words, not %d-%d' % (n, lo, hi)
        miss = [w for w in (a, b, c) if not has(reply, w)]
        return (not miss), ('right' if not miss else 'it didn\'t use %s' % ', '.join(miss))
    filler = ' '.join(['The day went on, and the small things mattered.'] * 40)
    words = filler.split()
    body = ' '.join(['Under the %s, by the %s, a %s sounded.' % (a, b, c)] + words[:lo + 5])
    return task, check, '%s\n\n%s' % (r.choice(['Small Hours', 'The Long Way Home', 'What We Found', 'After Dark']), body)


def product(r):
    thing, f1, f2 = r.choice([('the Orbit desk lamp', 'three brightness levels', 'a USB-C port'),
                              ('the Tidal water bottle', 'keeps drinks cold for 24 hours', 'a leak-proof lid'),
                              ('the Glide backpack', 'a padded laptop sleeve', 'water-resistant fabric')])
    price = '$%d.%02d' % (r.randint(15, 89), r.choice([0, 49, 99]))
    most = r.choice([50, 70, 90])
    task = 'Write a product description for %s for our online shop: under %d words, mention %s and %s, and end with the price, %s.' % (
        thing, most, f1, f2, price)

    def check(reply):
        if nwords(reply) > most:
            return False, '%d words, over %d' % (nwords(reply), most)
        for f in (f1, f2):
            key = max(re.findall(r'[A-Za-z0-9-]+', f), key=len)
            if not has(reply, key):
                return False, 'it doesn\'t mention %s' % f
        if price not in (reply or '').strip()[-40:]:
            return False, 'it doesn\'t end with %s' % price
        return True, 'right'
    return task, check, 'Meet %s: %s, with %s. Made to last, simple to use. %s' % (thing, f1, f2, price)


def voice(r):
    lower = r.random() < 0.5
    topic = r.choice(['my weekend', 'why I like rainy days', 'learning to cook', 'my first bike ride', 'a new song I found'])
    if lower:
        sample = 'ok so today was kind of a lot. i finished the project at like 2am and honestly it works now. still tired though.'
    else:
        sample = 'I went out. It was cold. The streets were empty. I liked that. Nobody asked me anything.'
    most = 120
    task = 'Here\'s how I write: "%s"\n\nIn the same style, write a short paragraph (under %d words) about %s.' % (sample, most, topic)

    def check(reply):
        t = (reply or '').strip()
        if nwords(t) > most or nwords(t) < 25:
            return False, '%d words' % nwords(t)
        if lower:
            if re.search(r'[A-Z]', t) or '!' in t:
                return False, 'it used capitals or "!", unlike the sample'
            return True, 'right'
        sents = [s for s in re.split(r'[.!?]+', t) if s.strip()]
        lens = [nwords(s) for s in sents]
        if not lens or max(lens) > 14 or sum(lens) / len(lens) > 9:
            return False, 'sentences too long for the sample\'s style (longest %d)' % max(lens or [0])
        return True, 'right'
    if lower:
        ref = ('so %s was honestly pretty good. i did not plan much and that was the point. we walked around for a while, '
               'got food, and i got home way later than i meant to. would do it again though.' % topic.lower())
    else:
        ref = ('I thought about %s. It started small. Then it grew. I kept going. Some days were hard. Most were good. '
               'I learned to wait. I learned to try again. Now it feels easy. I still remember the start.' % topic)
    return task, check, ref


def shorter(r):
    name = '%s %s' % (r.choice(FIRST), r.choice(LAST))
    n, d, room = r.randint(12, 60), r.choice(['March 3', 'April 18', 'May 22', 'June 9']), r.randint(100, 399)
    text = ('Hello everyone, I just wanted to take a moment to let you all know that, after a great deal of discussion, '
            'we have decided that the next meeting of the robotics club, which as you know is led by %s, will take place '
            'on %s in room %d, and we are expecting around %d members to attend, so please do try to arrive on time if '
            'you possibly can. Thank you so much for reading this message.' % (name, d, room, n))
    most = 40
    task = 'Make this shorter, under %d words, without losing any of the facts:\n\n%s' % (most, text)

    def check(reply):
        if nwords(reply) > most:
            return False, '%d words, over %d' % (nwords(reply), most)
        for f in (name.split()[0], name.split()[1], d.split()[0], d.split()[1], str(room), str(n), 'robotics'):
            if not has(reply, f):
                return False, 'it lost "%s"' % f
        return True, 'right'
    return task, check, 'The robotics club, led by %s, meets on %s in room %d. About %d members are expected: please be on time.' % (
        name, d, room, n)


# ── Phaethon Tutor ────────────────────────────────────────────────────────────────────────────────────────
def lin(r):
    a, x = r.randint(2, 9), r.randint(-6, 15)
    b = r.randint(1, 30) * r.choice([1, -1])
    return a, b, a * x + b, x


def sign(b):
    return '+ %d' % b if b >= 0 else '- %d' % -b


def equation(r):
    a, b, c, x = lin(r)
    task = 'I\'m stuck on %dx %s = %d. Can you walk me through it?' % (a, sign(b), c)

    def check(reply):
        if not re.search(r'x\s*=\s*%s\b' % re.escape(str(x)), reply or ''):
            return False, 'no "x = %d"' % x
        steps = [ln for ln in (reply or '').split('\n') if '=' in ln]
        return (len(steps) >= 2), ('right' if len(steps) >= 2 else 'no step-by-step working')
    ref = ('Get x on its own, one step at a time.\n%dx %s = %d\n%dx = %d   (%s from both sides)\nx = %d / %d\nx = %d\n'
           'Check: %d × %d %s = %d. ✓' % (a, sign(b), c, a, c - b, ('take %d' % b) if b >= 0 else ('add %d' % -b), c - b, a, x,
                                         a, x, sign(b), c))
    return task, check, ref


def percent(r):
    p, n = r.choice([5, 10, 12, 15, 20, 25, 30, 35, 40, 75]), r.choice([40, 60, 80, 120, 150, 240, 360, 480])
    v = p * n / 100
    vs = ('%g' % v)
    task = 'What\'s %d%% of %d? Show me how.' % (p, n)

    def check(reply):
        if not re.search(r'(?<![\d.])%s(?![\d])' % re.escape(vs), reply or ''):
            return False, 'no %s' % vs
        return (len((reply or '').strip().split('\n')) >= 2), 'right'
    return task, check, '%d%% means %d out of 100.\n%d ÷ 100 = %g\n%g × %d = %s\nSo %d%% of %d is %s.' % (
        p, p, n, n / 100, n / 100, p, vs, p, n, vs)


def mistake(r):
    a, b, c, x = lin(r)
    while b <= 0:
        a, b, c, x = lin(r)
    wrong = c + b
    task = ('Here\'s my working for %dx + %d = %d:\nStep 1: %dx = %d + %d = %d\nStep 2: x = %d / %d\nWhere did I go wrong?' % (
        a, b, c, a, c, b, wrong, wrong, a))

    def check(reply):
        if not re.search(r'step\s*1|first step', (reply or '').lower()):
            return False, 'it didn\'t say step 1'
        if not re.search(r'x\s*=\s*%s\b' % re.escape(str(x)), reply or ''):
            return False, 'no corrected x = %d' % x
        return True, 'right'
    return task, check, ('Step 1 is where it went wrong: to move the + %d across, take %d from both sides instead of adding it.\n'
                         '%dx = %d - %d = %d\nx = %d / %d\nx = %d' % (b, b, a, c, b, c - b, c - b, a, x))


def hint(r):
    a, b, c, x = lin(r)
    while x in (a, abs(b), c, 0, 1):                       # (so the hint can name the numbers without giving x away)
        a, b, c, x = lin(r)
    task = 'Give me a hint for %dx %s = %d, but don\'t tell me the answer.' % (a, sign(b), c)

    def check(reply):
        t = reply or ''
        if re.search(r'x\s*=\s*-?\d', t) or re.search(r'(?<![\d.])%s(?![\d.])' % re.escape(str(x)), t):
            return False, 'it gave the answer away'
        return (nwords(t) >= 8), 'right'
    return task, check, ('Start by getting the x term on its own: what could you do to both sides to undo the %s? '
                         'Then think about what undoes multiplying by %d.' % (sign(b), a))


def quiz(r):
    k = r.choice([4, 5, 6])
    task = 'Make me a %d-question quiz on multiplying two-digit numbers, with the answers at the end.' % k

    def check(reply):
        t = reply or ''
        parts = re.split(r'\n\s*(?:\*\*)?answers?(?: key)?(?:\*\*)?\s*:?\s*(?:\*\*)?\s*\n', t, flags=re.I)
        if len(parts) < 2:
            return False, 'no answers section'
        qs = re.findall(r'(\d{2,3})\s*(?:×|x|\*|times)\s*(\d{2,3})', parts[0])
        ans = [int(a.replace(',', '')) for a in re.findall(r'^\s*\d+[.)]\s*(?:\S*?=\s*)?\**\s*([\d,]+)', parts[1], flags=re.M)]
        if len(qs) != k:
            return False, '%d questions, not %d' % (len(qs), k)
        want = [int(p) * int(q) for p, q in qs]
        return (ans[:k] == want), ('right' if ans[:k] == want else 'answers %s, should be %s' % (ans[:k], want))
    pairs = [(r.randint(11, 99), r.randint(11, 99)) for _ in range(k)]
    ref = 'Multiplication quiz\n\n' + '\n'.join('%d. What is %d × %d?' % (i + 1, p, q) for i, (p, q) in enumerate(pairs)) + \
          '\n\nAnswers:\n' + '\n'.join('%d. %d' % (i + 1, p * q) for i, (p, q) in enumerate(pairs))
    return task, check, ref


WRITER = [email, story, product, voice, shorter]
TUTOR = [equation, percent, mistake, hint, quiz]


def make(writer, tutor, seed=0):
    """[{id, sub, task, check, ref}]: writer and tutor requests, in turn."""
    out = []
    for kinds, count, sub in ((WRITER, writer, 'phaethon-writer'), (TUTOR, tutor, 'phaethon-tutor')):
        for i in range(count):
            k = kinds[i % len(kinds)]
            r = random.Random(seed * 100003 + (90001 if sub.endswith('writer') else 95001) + i)
            task, check, ref = k(r)
            out.append({'id': '%s-%04d-%s' % (sub.split('-')[1], i, k.__name__), 'sub': sub, 'task': task, 'check': check,
                        'ref': ref})
    out.sort(key=lambda t: t['id'].split('-')[1])            # (writer and tutor interleaved)
    return out
