"""The situations: a day (or a few weeks, for the market) that puts every model to work at once.

Each one says what the world is like for each model: Hermes's settings (the same ones `--like` takes), the jobs
and people Orion has to plan, and what happens to the market Kepler trades.
"""
import numpy as np

# Orion's jobs: (name, minutes, priority 1-5, skill or '', early, late) — early/late in hours of the day, or None
STORM_JOBS = [
    ('Fallen tree on Elm St, blocking the road', 120, 5, 'saw', None, None),
    ('No heat: Mrs. Ortiz, 84, Maple Ave', 60, 5, 'heating', None, 12.0),
    ('Burst pipe at the community centre', 90, 5, 'plumbing', None, None),
    ('Power line down: make the area safe', 45, 5, '', None, None),
    ('Check the shelter\'s generator', 40, 4, 'electric', 8.0, 11.0),
    ('Grit the clinic\'s steps and car park', 30, 4, '', 7.0, 10.0),
    ('Boiler won\'t start: Lee family, 2 kids', 75, 4, 'heating', None, None),
    ('Roof tiles off: tarp it before the next band', 90, 3, '', None, 15.0),
    ('Flooded basement: pump it out', 120, 3, 'plumbing', None, None),
    ('Frozen outdoor tap: Green St', 30, 2, 'plumbing', None, None),
    ('Gutter hanging off: Hill Rd', 45, 2, '', None, None),
    ('Fence blown down: Park Lane', 60, 1, 'saw', None, None),
    ('Shed door jammed', 20, 1, '', None, None),
    ('Annual boiler service (can wait)', 60, 1, 'heating', None, None),
]
STORM_PEOPLE = [('Ana', ('heating', 'plumbing'), 7.0, 13.0), ('Ben', ('saw', ''), 7.0, 12.0), ('Chidi', ('electric', 'heating'), 8.0, 13.0)]

HEAT_JOBS = [
    ('Open the cooling centre (set up fans, water)', 90, 5, '', 8.0, 10.5),
    ('Water to the seniors\' flats, block A', 60, 5, 'van', 9.0, 13.0),
    ('Water to the seniors\' flats, block B', 60, 5, 'van', 9.0, 13.0),
    ('Check on Mr. Haas (no air conditioning)', 30, 5, '', 10.0, 14.0),
    ('Fix the centre\'s broken air conditioner', 120, 4, 'electric', None, None),
    ('Shade sails over the playground', 90, 3, '', None, 12.0),
    ('Ice delivery to the food bank', 45, 4, 'van', 11.0, 15.0),
    ('Hand out cooling packs at the bus stops', 60, 3, '', 12.0, 17.0),
    ('Refill the park\'s water stations', 40, 3, 'van', None, None),
    ('Move the youth club inside', 45, 2, '', 13.0, 16.0),
    ('Sort donated fans', 60, 2, '', None, None),
    ('Paint the bench (can wait)', 60, 1, '', None, None),
]
HEAT_PEOPLE = [('Ines', ('van',), 8.0, 13.0), ('Jo', ('electric',), 9.0, 13.0), ('Kai', ('',), 9.0, 14.0)]

RUSH_JOBS = [
    ('Unload the 40-foot container', 150, 5, 'forklift', 7.0, 11.0),
    ('Pick and pack: next-day orders', 180, 5, '', None, 15.0),
    ('Load the 3 pm courier', 60, 5, '', 14.0, 15.0),
    ('Re-stack the fallen pallet in aisle 4', 45, 4, 'forklift', None, None),
    ('Count stock: high-value cage', 60, 4, 'stock', None, None),
    ('Returns: damaged parcels to inspect', 90, 3, 'stock', None, None),
    ('Shrink-wrap the outgoing pallets', 45, 3, '', 12.0, 14.5),
    ('Label the unlabelled parcels', 60, 3, '', None, None),
    ('Sweep the loading bay', 30, 2, '', None, None),
    ('Restock packing tape and boxes', 20, 2, '', None, None),
    ('Tidy the break room (can wait)', 30, 1, '', None, None),
]
RUSH_PEOPLE = [('Mo', ('forklift',), 6.5, 11.5), ('Noor', ('stock',), 7.0, 12.0), ('Oli', ('',), 10.0, 15.0)]

ORDINARY_JOBS = [
    ('Service a boiler', 60, 3, 'heating', None, None),
    ('Fix a dripping tap', 30, 2, 'plumbing', None, None),
    ('Hang a door', 90, 2, '', None, None),
    ('Rewire a kitchen light', 60, 3, 'electric', 9.0, 13.0),
    ('Quote for a new bathroom', 45, 3, 'plumbing', 13.0, 16.0),
    ('Fix a fence panel', 45, 1, '', None, None),
    ('Unblock a drain', 40, 4, 'plumbing', None, None),
    ('Replace a thermostat', 45, 3, 'heating', None, None),
    ('Put up shelves', 60, 1, '', None, None),
]
ORDINARY_PEOPLE = [('Ana', ('heating', 'plumbing'), 8.0, 12.0), ('Chidi', ('electric',), 9.0, 13.0)]

# The day changes (Orion-Nyx re-plans the rest of it): a job that runs over, and calls that come in mid-morning
STORM_CHANGE = {'at': 10.5, 'late': {'Fallen tree on Elm St, blocking the road': 50},
                'new': [('Tree through a roof: family out of the house', 90, 5, 'saw', None, None),
                        ('No heat: the care home on Birch Rd', 60, 5, 'heating', None, None)]}
RUSH_CHANGE = {'at': 11.0, 'late': {'Unload the 40-foot container': 40},
               'new': [('A second container turned up early', 60, 4, 'forklift', None, None)]}

# A company's day: a field-service firm with a crew of 24 and 150 jobs across a county
TRADES = [('heating', 'Boiler repair', 60), ('heating', 'Boiler service', 45), ('plumbing', 'Leak', 50), ('plumbing', 'Blocked drain', 40),
          ('electric', 'Fault finding', 70), ('electric', 'EV charger install', 150), ('', 'Smart thermostat install', 40),
          ('', 'Meter reading', 15), ('', 'Window seal', 35), ('electric', 'Solar panel check', 60)]
STREETS = ('Oak', 'Elm', 'Mill', 'Station', 'Church', 'High', 'Park', 'Green', 'Bridge', 'King', 'Queen', 'Hill', 'Lake', 'Market')


def company_day(seed=1, people=24, jobs=150):
    """A big firm's day, made up: named jobs and people (Orion's World), across a county (30 km), at 40 km/h."""
    from orion.crew import World
    r = np.random.default_rng([seed, 24])
    xy = r.random((jobs + people, 2)) * 30
    travel = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) * 1.3 / 40.0
    js = []
    for i in range(jobs):
        skill, what, minutes = TRADES[int(r.integers(len(TRADES)))]
        j = {'name': '%s, %d %s %s' % (what, r.integers(1, 200), STREETS[int(r.integers(len(STREETS)))], ('St', 'Rd', 'Ave', 'Lane')[i % 4]),
             'hours': minutes / 60 * float(r.uniform(0.8, 1.3)), 'priority': int(r.choice([1, 2, 3, 4, 5], p=[.1, .25, .35, .2, .1])),
             'skill': skill, 'place': i}
        if r.random() < 0.4:                                     # the customer gave a window
            j['early'] = float(r.choice([8.0, 10.0, 12.0, 14.0]))
            j['late'] = j['early'] + float(r.choice([2.0, 3.0, 4.0]))
        js.append(j)
    names = ('Ada', 'Bo', 'Cy', 'Dee', 'Eli', 'Fay', 'Gus', 'Hal', 'Ivy', 'Jon', 'Kit', 'Lou', 'Max', 'Ned', 'Oz', 'Pia', 'Quin', 'Rae',
             'Sol', 'Tia', 'Uma', 'Vic', 'Wes', 'Xan', 'Yan', 'Zoe')
    crew = []
    for k in range(people):
        sk = {t for t in ('heating', 'plumbing', 'electric') if r.random() < 0.45}
        start = float(r.choice([7.0, 7.5, 8.0, 9.0]))
        crew.append({'name': names[k % len(names)] + ('' if k < len(names) else str(k // len(names) + 1)), 'skills': sk,
                     'start': start, 'end': start + float(r.choice([6.0, 8.0, 9.0])), 'home': jobs + k})
    return World(js, crew, travel)


COMPANY_CHANGE = {'at': 11.0, 'late': {}, 'new': [('Gas smell reported: make safe', 45, 5, 'heating', None, None),
                                                  ('Hospital boiler down', 120, 5, 'heating', None, None),
                                                  ('Burst main at the school', 90, 5, 'plumbing', None, None),
                                                  ('Power out at the care home', 60, 5, 'electric', None, None)]}

SITUATIONS = {
    'storm': {
        'name': 'A winter storm', 'icon': 'storm',
        'story': 'A storm comes through overnight: it\'s -11 °C, the sky stays grey, power prices jump, the repair crew\'s phone '
                 'won\'t stop ringing, and the market lurches when the news hits.',
        'hermes': [('home', {'mean_out': -11, 'swing': 4, 'peak': 0.55, 'tau': 11}, 0.0),
                   ('battery', {'peak_sun': 0.7, 'evening': 3.4, 'peak': 0.6, 'soc': 0.35, 'base': 0.8}, 0.0),
                   ('ev', {'arrive': 19.0, 'leave': 6.5, 'soc': 0.15, 'need': 0.9, 'cap': 77.0, 'peak': 0.65, 'night': 0.12}, 0.0)],
        'orion': ('The repair crew\'s storm day', STORM_JOBS, STORM_PEOPLE),
        'change': STORM_CHANGE,
        'kepler': {'shock': 'drop', 'size': -0.09, 'at': 230, 'short': False},
    },
    'heat': {
        'name': 'A heat wave', 'icon': 'sun',
        'story': 'Day four of a heat wave: 36 °C, the panels in full sun, everyone\'s air conditioning on at once, and volunteers '
                 'keeping people cool and watered. The market is jumpy.',
        'hermes': [('home', {'mean_out': 36, 'swing': 7, 'peak': 0.55, 'tau': 9}, 0.0),
                   ('battery', {'peak_sun': 8.5, 'evening': 4.2, 'peak': 0.6, 'soc': 0.5, 'base': 1.0}, 0.0),
                   ('building', {'mean_out': 33, 'swing': 7, 'size': 180, 'people': 0.9, 'peak': 0.5, 'demand': 1.4}, 0.0)],
        'orion': ('Volunteers on a heat-wave day', HEAT_JOBS, HEAT_PEOPLE),
        'kepler': {'shock': 'jumpy', 'size': 2.2, 'at': 150, 'short': False},
    },
    'crash': {
        'name': 'A market crash', 'icon': 'chart',
        'story': 'The market falls by a third in five weeks. Kepler trades it twice: once only able to step aside, once able to bet '
                 'on falls. Meanwhile, an ordinary day at home and on the job.',
        'hermes': [('battery', {}, 0.0)],
        'orion': ('An ordinary day for a small repair firm', ORDINARY_JOBS, ORDINARY_PEOPLE),
        'kepler': {'shock': 'crash', 'size': -0.33, 'at': 200, 'short': 'both'},
    },
    'company': {
        'name': 'A company\'s day', 'icon': 'building',
        'story': 'The same models, for a company: a field-service firm with 24 people and 150 jobs across a county, four emergencies '
                 'phoned in before lunch, 40 electric vans to charge overnight, its office building to keep comfortable, and its '
                 'cash reserve spread over three funds.',
        'hermes': [('ev', {'arrive': [17.0, 19.5], 'leave': [6.0, 7.5], 'soc': [0.1, 0.4], 'need': 0.9, 'cap': 77.0}, 0.0, 40),
                   ('building', {'size': 320, 'people': 0.85, 'mean_out': 18, 'demand': 1.6}, 0.0)],
        'orion': ('The firm\'s field team', 'company', None),
        'change': COMPANY_CHANGE,
        'kepler': {'shock': None, 'short': False, 'portfolio': 3},
    },
    'rush': {
        'name': 'A rush day at the warehouse', 'icon': 'box',
        'story': 'The busiest day of the year: a container to unload, a courier to catch, parcels arriving damaged and unlabelled, '
                 'and the robot crossing a packed floor.',
        'hermes': [('sorting', {'damaged_rate': 0.16, 'no_label_rate': 0.1, 'fragile_rate': 0.25}, 0.0), ('robot', {}, 0.0)],
        'orion': ('The warehouse floor', RUSH_JOBS, RUSH_PEOPLE),
        'change': RUSH_CHANGE,
        'kepler': {'shock': None, 'short': False},
    },
    'landing': {
        'name': 'A windy landing', 'icon': 'rocket',
        'story': 'Sixty-four landers come down in gusty wind, while a robot crosses a busy room and the trader minds the market.',
        'hermes': [('lander', {}, 1.5), ('robot', {}, 0.0)],
        'orion': None,
        'kepler': {'shock': None, 'short': False},
    },
    'ordinary': {
        'name': 'An ordinary day', 'icon': 'day',
        'story': 'Nothing special: a spring day at home, a normal day for a small repair firm, and a normal market. The baseline.',
        'hermes': [('home', {'mean_out': 12}, 0.0), ('battery', {}, 0.0)],
        'orion': ('An ordinary day for a small repair firm', ORDINARY_JOBS, ORDINARY_PEOPLE),
        'kepler': {'shock': None, 'short': False},
    },
}


def world(jobs, people, seed=1, change=None):
    """Orion's World for named jobs and people: places spread over a small town (km), driven at 30 km/h. With a
    change, the jobs that come in later are added at the end; returns (world, their indexes, late {index: hours})."""
    from orion.crew import World
    if jobs == 'company':
        w = company_day(seed)
        if not change:
            return w
        js = list(w.jobs)
        r = np.random.default_rng([seed, 25])
        for name, minutes, pri, skill, early, late in change['new']:
            js.append({'name': name, 'hours': minutes / 60.0, 'priority': pri, 'skill': skill, 'place': int(r.integers(w.n))})
        return World(js, w.crew, w.travel), list(range(w.n, len(js))), {}
    if change:
        n0 = len(jobs)
        w = world(list(jobs) + list(change['new']), people, seed)
        names = {j['name']: i for i, j in enumerate(w.jobs)}
        return w, list(range(n0, w.n)), {names[k]: m / 60.0 for k, m in change['late'].items()}
    r = np.random.default_rng(seed)
    n, m = len(jobs), len(people)
    xy = r.random((n + m, 2)) * 12
    travel = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) * 1.3 / 30.0
    js = []
    for i, (name, minutes, pri, skill, early, late) in enumerate(jobs):
        j = {'name': name, 'hours': minutes / 60.0, 'priority': pri, 'skill': skill, 'place': i}
        if early is not None:
            j['early'] = early
        if late is not None:
            j['late'] = late
        js.append(j)
    crew = [{'name': nm, 'skills': set(s for s in sk if s), 'start': a, 'end': b, 'home': n + k} for k, (nm, sk, a, b) in enumerate(people)]
    return World(js, crew, travel)


def markets(n, seed=1):
    """n made-up funds for a portfolio, a couple of years each."""
    from kepler import market as M
    return [M.made_up(M.WARM + 500, seed=9200 + 31 * seed + k, name=('fund A', 'fund B', 'fund C', 'fund D', 'fund E')[k % 5])
            for k in range(n)]


def market(spec, seed=1):
    """Kepler's market for this situation: a made-up one, with what happens to it put in. Returns (prices, the day
    shown from: the weeks around what happens)."""
    from kepler import market as M
    days = M.WARM + 320
    p = M.made_up(days, seed=9100 + seed, name='the market')
    kind, at = spec.get('shock'), spec.get('at', 200)
    if kind:
        t = np.arange(days - M.WARM, dtype=float)
        if kind == 'drop':                          # a sudden fall over three days, then most of it comes back
            path = np.where(t < at, 0.0, spec['size'] * np.minimum(1, (t - at + 1) / 3) * np.exp(-np.maximum(0, t - at - 3) / 25))
        elif kind == 'crash':                       # a third off in five weeks, then a slow, partial recovery
            down = np.clip((t - at) / 25, 0, 1)
            path = spec['size'] * down * (1 - 0.35 * np.clip((t - at - 25) / 70, 0, 1))
        else:                                       # jumpy: the same trend, with much bigger daily swings (log returns)
            noise = np.random.default_rng(seed).standard_t(4, len(t)) * 0.012 * (spec['size'] - 1)
            path = np.cumsum(np.where(t < at, 0.0, noise))
        mult = np.concatenate([np.ones(M.WARM), np.exp(path) if kind == 'jumpy' else 1 + path])
        for k in ('close', 'open', 'high', 'low'):
            v = getattr(p, k)
            if v is not None:
                setattr(p, k, v * mult)
        if hasattr(p, 'moods'):
            p.moods = list(p.moods)
    show_from = max(0, (at if kind else 200) - 120)
    return p, show_from
