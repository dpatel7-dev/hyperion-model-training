"""Hyperion's model lines: each batch of models, trained together, with its own name and its own settings.

    Primal   the first batch (December 2026, one A100): Kepler-Primal, Hermes-Primal, Orion-Primal,
               Phaethon-Primal and Phaethon-Code-Primal
    Nyx        the next batch (one H200): every model several times bigger, trained longer, on wider worlds,
               and Phaethon Code trained for the first time (on its own fixes that passed the tests)
    (Aegis comes after Nyx.)

The line a run belongs to comes from HYPERION_LINE (primal if it isn't set): the studio sets it
(python3 studio.py --line nyx), and every script it starts reads its settings from here. Each line keeps its
files apart (Primal in out/, Nyx in out-nyx/), so both can be on one pod.

    python3 -m common.lines              # every line and model, as JSON (the website and the API read this)
"""
import json
import os
import sys

DEFAULT = 'primal'
FAMILY = ['kepler', 'hermes', 'orion', 'phaethon', 'code']
FAMILY_NAME = {'kepler': 'Kepler', 'hermes': 'Hermes', 'orion': 'Orion', 'phaethon': 'Phaethon', 'code': 'Phaethon-Code'}

# Hermes-Nyx learns on wider worlds than Primal's: colder winters and hotter summers, cloudy days and storms for
# the battery, more damaged and unlabelled parcels. (The robot and the lander have no settings: they get a bigger
# brain and longer, and the lander more wind.)
WIDE = {
    'home': {'mean_out': [-15, 38], 'swing': [2, 11], 'tau': [6, 24], 'cap': [1.2, 3.4], 'peak': [0.24, 0.6]},
    'battery': {'soc': [0.05, 0.95], 'peak_sun': [0.3, 9.0], 'base': [0.2, 1.2], 'evening': [1.0, 4.5], 'peak': [0.25, 0.65],
                'sell': [0.02, 0.12]},
    'sorting': {'damaged_rate': [0.02, 0.2], 'fragile_rate': [0.05, 0.35], 'no_label_rate': [0.01, 0.12]},
    # the add-ons: every kind of car, and buildings from a shop to an office block
    'ev': {'arrive': [14.0, 23.0], 'leave': [5.0, 10.0], 'soc': [0.05, 0.7], 'cap': [30.0, 135.0], 'peak': [0.25, 0.7],
           'night': [0.04, 0.2]},
    'building': {'mean_out': [-15, 38], 'swing': [2, 12], 'size': [20, 600], 'people': [0.2, 1.0], 'peak': [0.12, 0.55],
                 'demand': [0.2, 2.0]},
}

# Hermes's skills on each line. Nyx adds two: charging an electric car (or a fleet of them) and an office
# building's heating and cooling, zone by zone.
HERMES_PRIMAL = ['home', 'battery', 'robot', 'sorting', 'lander']
HERMES_NYX = HERMES_PRIMAL + ['ev', 'building']

# Orion-Nyx also learns on company-sized days (a quarter of them): 8-30 people and 40-200 jobs.
COMPANY = {'share': 0.25, 'people': [8, 30], 'jobs': [40, 200]}

LINES = {
    'primal': {
        'name': 'Primal', 'out': 'out', 'when': 'December 2026', 'gpu': 'one A100 SXM (80 GB)', 'price': 2.19, 'hours': '5-6',
        'hf': {'files': 'hyperion-models'},
        'kepler': {'config': 'base', 'steps': 30000, 'batch': 128, 'lr': 3e-4, 'warmup': 500, 'every': 1000, 'fast': False,
                   'trader': {'hidden': 32, 'generations': 300, 'pool': 240, 'markets': 24, 'pairs': 12}},
        'hermes': {'hidden': None, 'generations': 600, 'pairs': 16, 'worlds': 24, 'sigma': 0.05, 'lr': 0.03, 'wide': {}, 'wind': 0.0,
                   'skills': HERMES_PRIMAL},
        'orion': {'routes': {'hidden': 32, 'generations': 600, 'pairs': 24, 'maps': 48, 'stops': 20},
                  'crews': {'hidden': 32, 'generations': 300, 'pairs': 24, 'maps': 48, 'company': None}},
        'phaethon': {'base': 'Qwen/Qwen3-1.7B', 'teacher': None,
                     'data': {'money': 4000, 'tables': 4000, 'company': 4000, 'deliveries': 1000, 'home': 500, 'missing': 500, 'think': 0.2},
                     'distill': 6000, 'rank': 32, 'alpha': 64, 'lr': 1e-4, 'micro': 8, 'accum': 4, 'most': 2048,
                     'questions': 2000, 'held': 500, 'hf_copy': False},
        'code': {'brain': 'Qwen/Qwen3.8-27B', 'learn': False},
    },
    'nyx': {
        'name': 'Nyx', 'out': 'out-nyx', 'when': 'next', 'gpu': 'one H200 (141 GB)', 'price': 3.99, 'hours': '12-15',
        'hf': {'files': 'hyperion-nyx', 'phaethon': 'phaethon-nyx', 'code': 'phaethon-code-nyx'},
        'kepler': {'config': 'nyx', 'steps': 60000, 'batch': 192, 'lr': 2.5e-4, 'warmup': 1500, 'every': 2000, 'fast': True,
                   'trader': {'hidden': 96, 'generations': 900, 'pool': 720, 'markets': 48, 'pairs': 32}},
        'hermes': {'hidden': [128, 128], 'generations': 1200, 'pairs': 24, 'worlds': 32, 'sigma': 0.04, 'lr': 0.02, 'wide': WIDE,
                   'wind': 1.0, 'skills': HERMES_NYX},
        'orion': {'routes': {'hidden': 96, 'generations': 1200, 'pairs': 32, 'maps': 48, 'stops': 25},
                  'crews': {'hidden': 96, 'generations': 600, 'pairs': 32, 'maps': 48, 'company': COMPANY}},
        'phaethon': {'base': 'Qwen/Qwen3-8B', 'teacher': 'brain',
                     'data': {'money': 12000, 'tables': 12000, 'company': 12000, 'deliveries': 3000, 'home': 1500, 'missing': 1500, 'think': 0.3,
                              'crews': 3000, 'charging': 1500, 'buildings': 1500, 'portfolios': 1000},
                     'distill': 12000, 'rank': 64, 'alpha': 128, 'lr': 1e-4, 'micro': 4, 'accum': 8, 'most': 3072,
                     'questions': 1200, 'held': 300, 'hf_copy': True},
        'code': {'brain': 'Qwen/Qwen3.8-27B', 'learn': True, 'tasks': 'mbpp', 'attempts': 2, 'rank': 32, 'alpha': 64, 'lr': 1e-4,
                 'epochs': 2, 'most': 12288, 'accum': 16},
    },
}

# What each model is, for people: the studio's cards, the website's model pages, the API and aether.
ABOUT = {
    'kepler': {'for': 'numbers you can trust, and a quant', 'color': '#8c8cff',
               'does': 'Writes and runs the exact sums behind money, tables and a company\'s books, and trades a market as a quant.'},
    'hermes': {'for': 'quick decisions: homes, cars, buildings, robots', 'color': '#ffb36b',
               'does': 'Makes the small decisions, again and again: heating, a home battery, a robot in a crowd, a sorting line, a '
                       'landing, and (new in Nyx) charging cars and running a building.'},
    'orion': {'for': 'plans: deliveries, and crews\' jobs', 'color': '#5fd3c6',
              'does': 'Plans: delivery routes, and a crew\'s day of jobs (who does what, and when), and re-plans the rest of '
                      'the day when it changes (new in Nyx).'},
    'phaethon': {'for': 'the one you talk to', 'color': '#f2709a',
                 'does': 'The one you talk to: it thinks, and uses the others (and a calculator) as its tools.'},
    'code': {'for': 'the coder', 'color': '#c3e88d',
             'does': 'A coding model with hands: it reads your project, edits it and runs your tests until they pass.'},
}

SIZES = {
    'primal': {'kepler': '14.3M (and a 656-weight trader)', 'hermes': '5 skills, about 5,000 weights each',
                 'orion': 'routes and crews, about 1,000 weights each', 'phaethon': '1.7B (Qwen3, LoRA)', 'code': '27B (Qwen3.8, not trained)'},
    'nyx': {'kepler': '59M (and a 2,000-weight trader)', 'hermes': '7 skills, about 20,000 weights each',
            'orion': 'routes and crews, about 3,000 weights each', 'phaethon': '8B (Qwen3, LoRA rank 64)',
            'code': '27B (Qwen3.8, LoRA on its own fixes)'},
}


# What each line adds, model by model (the website's model pages and aether show it). Everyone gets the same models
# and the same power: a person with one car or one house, and a company with a fleet or an office block.
NEW = {
    'primal': {'kepler': ['The calculator half: exact sums on a table or a company\'s books', 'A trader you specialise on your market'],
               'hermes': ['Five skills: a home\'s heating, a home battery, a robot in a crowd, a sorting line, a landing'],
               'orion': ['Delivery routes', 'A crew\'s day of jobs: who does what, and when'],
               'phaethon': ['Talks, thinks, and uses the others as tools'],
               'code': ['Reads your project, edits it and runs the tests']},
    'nyx': {'kepler': ['About 4x bigger, and it learned twice as long', 'Several markets in one account: it shares the money out by '
                       'how calm each one is and decides in or out inside each share'],
            'hermes': ['Charging an electric car, or a whole fleet of them, as cheaply as it can while making sure each is ready',
                       'An office building\'s heating and cooling, zone by zone, keeping the day\'s highest draw down',
                       'Learned on wider worlds: colder, hotter, more damaged parcels, a windier landing'],
            'orion': ['Re-plans the rest of the day when a job runs late or an urgent one comes in',
                      'Learned on company-sized days too: up to 30 people and 200 jobs'],
            'phaethon': ['8B instead of 1.7B, taught by a 27B model', 'Calls the new skills as its tools'],
            'code': ['Learned from its own fixes that passed the tests (974 practice tasks)']},
}


def current():
    """The id of the line this run belongs to (HYPERION_LINE, else primal)."""
    line = os.environ.get('HYPERION_LINE', DEFAULT).strip().lower() or DEFAULT
    if line not in LINES:
        raise SystemExit('There\'s no line called "%s" (the lines: %s).' % (line, ', '.join(LINES)))
    return line


def get(line=None):
    return LINES[line or current()]


def settings(job, line=None):
    """One model's settings in this run's line."""
    return LINES[line or current()][job]


def out(job=None, line=None):
    """Where this line keeps a model's files: out/kepler for Primal, out-nyx/kepler for Nyx."""
    root = LINES[line or current()]['out']
    return os.path.join(root, job) if job else root


def name(job, line=None):
    """A model's full name, like Kepler-Nyx or Phaethon-Code-Primal."""
    return '%s-%s' % (FAMILY_NAME[job], LINES[line or current()]['name'])


def model_id(job, line=None):
    """kepler-nyx, phaethon-code-primal: the id the API and aether use."""
    return name(job, line).lower()


def catalogue():
    """Every line and every model in it, for the website, the API and aether."""
    out_ = {'lines': [], 'models': []}
    for lid, L in LINES.items():
        out_['lines'].append({'id': lid, 'name': L['name'], 'when': L['when'], 'gpu': L['gpu'], 'hf': L['hf']})
        for job in FAMILY:
            out_['models'].append(dict({'id': model_id(job, lid), 'name': name(job, lid), 'family': job, 'line': lid,
                                        'size': SIZES[lid][job], 'new': NEW[lid][job]}, **ABOUT[job]))
    return out_


if __name__ == '__main__':
    json.dump(catalogue(), sys.stdout, indent=1)
    sys.stdout.write('\n')
