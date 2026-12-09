"""Hyperion's model lines: each batch of models, trained together, with its own name and its own settings.

    Primal   the first batch (December 2026, one A100): Kepler-Primal, Hermes-Primal, Orion-Primal,
               Phaethon-Primal and Phaethon-Code-Primal
    Nyx        the next batch (one H200): every model several times bigger, trained longer, on wider worlds,
               and Phaethon Code trained for the first time (on its own fixes that passed the tests)
    Aegis      hidden and invite-only (never in the public catalogue): every model as strong as its kind can be
               made, budget no matter. Kepler-Aegis a quant (a big calculator and a deep multi-market trader on the
               GPU), Hermes-Aegis pilots eight times wider flown thousands of worlds at once on the GPU,
               Orion-Aegis a GPU route solver and a live dispatcher, Phaethon-Aegis Kimi K3 (2.8T) with tools and
               MCP connectors, Phaethon-Code-Aegis GLM-5.3 (743B). Phaethon's two train on GPU clusters
               (train_aegis/); the other three on one 8-GPU node, with the studio. And it keeps improving itself:
               every new version waits for the owner's approval (train_aegis/improve.py).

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

# Aegis: even wider worlds (every climate, every kind of house and building, a much windier landing), and half of
# Orion's days nearly half company days, up to 40 people and 250 jobs.
WIDER = {k: dict(v) for k, v in WIDE.items()}
WIDER['home'].update(mean_out=[-25, 45], swing=[1, 14], tau=[4, 30])
WIDER['battery'].update(peak_sun=[0.2, 12.0], evening=[0.6, 6.0])
WIDER['ev'].update(cap=[20.0, 200.0])
WIDER['building'].update(mean_out=[-25, 45], size=[10, 1500])
WIDER['sorting'].update(damaged_rate=[0.01, 0.3], no_label_rate=[0.0, 0.2])
COMPANY_AEGIS = {'share': 0.4, 'people': [8, 40], 'jobs': [40, 250]}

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
                   'wind': 1.0, 'skills': HERMES_NYX, 'gpu': True},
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
    'aegis': {
        # The budget Aegis (the default): Kepler, Hermes and Orion on one H200 pod for about half a day, and Phaethon's
        # two as Kimi K3 itself on your own RunPod serverless endpoint (serve/k3): a 2-bit copy (Unsloth's UD-IQ2_XXS,
        # about 660 GB) on 4 x B300 that only runs while it's answering. One endpoint serves both Phaethon-Aegis and
        # Phaethon-Code-Aegis. The cluster training (train_aegis/glm.sh, and K3's routes in train_aegis/README.md) is for later.
        'name': 'Aegis', 'out': 'out-aegis', 'when': 'after Nyx', 'hidden': True,
        'gpu': 'one H200 (Kepler, Hermes, Orion); Phaethon and Phaethon Code: Kimi K3 on 4 x B300, only while answering',
        'price': 3.99, 'hours': '12-18',
        'cluster': ['phaethon', 'code'],                # not trained by the studio: Kimi K3 as it is (or train_aegis/, later)
        'hf': {'files': 'hyperion-aegis', 'phaethon': 'phaethon-aegis', 'code': 'phaethon-code-aegis'},
        'kepler': {'config': 'aegis', 'steps': 60000, 'batch': 192, 'lr': 2.5e-4, 'warmup': 2000, 'every': 3000, 'fast': True,
                   'trader': {'hidden': 160, 'generations': 1200, 'pool': 960, 'markets': 64, 'pairs': 40},
                   # the quant: a deep trader across many markets at once, learned on the GPU (train_aegis/kepler_quant.py)
                   'quant': {'assets': 32, 'window': 128, 'dim': 256, 'layers': 6, 'heads': 8, 'steps': 15000, 'batch': 128,
                             'lr': 2.5e-4, 'cost_bp': 5.0, 'every': 1000}},
        'hermes': {'hidden': [256, 256], 'generations': 1500, 'pairs': 64, 'worlds': 64, 'sigma': 0.035, 'lr': 0.02, 'wide': WIDER,
                   'wind': 1.5, 'skills': HERMES_NYX, 'gpu': True},
        'orion': {'routes': {'hidden': 128, 'generations': 1200, 'pairs': 32, 'maps': 48, 'stops': 30},
                  'crews': {'hidden': 128, 'generations': 600, 'pairs': 32, 'maps': 48, 'company': COMPANY_AEGIS},
                  # the route solver: attention over every stop, learned on the GPU (train_aegis/orion_solver.py)
                  'solver': {'dim': 192, 'layers': 4, 'heads': 12, 'stops': [20, 50], 'kinds': ['tsp', 'cvrp', 'deliveries'],
                             'steps': 20000, 'batch': 64, 'lr': 1e-4, 'every': 1000}},
        'phaethon': {'base': 'moonshotai/Kimi-K3',
                     # how it runs today: serve/k3 (llama.cpp) on a RunPod serverless endpoint, scale to zero
                     'k3': {'worker': 'serve/k3', 'repo': 'unsloth/Kimi-K3-GGUF', 'quant': 'UD-IQ2_XXS', 'gpus': 4, 'gpu': 'B300',
                            'fallback': '8 x H200', 'idle': 60, 'timeout': 900, 'slots': 4, 'ctx': 65536},
                     'trainer': 'miles', 'mode': 'lora', 'rank': 64, 'alpha': 128, 'lr': 2e-5,
                     'epochs': 2, 'most': 32768, 'gpus': 64, 'smoke': 'Kimi-K3-4layer', 'hf_copy': True,
                     'serve': {'gpus': 8, 'gpu': 'B300', 'tool_parser': 'kimi_k3', 'reasoning_parser': 'kimi_k3'},
                     'data': {'money': 20000, 'tables': 20000, 'company': 20000, 'deliveries': 6000, 'home': 3000, 'missing': 3000,
                              'crews': 6000, 'charging': 3000, 'buildings': 3000, 'portfolios': 3000, 'think': 0.5, 'mcp': 20000}},
        'code': {'brain': 'zai-org/GLM-5.3', 'k3': 'phaethon',     # today: the same Kimi K3 endpoint as Phaethon-Aegis
                 'learn': True, 'trainer': 'megatron-swift', 'tasks': 'mbpp', 'attempts': 4, 'rank': 64,
                 'alpha': 128, 'lr': 2e-5, 'epochs': 2, 'most': 65536, 'gpus': 16, 'train_from': 'zai-org/GLM-5.3-BF16',
                 'serve': {'gpus': 8, 'gpu': 'B200', 'tool_parser': 'glm47', 'reasoning_parser': 'glm47'}},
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
                 'does': 'The one you talk to: it thinks, and uses the others (and a calculator) as its tools. On Aegis it works '
                       'like an agent: it uses your tools and MCP connectors too.'},
    'code': {'for': 'the coder', 'color': '#c3e88d',
             'does': 'A coding model with hands: it reads your project, edits it and runs your tests until they pass.'},
}

SIZES = {
    'primal': {'kepler': '14.3M (and a 656-weight trader)', 'hermes': '5 skills, about 5,000 weights each',
                 'orion': 'routes and crews, about 1,000 weights each', 'phaethon': '1.7B (Qwen3, LoRA)', 'code': '27B (Qwen3.8, not trained)'},
    'nyx': {'kepler': '59M (and a 2,000-weight trader)', 'hermes': '7 skills, about 20,000 weights each',
            'orion': 'routes and crews, about 3,000 weights each', 'phaethon': '8B (Qwen3, LoRA rank 64)',
            'code': '27B (Qwen3.8, LoRA on its own fixes)'},
    'aegis': {'kepler': 'about 90M, a 5M-weight quant across 32 markets, and a 3,100-weight trader',
              'hermes': '7 skills, about 70,000 weights each', 'orion': 'a 2M-weight route solver, and routes and crews',
              'phaethon': '2.8T (Kimi K3, 104B active, LoRA rank 64)', 'code': '743B (GLM-5.3, 39B active, LoRA rank 64)'},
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
    'aegis': {'kepler': ['A quant: a deep trader that reads 32 markets at once and sizes every position, learned on the GPU',
                         'A calculator half again as big as Nyx\'s', 'Specialise it on your own markets\' prices'],
              'hermes': ['Pilots four times wider, each skill flown on 8,000 worlds at once on the GPU',
                         'Learned on the widest worlds yet: every climate, every size of building, a stormy landing'],
              'orion': ['A route solver on the GPU: looks at every stop at once and tries every start',
                        'A live dispatcher: re-plans as jobs come in, run late or are cancelled',
                        'Company days of up to 40 people and 250 jobs'],
              'phaethon': ['Kimi K3, 2.8 trillion weights: thinks, sees pictures, reads a million tokens',
                           'Works like an agent: your tools and MCP connectors, and Hyperion\'s models as its own tools',
                           'Improves itself: practises, keeps what checks out, and a new version waits for your approval'],
              'code': ['GLM-5.3, 743 billion weights: one of the strongest open coders',
                       'Learned from its own fixes that passed the tests, and keeps practising']},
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


def public():
    """The lines anyone may see (Aegis is hidden)."""
    return [lid for lid, L in LINES.items() if not L.get('hidden')]


def catalogue(hidden=False):
    """Every line and every model in it, for the website, the API and Helios. Hidden lines (Aegis) only with
    hidden=True: the API answers for them only through the Aegis gateway."""
    out_ = {'lines': [], 'models': []}
    for lid, L in LINES.items():
        if L.get('hidden') and not hidden:
            continue
        out_['lines'].append({'id': lid, 'name': L['name'], 'when': L['when'], 'gpu': L['gpu'], 'hf': L['hf']})
        for job in FAMILY:
            out_['models'].append(dict({'id': model_id(job, lid), 'name': name(job, lid), 'family': job, 'line': lid,
                                        'size': SIZES[lid][job], 'new': NEW[lid][job]}, **ABOUT[job]))
    return out_


if __name__ == '__main__':
    json.dump(catalogue(hidden='--hidden' in sys.argv), sys.stdout, indent=1)
    sys.stdout.write('\n')
