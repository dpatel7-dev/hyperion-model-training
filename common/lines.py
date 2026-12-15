"""Hyperion's model lines: each batch of models, trained together, with its own name and its own settings.

    Primal      the first batch (December 2026, one A100): Kepler-Primal, Hermes-Primal, Orion-Primal,
                Phaethon-Primal and Phaethon-Code-Primal
    Nyx         the second (December 2026, one H200): every model several times bigger, trained longer, on wider
                worlds, and Phaethon Code trained for the first time (on its own fixes that passed the tests)
    Aether      the next: it builds off Nyx (the same sizes, so every model starts from what Nyx learned), then
                learns longer on Aegis's wider worlds and bigger company days. Then Aether updates, each building
                off the last Aether, and, built off Aether, the next Aegis.
    Aether-LTS  Aether 1.0 kept exactly as it is, for a year (Long Term Service): for anyone who needs the same
                answers tomorrow as today. Nothing to train: it's Aether 1.0's files, tagged on Hugging Face.
    Aegis       hidden and invite-only (never in the public catalogue), near-enterprise and enterprise: Kepler-Aegis
                a quant (a big calculator and a deep multi-market trader on the GPU), Hermes-Aegis pilots four times
                wider than Nyx's flown on thousands of worlds at once on the GPU, Orion-Aegis a GPU route solver and
                a live dispatcher, all on one B200 pod for about $200-500 (the studio stops itself before $950), and
                Phaethon-Aegis and Phaethon-Code-Aegis the full Kimi K3 (2.8T) with tools and MCP connectors, on
                8 B300s that only run while they answer (serve/llm). It keeps improving itself: every new version
                waits for the owner's approval (train_aegis/improve.py).
    Lambda      the redesign (December 2026): every model general in its field, and strong in it, each in its own
                workspace and on its own computer, and a sixth model, Euclid, that makes 3D models in OpenSCAD. Kimi
                K3.1 Pro (2.8T, near Opus) teaches first, on 8 B300s for about 5.5 hours; then the six learn on one
                B300. Each model has three sub-models (common/submodels.py), and Phaethon can search the web. Max
                mode is Kimi K3.1 Pro itself, on its own endpoint, only while it answers. train_lambda/README.md.
    Ano         after Lambda, named for the new year: what Lambda learned, for everyone (planned).

The line a run belongs to comes from HYPERION_LINE (primal if it isn't set): the studio sets it
(python3 studio.py --line nyx), and every script it starts reads its settings from here. Each line keeps its
files apart (Primal in out/, Nyx in out-nyx/, Aether in out-aether/), so they can share a pod.

    python3 -m common.lines              # every line and model, as JSON (the website and the API read this)
"""
import json
import os
import sys

DEFAULT = 'primal'
FAMILY = ['kepler', 'hermes', 'orion', 'phaethon', 'code']           # every line has these five
FAMILY_NAME = {'kepler': 'Kepler', 'hermes': 'Hermes', 'orion': 'Orion', 'phaethon': 'Phaethon', 'code': 'Phaethon-Code',
               'euclid': 'Euclid'}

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
        'name': 'Primal', 'out': 'out', 'when': 'December 2026', 'status': 'trained', 'gpu': 'one A100 SXM (80 GB)', 'price': 2.19,
        'hours': '5-6',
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
        'name': 'Nyx', 'out': 'out-nyx', 'when': 'December 2026', 'status': 'trained', 'gpu': 'one H200 (141 GB)', 'price': 3.99,
        'hours': '12-15',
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
                     'epochs': 0.4,          # (the first 40% of one pass over its 61,000 practice examples: a whole pass was 13 hours on an H200)
                     'questions': 1200, 'held': 300, 'hf_copy': True,
                     # nyx-retrained (train_phaethon/retrain.py): from Phaethon-Nyx's own LoRA, on fresh practice that plans
                     # whole nights with Hermes (home_plan), says what it assumed, and explains Hermes's decisions
                     'retrain': {'tag': 'nyx-retrained', 'distill': 1500, 'epochs': 0.8, 'lr': 5e-5,
                                 'data': {'money': 1000, 'tables': 1000, 'company': 1000, 'deliveries': 300, 'home': 1200, 'nights': 2000,
                                          'missing': 300, 'crews': 400, 'charging': 250, 'buildings': 250, 'portfolios': 150, 'think': 0.3}}},
        'code': {'brain': 'Qwen/Qwen3.8-27B', 'learn': True, 'tasks': 'mbpp', 'attempts': 2, 'rank': 32, 'alpha': 64, 'lr': 1e-4,
                 'epochs': 2, 'most': 12288, 'accum': 16},
    },
    'aegis': {
        # Kepler, Hermes and Orion as strong as one B200 pod makes them in about a day and a half (about $200-500; the
        # studio stops itself before $950), and Phaethon's two as the full Kimi K3 on your own RunPod endpoint
        # (serve/llm): 8 B300s that only run while they're answering, woken fast by peachytime. One endpoint serves both
        # Phaethon-Aegis and Phaethon-Code-Aegis. Training the big two (train_aegis/glm.sh, and K3's routes in
        # train_aegis/README.md) is for later.
        'name': 'Aegis', 'out': 'out-aegis', 'when': 'after Nyx', 'status': 'next', 'hidden': True,
        'gpu': 'one B200 (Kepler, Hermes, Orion); Phaethon and Phaethon Code: the full Kimi K3 on 8 B300s, only while answering',
        'price': 7.99, 'hours': '30-45', 'aim': [200, 500], 'most': 950,
        'cluster': ['phaethon', 'code'],                # not trained by the studio: Kimi K3 as it is (or train_aegis/, later)
        'hf': {'files': 'hyperion-aegis', 'phaethon': 'phaethon-aegis', 'code': 'phaethon-code-aegis'},
        'kepler': {'config': 'aegis', 'steps': 80000, 'batch': 256, 'lr': 2e-4, 'warmup': 3000, 'every': 4000, 'fast': True,
                   'trader': {'hidden': 256, 'generations': 1600, 'pool': 1600, 'markets': 96, 'pairs': 64},
                   # the quant: a deep trader across many markets at once, learned on the GPU (train_aegis/kepler_quant.py)
                   'quant': {'assets': 48, 'window': 128, 'dim': 384, 'layers': 8, 'heads': 8, 'steps': 30000, 'batch': 128,
                             'lr': 2e-4, 'cost_bp': 5.0, 'every': 1000}},
        'hermes': {'hidden': [512, 512], 'generations': 2500, 'pairs': 128, 'worlds': 96, 'sigma': 0.03, 'lr': 0.015, 'wide': WIDER,
                   'wind': 1.5, 'skills': HERMES_NYX, 'gpu': True},
        'orion': {'routes': {'hidden': 128, 'generations': 1500, 'pairs': 48, 'maps': 64, 'stops': 40},
                  'crews': {'hidden': 128, 'generations': 800, 'pairs': 48, 'maps': 64, 'company': COMPANY_AEGIS},
                  # the route solver: attention over every stop, learned on the GPU (train_aegis/orion_solver.py)
                  'solver': {'dim': 256, 'layers': 6, 'heads': 16, 'stops': [20, 50, 100], 'kinds': ['tsp', 'cvrp', 'deliveries'],
                             'steps': 40000, 'batch': 64, 'lr': 1e-4, 'every': 1000}},
        'phaethon': {'base': 'moonshotai/Kimi-K3',
                     # how it runs today: serve/llm (vLLM, peachytime) on a RunPod serverless endpoint, scale to zero
                     'k3': {'worker': 'serve/llm', 'preset': 'kimi-k3', 'repo': 'moonshotai/Kimi-K3', 'gpus': 8, 'gpu': 'B300',
                            'idle': 60, 'timeout': 900, 'slots': 8, 'ctx': 262144,
                            'cheaper': 'LLM_PRESET=kimi-k3-2bit: Unsloth\'s 2-bit copy on 4 B300s (serve/llm/Dockerfile.llama)'},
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
    'aether': {
        # Aether builds off Nyx: the same sizes, so every model starts from what Nyx learned (common/buildoff.py) and
        # spends its time getting better rather than starting again, on Aegis's wider worlds and bigger company days.
        # After 1.0: Aether updates (python3 studio.py --line aether --from aether: each starts from the last saved
        # Aether), Aether-LTS (1.0 kept as it is), and then, built off Aether, the next Aegis.
        'name': 'Aether', 'out': 'out-aether', 'when': 'December 2026', 'status': 'trained', 'builds_off': 'nyx', 'version': '1.0',
        'gpu': 'one H200 (141 GB)', 'price': 5.29, 'hours': '14',
        # trained December 11-12, 2026 ($78.47): Phaethon passed its check against Phaethon-Nyx; tested December 12
        'hf': {'files': 'hyperion-aether', 'phaethon': 'phaethon-aether', 'code': 'phaethon-code-aether'},
        'kepler': {'config': 'nyx', 'steps': 40000, 'batch': 192, 'lr': 1.5e-4, 'warmup': 500, 'every': 2000, 'fast': True,
                   'trader': {'hidden': 96, 'generations': 900, 'pool': 960, 'markets': 64, 'pairs': 32}},
        'hermes': {'hidden': [128, 128], 'generations': 1000, 'pairs': 32, 'worlds': 64, 'sigma': 0.03, 'lr': 0.015, 'wide': WIDER,
                   'wind': 1.5, 'skills': HERMES_NYX, 'gpu': True},
        'orion': {'routes': {'hidden': 96, 'generations': 900, 'pairs': 32, 'maps': 64, 'stops': 30},
                  'crews': {'hidden': 96, 'generations': 500, 'pairs': 32, 'maps': 64, 'company': COMPANY_AEGIS}},
        'phaethon': {'base': 'Qwen/Qwen3-8B', 'teacher': 'brain',
                     'data': {'money': 16000, 'tables': 16000, 'company': 20000, 'deliveries': 4000, 'home': 2000, 'nights': 2500, 'missing': 2000,
                              'think': 0.35, 'crews': 6000, 'charging': 2500, 'buildings': 2500, 'portfolios': 2000},
                     'distill': 8000, 'rank': 64, 'alpha': 128, 'lr': 5e-5, 'micro': 4, 'accum': 8, 'most': 4096,
                     # a quarter of one pass over its ~199,000 practice turns (about 1,550 steps): it starts from Nyx's
                     # Phaethon, so it doesn't need the whole pass (that was about 40 hours on an H200 shared with Kepler)
                     'epochs': 0.25,
                     'questions': 1200, 'held': 300, 'hf_copy': True},
        'code': {'brain': 'Qwen/Qwen3.8-27B', 'learn': True, 'tasks': 'mbpp', 'attempts': 3, 'rank': 32, 'alpha': 64, 'lr': 5e-5,
                 'epochs': 1, 'most': 12288, 'accum': 16},
    },
}

# Aether-LTS: Aether 1.0 exactly as it was released, kept for a year. The same models and settings as Aether; its
# files are always the ones tagged aether-1.0 on Hugging Face (python3 tools/lts.py tags them), whatever Aether
# learns after. Nothing to train.
LINES['aether-lts'] = dict(LINES['aether'], name='Aether-LTS', when='with Aether 1.0', status='later', revision='aether-1.0',
                           lts={'of': 'aether', 'version': '1.0', 'support': '12 months from Aether 1.0\'s release',
                                'promise': 'the same files, so the same answers, for its whole term; only fixes to how it\'s served'},
                           gpu='nothing to train: Aether 1.0, kept as it is', price=0, hours='0')
LINES['aether-lts'].pop('builds_off')


# Lambda (December 2026): the redesign. Every model general in its field, and strong in it, and in its own workspace,
# where it writes down every step it takes (Helios shows them). Two stages, two pods (train_lambda/README.md):
#   1. the teacher (train_lambda/teacher.py): Kimi K3.1 Pro (2.8T, 104B active, near Opus) on 8 B300s for about 4
#      hours. It answers Phaethon's questions with Phaethon's written character, works Phaethon Code's practice
#      tasks and Euclid's 3D tasks in their own tools, and everyday jobs on a computer like the models' own
#      (computer/: files, a terminal, websites), and only what checks out is kept (tests pass; the model measures
#      right; the job's check passes). Then the pod stops: it costs $74.32 an hour.
#      (December 14: Dhruv chose to wait a day so Lambda learns to use its own computer, about $75 more of the
#      teacher, and the whole run's stop went from $450 to $525.)
#      (December 15: Dhruv added web search (Phaethon Research practises with a practice search engine; served with
#      Tavily) and three sub-models for each model (common/submodels.py), each practised by the teacher too: about
#      1.5 hours more of it, and the whole run's stop went from $525 to $675, about $615 planned.)
#   2. the students (train_lambda/students.py, the studio on one B300): Kepler, Hermes and Orion start from the
#      biggest models trained so far (the same sizes) and learn on; Phaethon, Phaethon Code and Euclid are LoRAs on
#      Qwen3.8-27B, learned from the teacher, all three served from one base. Phaethon has to pass the check against
#      Phaethon-Aether before it's saved.
# Max mode is Kimi K3.1 Pro itself, on its own endpoint (serve/llm, preset kimi-k3.1-pro), only while it answers.
K31_ARGS = ['--trust-remote-code', '--kv-cache-dtype', 'fp8', '--enable-prefix-caching', '--gpu-memory-utilization', '0.92',
            '--enable-auto-tool-choice', '--tool-call-parser', 'kimi_k3', '--reasoning-parser', 'kimi_k3']
LINES['lambda'] = {
    'name': 'Lambda', 'out': 'out-lambda', 'when': 'December 2026', 'status': 'training', 'icon': 'lambda',
    'builds_off': 'aegis', 'enterprise': True,
    'families': FAMILY + ['euclid'],
    'gpu': 'Kimi K3.1 Pro teaches on 8 B300s (about 5.5 hours), then one B300 (288 GB)',
    'price': 9.29, 'hours': '5.5 + 8-10', 'aim': [500, 615], 'most': 675,
    'teacher': {'model': 'moonshotai/Kimi-K3.1-Pro', 'name': 'kimi', 'gpus': 8, 'gpu': 'NVIDIA B300 SXM6 AC', 'cloud': 'SECURE',
                'price': 74.32, 'hours': 5.5, 'most': 445, 'image': 'vllm/vllm-openai:kimi-k3', 'disk': 2000, 'ctx': 65536,
                'args': K31_ARGS, 'threads': 96},
    'max': {'model': 'moonshotai/Kimi-K3.1-Pro', 'preset': 'kimi-k3.1-pro', 'gpus': 8, 'gpu': 'B300'},
    'hf': {'files': 'hyperion-lambda', 'phaethon': 'phaethon-lambda', 'code': 'phaethon-code-lambda', 'euclid': 'euclid-lambda'},
    'fields': {'kepler': 'math of every kind, checked by running it',
               'orion': 'logistics and management: routes, schedules, people, stock and projects, solved exactly and checked',
               'hermes': 'quick, deep and reliable tasks of any kind, with an instant mode and a think-first mode',
               'phaethon': 'a general chatbot with its own written character: warm, direct, honest about what it doesn\'t know',
               'code': 'an ultra-strong coder, trained on real projects with real tests',
               'euclid': 'makes 3D models in OpenSCAD: writes, renders, measures, checks and fixes them (new with Lambda)'},
    # each model works in its own workspace, and Helios shows every step it took there (its own view for each kind)
    'workspaces': {'kepler': 'notebook', 'hermes': 'app', 'orion': 'board', 'phaethon': 'whiteboard', 'code': 'editor',
                   'euclid': 'openscad'},
    # and each has its own computer (computer/): a private Linux home folder, a terminal, files and a browser. The
    # teacher does everyday jobs on one; Phaethon learns from all of them, Phaethon Code from the terminal ones.
    'computer': {'tasks': 800, 'research': 600, 'code': 240, 'attempts': 2, 'steps': 30},
    # Phaethon Writer's and Phaethon Tutor's practice (train_lambda/practice_chat.py): requests with exact checks
    'chat': {'writer': 500, 'tutor': 500, 'attempts': 2},
    # the sub-models (common/submodels.py): three for each model, each learned in the same training as its parent
    'submodels': True,
    'kepler': {'config': 'aegis', 'steps': 30000, 'batch': 256, 'lr': 1e-4, 'warmup': 1000, 'every': 3000, 'fast': True,
               'trader': {'hidden': 256, 'generations': 1200, 'pool': 1600, 'markets': 96, 'pairs': 64},
               'quant': {'assets': 48, 'window': 128, 'dim': 384, 'layers': 8, 'heads': 8, 'steps': 12000, 'batch': 128,
                         'lr': 1e-4, 'cost_bp': 5.0, 'every': 1000}},
    'hermes': {'hidden': [512, 512], 'generations': 700, 'pairs': 128, 'worlds': 96, 'sigma': 0.025, 'lr': 0.01, 'wide': WIDER,
               'wind': 1.5, 'skills': HERMES_NYX, 'gpu': True},
    'orion': {'routes': {'hidden': 128, 'generations': 500, 'pairs': 48, 'maps': 64, 'stops': 40},
              'crews': {'hidden': 128, 'generations': 300, 'pairs': 48, 'maps': 64, 'company': COMPANY_AEGIS},
              'solver': {'dim': 256, 'layers': 6, 'heads': 16, 'stops': [20, 50, 100], 'kinds': ['tsp', 'cvrp', 'deliveries'],
                         'steps': 12000, 'batch': 64, 'lr': 5e-5, 'every': 1000}},
    'phaethon': {'base': 'Qwen/Qwen3.8-27B', 'teacher': 'kimi', 'learner': '27b',
                 'data': {'money': 3000, 'tables': 3000, 'company': 4000, 'deliveries': 1000, 'home': 800, 'nights': 1200,
                          'missing': 800, 'think': 0.35, 'crews': 1500, 'charging': 600, 'buildings': 600, 'portfolios': 500},
                 'distill': 9000, 'rank': 64, 'alpha': 128, 'lr': 1e-4, 'epochs': 1, 'most': 8192, 'accum': 16,
                 'questions': 1200, 'held': 300, 'hf_copy': False, 'computer': ['web', 'files', 'terminal', 'research']},
    'code': {'brain': 'Qwen/Qwen3.8-27B', 'learn': True, 'teacher': 'kimi', 'tasks': 'mbpp', 'attempts': 2, 'rank': 32, 'alpha': 64,
             'lr': 1e-4, 'epochs': 2, 'most': 16384, 'accum': 16, 'computer': ['terminal', 'code']},
    'euclid': {'brain': 'Qwen/Qwen3.8-27B', 'teacher': 'kimi', 'tasks': 600, 'subs': 240, 'attempts': 2, 'steps': 24, 'rank': 32, 'alpha': 64,
               'lr': 1e-4, 'epochs': 2, 'most': 16384, 'accum': 16},
}

# What every Phaethon practises since nyx-retrained (December 2026): planning a whole night with Hermes (home_plan),
# saying what it assumed, and explaining what Hermes decided. Each line's Phaethon data has every one of these.
RETRAINED = ['home', 'nights', 'missing', 'money', 'tables', 'company', 'deliveries', 'crews', 'charging', 'buildings', 'portfolios']

# Lines that are planned but not set up to train yet. They aren't in LINES, so nothing (the studio, the API, Helios,
# the website's catalogue) can start or serve them, and they're trained only when Dhruv says go.
PLANNED = {
    'ano': {
        # the general line after Lambda, named for the new year: what Lambda learned, for everyone
        'name': 'Ano', 'when': 'after Lambda', 'status': 'later', 'builds_off': 'lambda',
        'needs': 'Dhruv\'s go-ahead (nothing trains before it)',
        'families': ['kepler', 'hermes', 'orion', 'phaethon', 'code', 'euclid'],
    },
}

# What each model is, for people: the studio's cards, the website's model pages, the API and Helios.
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
                 'does': 'The one you talk to: it thinks, and uses the others (and a calculator) as its tools, and in Helios your '
                       'MCP connectors too.'},
    'code': {'for': 'the coder', 'color': '#c3e88d',
             'does': 'A coding model with hands: it reads your project, edits it and runs your tests until they pass.'},
    'euclid': {'for': '3D models', 'color': '#169c8f',
               'does': 'Makes 3D models in its own OpenSCAD workspace: writes the model, renders it, measures it, checks it and '
                       'fixes it until it\'s right.'},
}

SIZES = {
    'primal': {'kepler': '14.3M (and a 656-weight trader)', 'hermes': '5 skills, about 5,000 weights each',
                 'orion': 'routes and crews, about 1,000 weights each', 'phaethon': '1.7B (Qwen3, LoRA)', 'code': '27B (Qwen3.8, not trained)'},
    'nyx': {'kepler': '59M (and a 2,000-weight trader)', 'hermes': '7 skills, about 20,000 weights each',
            'orion': 'routes and crews, about 3,000 weights each', 'phaethon': '8B (Qwen3, LoRA rank 64)',
            'code': '27B (Qwen3.8, LoRA on its own fixes)'},
    'aegis': {'kepler': '160M, a 16M-weight quant across 48 markets, and a 66,000-weight trader',
              'hermes': '7 skills, about 270,000 weights each', 'orion': 'a 5M-weight route solver, and routes and crews',
              'phaethon': '2.8T (the full Kimi K3, 104B active)', 'code': '2.8T (the same Kimi K3, as a coder)'},
    'aether': {'kepler': '59M (Nyx\'s, trained on), and a 2,000-weight trader', 'hermes': '7 skills, about 20,000 weights each',
               'orion': 'routes and crews, about 3,000 weights each', 'phaethon': '8B (Qwen3, LoRA rank 64, from Nyx\'s)',
               'code': '27B (Qwen3.8, LoRA from Nyx\'s, on more of its own fixes)'},
}
SIZES['aether-lts'] = SIZES['aether']
SIZES['lambda'] = {'kepler': '160M, a 16M-weight quant across 48 markets, and a 66,000-weight trader',
                   'hermes': '7 skills, about 270,000 weights each', 'orion': 'a 5M-weight route solver, and routes and crews',
                   'phaethon': '27B (Qwen3.8, LoRA rank 64, taught by Kimi K3.1 Pro), and Max mode: Kimi K3.1 Pro itself (2.8T)',
                   'code': '27B (Qwen3.8, LoRA on Kimi K3.1 Pro\'s fixes that passed), and Max mode',
                   'euclid': '27B (Qwen3.8, LoRA on Kimi K3.1 Pro\'s models that checked out), and Max mode'}


# What each line adds, model by model (the website's model pages and Helios show it). Everyone gets the same models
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
              'code': ['The same full Kimi K3, as a coder: reads your project, edits it and runs your tests',
                       'Keeps practising, and a better version waits for your approval']},
    'aether': {'kepler': ['Starts from everything Kepler-Nyx learned, and learns two-thirds as long again',
                          'Its trader practises on 64 markets at once (Nyx: 48)'],
               'hermes': ['Starts from Hermes-Nyx\'s pilots, then flies 4,000 worlds at once on the GPU',
                          'Learned on the widest worlds yet: every climate, buildings up to an office block, a stormy landing'],
               'orion': ['Starts from Orion-Nyx, then learns on company days of up to 40 people and 250 jobs',
                         'Routes of up to 30 stops'],
               'phaethon': ['Starts from what Phaethon-Nyx learned, then learns on half as many questions again',
                            'More company-sized questions, and longer answers'],
               'code': ['Starts from what Phaethon-Code-Nyx learned', 'Three tries at each of 974 tasks, and learns from the new fixes that passed']},
}
NEW['aether-lts'] = {j: ['Aether 1.0, kept exactly as it is for a year: the same answers tomorrow as today'] for j in FAMILY}
NEW['lambda'] = {
    'kepler': ['The biggest Kepler yet (160M), learned on further', 'A notebook: every step a cell of code and what it printed'],
    'hermes': ['Pilots four times wider than Aether\'s, flown on thousands of worlds at once', 'An instant mode and a think-first mode',
               'Its own app: every decision, why it made it, and what happened next'],
    'orion': ['A route solver that looks at every stop at once, up to 100 stops', 'Every plan checked before you see it',
              'A planning board: the routes, the schedule and the people, as it builds the plan'],
    'phaethon': ['27B, taught by Kimi K3.1 Pro (2.8T), with its own written character: warm, direct, honest about what it doesn\'t know',
                 'Max mode: Kimi K3.1 Pro itself, for the biggest questions', 'A whiteboard: what it\'s working through, and which model it asked for what'],
    'code': ['Learned from Kimi K3.1 Pro\'s fixes that passed the tests', 'Max mode for the hardest jobs',
             'An editor, like VS Code: every file it changed and every test it ran'],
    'euclid': ['New: makes 3D models in OpenSCAD, and checks them by measuring them', 'Learned from Kimi K3.1 Pro\'s models that checked out',
               'Its OpenSCAD workspace: every version, every render, every measurement'],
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
    """kepler-nyx, phaethon-code-primal: the id the API and Helios use."""
    return name(job, line).lower()


def families(line=None):
    """The models a line has: the five, and Euclid from Lambda on."""
    return list(LINES[line or current()].get('families', FAMILY))


def public():
    """The lines anyone may see (Aegis is hidden)."""
    return [lid for lid, L in LINES.items() if not L.get('hidden')]


def latest():
    """The newest public line that's trained: what the API answers with when a request doesn't say (Nyx, now)."""
    return [lid for lid in public() if LINES[lid].get('status') == 'trained'][-1]


def catalogue(hidden=False):
    """Every line and every model in it, for the website, the API and Helios. Hidden lines (Aegis) only with
    hidden=True: the API answers for them only through the Aegis gateway."""
    out_ = {'lines': [], 'models': []}
    for lid, L in LINES.items():
        if L.get('hidden') and not hidden:
            continue
        extra = {k: L[k] for k in ('builds_off', 'lts', 'version', 'enterprise', 'workspaces') if k in L}
        if not hidden and LINES.get(extra.get('builds_off'), {}).get('hidden'):
            extra.pop('builds_off')                   # (a public line never names a hidden one)
        out_['lines'].append(dict({'id': lid, 'name': L['name'], 'when': L['when'], 'status': L.get('status', 'later'), 'gpu': L['gpu'],
                                   'hf': L['hf']}, **extra))
        subs = {}
        if L.get('submodels'):
            from common import submodels             # (its three sub-models a model: names and what they're for, nothing to link)
            subs = submodels.catalogue()
        for job in families(lid):
            m = dict({'id': model_id(job, lid), 'name': name(job, lid), 'family': job, 'line': lid,
                      'size': SIZES[lid][job], 'new': NEW[lid][job]}, **ABOUT[job])
            if subs.get(job):
                m['submodels'] = subs[job]
            out_['models'].append(m)
    return out_


if __name__ == '__main__':
    json.dump(catalogue(hidden='--hidden' in sys.argv), sys.stdout, indent=1)
    sys.stdout.write('\n')
