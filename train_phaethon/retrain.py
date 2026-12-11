"""Retrain a line's Phaethon: fresh practice, starting from what it learned before, then saved under a tag.

    HYPERION_LINE=nyx python3 train_phaethon/retrain.py            # Phaethon-Nyx, tagged nyx-retrained
    HYPERION_LINE=nyx python3 train_phaethon/retrain.py --fresh    # forget what's done and start again

What nyx-retrained changes (December 2026): asked about a whole night of a home's heating, Phaethon-Nyx flies the
night with Hermes (the new home_plan tool) instead of asking about one moment; when it isn't told the house's
numbers, it uses ordinary ones and says plainly what it assumed; and it explains what Hermes decided and why,
instead of just "Hermes says: off".

Needs a GPU (one H200: about 3 hours in all) and a Hugging Face token that can write (HF_TOKEN). The steps, each
remembered in out-<line>/phaethon-retrained/.done-STEP so a stop carries on where it got to:

  start      what it starts from: the line's saved Phaethon LoRA, and the line's trained Hermes, Orion and Kepler
             files for the tools (from Hugging Face)
  practice   make_data.py with the line's retrain counts, the tools using those trained files
  everyday   distill.py: the line's own Phaethon answers everyday questions, so it keeps what it already knows
  learning   sft.py, carrying on from the saved LoRA with a short, gentle schedule
  export     phaethon.hyp.npz for Hyperion, and the Hugging Face copy for vLLM
  check      the same questions to the old and the new: does the new one call the right tools, and say what it
             assumed? If it doesn't, it stops here and nothing on Hugging Face changes.
  save       tags what's on Hugging Face now as <line>-before-retrain (once, so you can always go back), uploads
             the new one, and tags it (nyx-retrained). RunPod's endpoint serves it from its next start.
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import buildoff, lines  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HF_USER = os.environ.get('HF_USER', 'dpateldev7')
STEPS = ['start', 'practice', 'everyday', 'learning', 'export', 'check', 'save']

# (what's asked, the tool it should call first, and whether its answer should say what it assumed)
CHECKS = [
    ('Keep a house warm through a winter night as cheaply as it can.', 'home_plan', True),
    ('Plan the heating from 22:00 to 7:00: it\'s 18°C inside and -4°C out; power is $0.14/kWh.', 'home_plan', False),
    ('It\'s 18°C inside and -5°C out, nobody\'s home for another 30 minutes. What should the heat pump do? '
     '(It\'s 21:00, power is $0.12/kWh.)', 'home_decision', False),
    ('Dinner was $184.50 plus an 18% tip, split five ways. How much each?', 'calc', False),
    ('My car is at 20% and needs 80% by 7:00. I plug it in at 18:30. When should it charge?', 'charge_plan', False),
]


def marker(out, step):
    return os.path.join(out, '.done-' + step)


def run(cmd, env=None):
    """Run one of the other scripts, showing what it says. Its exit code."""
    print('== %s' % ' '.join(cmd[1:]), flush=True)
    tail = collections.deque(maxlen=10)
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors='replace',
                         env=dict(os.environ, **(env or {})))
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if line.strip():
            tail.append(line.rstrip())
    return p.wait()


def models_in(top):
    """The trained files the tools use (the same names serve/handler.py looks for), from a line's folder."""
    have = {'home': 'hermes/hermes-home.npz', 'routes': 'orion/orion.npz', 'crew': 'orion/crew.npz', 'ev': 'hermes/hermes-ev.npz',
            'building': 'hermes/hermes-building.npz', 'trader': 'kepler/trader-base.npz'}
    return {k: os.path.join(top, rel) for k, rel in have.items() if os.path.exists(os.path.join(top, rel))}


def ask(model, tok, messages, tools, most=400):
    """One of Phaethon's turns, greedy: (what it said, the tools it called)."""
    import torch
    from phaethon.chat import parse, render
    ids = tok(render(messages, tools, think=False), return_tensors='pt', add_special_tokens=False).to(model.device)
    with torch.no_grad():
        got = model.generate(**ids, max_new_tokens=most, do_sample=False)
    text = tok.decode(got[0][ids['input_ids'].shape[1]:], skip_special_tokens=False).split('<|im_end|>')[0]
    _, said, calls, _ = parse(text)
    return said, calls


def verdict(report, match_old=False):
    """Does the new one pass? It has to plan the nights, decide the moment and still do the sums (the first four),
    with at most one slip in all. With match_old (a new line's Phaethon against the line before), it also has to do
    at least as well as the old one."""
    after = sum(r['ok'] for r in report['after'])
    before = sum(r['ok'] for r in report.get('before') or [])
    must = all(r['ok'] for r in report['after'][:4])
    return must and after >= len(report['after']) - 1 and (not match_old or after >= before)


def check(old, new, start, out, match_old=False):
    """The same questions to the old Phaethon and the new one. Writes check.json; True if the new one passes."""
    import torch
    from common.paths import repo
    repo('phaethon')
    from phaethon.agent import SYSTEM
    from phaethon.tools import Tools
    from train_phaethon.qwen_torch import load
    report = {}
    with tempfile.TemporaryDirectory() as t:
        tools = Tools(t, models_in(start))
        specs = tools.specs()
        for name, where in (('before', old), ('after', new)):
            model, tok = load(where, torch.bfloat16, 'cuda' if torch.cuda.is_available() else 'cpu')
            model.eval()
            rows = []
            for q, want, assumes in CHECKS:
                msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': q}]
                said, calls = ask(model, tok, msgs, specs)
                row = {'question': q, 'wanted': want, 'called': [c['name'] for c in calls], 'said': said}
                if calls:                                     # its answer, once the tool has answered
                    c = calls[0]
                    answer = tools.run(c['name'], c.get('arguments') or {})
                    msgs += [{'role': 'assistant', 'content': said, 'tool_calls': [c]}, {'role': 'tool', 'content': answer}]
                    row['tool'] = answer
                    row['answer'], _ = ask(model, tok, msgs, specs, most=700)
                row['ok'] = bool(calls) and calls[0]['name'] == want and (not assumes or 'assum' in (row.get('answer') or '').lower())
                rows.append(row)
                print('%-6s  %-14s %-16s %s  %s' % (name, want, ','.join(row['called']) or '(no tool)', 'ok ' if row['ok'] else 'NO ', q[:60]), flush=True)
            report[name] = rows
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    passed = sum(r['ok'] for r in report['after'])
    report['passed'] = '%d of %d (before: %d)' % (passed, len(CHECKS), sum(r['ok'] for r in report['before']))
    with open(os.path.join(out, 'check.json'), 'w') as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print('The new one: %s.' % report['passed'], flush=True)
    night = report['after'][0]
    if night.get('answer'):
        print('\nAsked "%s", the new one says:\n%s\n' % (night['question'], night['answer']), flush=True)
    return verdict(report, match_old)


def save(line, tag, out, api=None):
    """Tag what's there now (once), upload the new Phaethon, and tag it. Returns what happened, a line each."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    hf = lines.LINES[line]['hf']
    said = []
    before = '%s-before-retrain' % line
    repos = ['%s/%s' % (HF_USER, hf['phaethon']), '%s/%s' % (HF_USER, hf['files'])]
    for rid in repos:
        if before not in [t.name for t in api.list_repo_refs(rid).tags]:
            api.create_tag(rid, tag=before, tag_message='%s before it was retrained' % lines.name('phaethon', line))
            said.append('%s: tagged what was there as %s' % (rid, before))
    api.upload_folder(repo_id=repos[0], folder_path=os.path.join(out, 'hf'), commit_message='%s, retrained (%s)' % (lines.name('phaethon', line), tag))
    for name in ('phaethon.hyp.npz', 'tokenizer.json', 'lora.pt', 'check.json'):
        p = os.path.join(out, name)
        if os.path.exists(p):
            api.upload_file(path_or_fileobj=p, path_in_repo='phaethon/' + name, repo_id=repos[1],
                            commit_message='%s, retrained (%s): %s' % (lines.name('phaethon', line), tag, name))
    for rid in repos:
        if tag in [t.name for t in api.list_repo_refs(rid).tags]:
            said.append('%s: already tagged %s, left as it is (a tag is never moved)' % (rid, tag))
        else:
            api.create_tag(rid, tag=tag, tag_message='%s, retrained' % lines.name('phaethon', line))
            said.append('%s: uploaded and tagged %s' % (rid, tag))
    return said


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('--no-save', action='store_true', help='stop after the check (nothing on Hugging Face changes)')
    a = ap.parse_args(argv)
    line = lines.current()
    P = lines.settings('phaethon')
    R = P.get('retrain')
    if not R:
        raise SystemExit('%s has no retrain settings (common/lines.py).' % lines.LINES[line]['name'])
    os.environ['HYPERION_FROM'] = line                 # it builds off its own saved files (buildoff: an update)
    out = lines.out('phaethon') + '-retrained'
    start = buildoff.start_dir()
    os.makedirs(out, exist_ok=True)
    if a.fresh:
        for s in STEPS:
            if os.path.exists(marker(out, s)):
                os.remove(marker(out, s))
    hf_phaethon = '%s/%s' % (HF_USER, lines.LINES[line]['hf']['phaethon'])
    py = sys.executable
    for step in STEPS:
        if os.path.exists(marker(out, step)):
            print('== %s: done already' % step, flush=True)
            continue
        if step == 'save' and a.no_save:
            print('== save: left out (--no-save). Nothing on Hugging Face changed.', flush=True)
            return 0
        print('\n== %s' % step, flush=True)
        if step == 'start':
            for job in ('phaethon', 'hermes', 'orion', 'kepler'):
                buildoff.ensure(job)
            if not os.path.exists(os.path.join(start, 'phaethon', 'lora.pt')):
                print('Couldn\'t get %s\'s saved LoRA (phaethon/lora.pt in %s/%s). Is HF_TOKEN set?' % (
                    lines.name('phaethon'), HF_USER, lines.LINES[line]['hf']['files']), flush=True)
                return 1
            print('The tools will use: %s' % (', '.join(sorted(models_in(start))) or 'nothing trained (their ordinary rules)'), flush=True)
            code = 0
        elif step == 'practice':
            D = R['data']
            cmd = [py, '-u', os.path.join(HERE, 'make_data.py'), '--out', os.path.join(out, 'data'), '--models', start]
            for k, v in D.items():
                cmd += ['--' + k, str(v)]
            code = run(cmd)
        elif step == 'everyday':
            code = run([py, '-u', os.path.join(HERE, 'distill.py'), '--teacher', '', '--base', hf_phaethon, '--count', str(R['distill']),
                        '--out', os.path.join(out, 'data', 'general.jsonl')])
        elif step == 'learning':
            code = run([py, '-u', os.path.join(HERE, 'sft.py'), '--base', P['base'], '--data', os.path.join(out, 'data'), '--out', out,
                        '--epochs', str(R['epochs']), '--lr', str(R['lr']), '--resume'])
        elif step == 'export':
            code = run([py, '-u', os.path.join(HERE, 'export.py'), '--out', out, '--hf'])
        elif step == 'check':
            code = 0 if check(hf_phaethon, os.path.join(out, 'hf'), start, out) else 1
            if code:
                print('The new %s didn\'t pass the check (out: %s/check.json). Nothing on Hugging Face changed.' % (lines.name('phaethon'), out), flush=True)
        else:
            for ln in save(line, R['tag'], out):
                print(ln, flush=True)
            code = 0
        if code:
            print('== %s stopped (exit %d). Run this again to carry on.' % (step, code), flush=True)
            return code
        open(marker(out, step), 'w').close()
    print('\n== %s is retrained and saved as %s.' % (lines.name('phaethon'), R['tag']), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
