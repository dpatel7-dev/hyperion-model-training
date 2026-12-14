"""Phaethon-Lambda's check before it's saved: the retrain's questions (train_phaethon/retrain.py CHECKS) to
Phaethon-Aether (the line before, as it is on Hugging Face) and to the new one, each served by vLLM on this pod the
way RunPod serves it. The new one has to call the right tools, say what it assumed, and do at least as well as
Phaethon-Aether (retrain.verdict with match_old). If it doesn't, nothing is saved: its LoRA stays on the pod.

    HYPERION_LINE=lambda python3 train_lambda/check.py out-lambda/phaethon      # writes check.json; exit 0 if it passes
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import buildoff, lines  # noqa: E402
from common.paths import repo  # noqa: E402
from tools import teacher as T  # noqa: E402
from train_lambda.character import with_character  # noqa: E402
from train_phaethon import retrain  # noqa: E402

USER = os.environ.get('HF_USER', 'dpateldev7')
NEW_PORT, OLD_PORT = 8040, 8041


def wait_up(url, wait=3600, proc=None):
    end = time.time() + wait
    while time.time() < end:
        if T.up(url):
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(10)
    return False


def chat(url, model, messages, tools, most=700):
    """One turn: (what it said, [{'name', 'arguments'}])."""
    body = {'model': model, 'messages': messages, 'tools': tools, 'tool_choice': 'auto', 'max_tokens': most, 'temperature': 0,
            'chat_template_kwargs': {'enable_thinking': False}}
    req = urllib.request.Request(url + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as r:
        m = json.load(r)['choices'][0]['message']
    calls = []
    for c in m.get('tool_calls') or []:
        f = c.get('function', {})
        try:
            args = json.loads(f.get('arguments') or '{}') if isinstance(f.get('arguments'), str) else (f.get('arguments') or {})
        except ValueError:
            args = {}
        calls.append({'name': f.get('name'), 'arguments': args})
    return (m.get('content') or '').strip(), calls


def ask_all(url, model, system, tools_obj, specs):
    rows = []
    for q, want, assumes in retrain.CHECKS:
        msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': q}]
        said, calls = chat(url, model, msgs, specs)
        row = {'question': q, 'wanted': want, 'called': [c['name'] for c in calls], 'said': said}
        if calls:
            c = calls[0]
            answer = tools_obj.run(c['name'], c.get('arguments') or {})
            msgs += [{'role': 'assistant', 'content': said, 'tool_calls': [{'id': 'c1', 'type': 'function',
                                                                            'function': {'name': c['name'], 'arguments': json.dumps(c['arguments'])}}]},
                     {'role': 'tool', 'tool_call_id': 'c1', 'content': answer}]
            row['tool'] = answer
            row['answer'], _ = chat(url, model, msgs, specs, most=900)
        row['ok'] = bool(calls) and calls[0]['name'] == want and (not assumes or 'assum' in (row.get('answer') or '').lower())
        rows.append(row)
        print('%-14s %-16s %s  %s' % (want, ','.join(row['called']) or '(no tool)', 'ok ' if row['ok'] else 'NO ', q[:60]), flush=True)
    return rows


def main(out):
    repo('phaethon')
    from phaethon.agent import SYSTEM
    from phaethon.tools import Tools
    lora = os.path.abspath(os.path.join(out, 'lora'))
    folder = T.code_folder()
    venv = os.environ.get('VENV', '/workspace/vllm-env')
    base = lines.settings('phaethon')['base']
    procs = []
    try:
        # the new one: the 27B with its LoRA, the way the Lambda endpoint serves it (serve.sh calls it phaethon-code)
        env = dict(os.environ, MODEL=base, LORA=lora, PORT=str(NEW_PORT), UTIL='0.45', LEN='16384')
        if subprocess.call(['bash', os.path.join(folder, 'serve.sh')], env=env, cwd=folder) != 0:
            raise SystemExit('Phaethon-Lambda couldn\'t be served for its check (see %s/logs/brain.log)' % folder)
        # the line before: Phaethon-Aether, from Hugging Face
        old = '%s/%s' % (USER, lines.LINES['aether']['hf']['phaethon'])
        log = open(os.path.join(HERE, 'logs', 'check-old.log'), 'a')
        p = subprocess.Popen([os.path.join(venv, 'bin', 'vllm'), 'serve', old, '--host', '127.0.0.1', '--port', str(OLD_PORT),
                              '--gpu-memory-utilization', '0.25', '--max-model-len', '16384', '--served-model-name', 'before',
                              '--enable-auto-tool-choice', '--tool-call-parser', 'hermes', '--reasoning-parser', 'qwen3'],
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        procs.append(p)
        new_url, old_url = 'http://127.0.0.1:%d/v1' % NEW_PORT, 'http://127.0.0.1:%d/v1' % OLD_PORT
        if not wait_up(old_url, proc=p):
            raise SystemExit('Phaethon-Aether couldn\'t be served for the check (see logs/check-old.log)')
        report = {}
        with tempfile.TemporaryDirectory() as t:
            tools_obj = Tools(t, retrain.models_in(buildoff.start_dir()))
            specs = tools_obj.specs()
            report['before'] = ask_all(old_url, 'before', SYSTEM, tools_obj, specs)
            report['after'] = ask_all(new_url, 'phaethon-code', with_character(SYSTEM), tools_obj, specs)
        passed = sum(r['ok'] for r in report['after'])
        report['passed'] = '%d of %d (Phaethon-Aether: %d)' % (passed, len(retrain.CHECKS), sum(r['ok'] for r in report['before']))
        report['ok'] = retrain.verdict(report, match_old=True)
        with open(os.path.join(out, 'check.json'), 'w') as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
        print('Phaethon-Lambda: %s -> %s' % (report['passed'], 'passes' if report['ok'] else 'doesn\'t pass'), flush=True)
        return 0 if report['ok'] else 1
    finally:
        subprocess.call(['bash', os.path.join(folder, 'serve.sh'), 'stop'], cwd=folder)
        for p in procs:
            try:
                os.killpg(p.pid, 15)
            except OSError:
                pass


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else lines.out('phaethon')))
