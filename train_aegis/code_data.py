"""Phaethon-Code-Aegis's practice data for ms-swift: the coding attempts that passed their tests (practice.jsonl, from
train_code/practice.py with GLM-5.3 as the brain), added to the tool conversations (phaethon_data.py --swift).

    python3 train_aegis/code_data.py --practice out-aegis/code/practice.jsonl --into out-aegis/code/data/train-swift.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_aegis.phaethon_data import SYSTEM, call, check, swift  # noqa: E402


def to_openai(conv):
    """practice.jsonl's messages (arguments as objects) -> OpenAI's (arguments as JSON text, every call with an id)."""
    out, k, last = [], 0, []
    for m in conv['messages']:
        m = dict(m)
        if m.get('tool_calls'):
            calls = []
            for c in m['tool_calls']:
                f = c.get('function', c)
                k += 1
                calls.append(call(k, f['name'], f['arguments'] if isinstance(f['arguments'], dict) else json.loads(f['arguments'])))
            m['tool_calls'], last = calls, [x['id'] for x in calls]
        elif m['role'] == 'tool':
            m['tool_call_id'] = last.pop(0) if last else 'call_%d' % k
        out.append(m)
    if not out or out[0]['role'] != 'system':
        out.insert(0, {'role': 'system', 'content': SYSTEM})
    return {'tools': conv['tools'], 'messages': out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--practice', required=True)
    ap.add_argument('--into', required=True, help='the ms-swift file to add them to')
    a = ap.parse_args(argv)
    good = bad = 0
    with open(a.practice, encoding='utf-8') as fh, open(a.into, 'a', encoding='utf-8') as out:
        for ln in fh:
            conv = to_openai(json.loads(ln))
            if check(conv):
                bad += 1
                continue
            out.write(json.dumps(swift(conv), ensure_ascii=False) + '\n')
            good += 1
    print('added %d passed fixes to %s (%d skipped as broken)' % (good, a.into, bad))
    return 0


if __name__ == '__main__':
    sys.exit(main())
