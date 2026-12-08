"""Everyday questions, answered by the base model itself (Primal) or by a far bigger teacher (Nyx: Phaethon
Code's brain, Qwen3.8-27B): mixed into Phaethon's training so that, while it learns its tools, it keeps (Primal)
or gains (Nyx) everything else it knows.

    python3 train_phaethon/distill.py                  # 6,000 answers: ~30 min on one A100
    python3 train_phaethon/distill.py --teacher brain  # (Nyx) the teacher answers: ~40 min for 12,000 on an H200

The questions are Dolly-15k's (databricks/databricks-dolly-15k, CC BY-SA 3.0); the answers are Qwen3's own,
written with Phaethon's system message and tools in front of it, exactly as Phaethon will see them.
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common import lines  # noqa: E402
from common.status import PHAETHON_STAGES, Status  # noqa: E402

repo('phaethon')
from phaethon.agent import SYSTEM  # noqa: E402
from phaethon.chat import parse, render  # noqa: E402
from phaethon.tools import CALC, LOOK  # noqa: E402
from train_phaethon.qwen_torch import load  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P = lines.settings('phaethon')
    ap.add_argument('--base', default=P['base'])
    ap.add_argument('--teacher', default=P['teacher'], help='"brain" (Phaethon Code\'s brain, started here for a while), '
                    'or the address of an OpenAI-style server; none: the base answers itself')
    ap.add_argument('--threads', type=int, default=32, help='questions sent to the teacher at once')
    ap.add_argument('--count', type=int, default=P['distill'])
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--most', type=int, default=512, help='most new tokens an answer can have')
    ap.add_argument('--out', default=os.path.join(lines.out('phaethon'), 'data', 'general.jsonl'))
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    from datasets import load_dataset
    rows = [g for g in load_dataset('databricks/databricks-dolly-15k', split='train')
            if len(g['instruction']) + len(g.get('context') or '') < 3000]
    r = random.Random(args.seed)
    r.shuffle(rows)
    if args.teacher:
        return taught(args, rows)
    model, tok = load(args.base)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = '<|endoftext|>'
    tools = [LOOK, CALC]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    kept, t0 = 0, time.time()
    status = Status('phaethon', PHAETHON_STAGES)
    status.stage('everyday answers', total=args.count, unit='answers')
    with open(args.out, 'w', encoding='utf-8') as f:
        for at in range(0, len(rows), args.batch):
            if kept >= args.count:
                break
            group = rows[at:at + args.batch]
            convs = [[{'role': 'system', 'content': SYSTEM},
                      {'role': 'user', 'content': g['instruction'] + ('\n\n' + g['context'] if g.get('context') else '')}] for g in group]
            prompts = [render(c, tools) for c in convs]
            enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.most, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                     pad_token_id=tok.pad_token_id, eos_token_id=[tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id])
            for c, ids in zip(convs, gen[:, enc['input_ids'].shape[1]:]):
                text = tok.decode(ids, skip_special_tokens=False)
                if '<|im_end|>' not in text:
                    continue                                       # ran out of room: not a whole answer
                text = text.split('<|im_end|>')[0]
                reasoning, said, calls, bad = parse(text)
                if calls or bad or not said.strip():
                    continue                                       # only plain answers here
                c.append({'role': 'assistant', 'content': said})
                f.write(json.dumps({'kind': 'general', 'think': False, 'tools': tools, 'messages': c}, ensure_ascii=False) + '\n')
                kept += 1
            print('%d answers (%.0f min)' % (kept, (time.time() - t0) / 60), flush=True)
            status.update(step=min(kept, args.count), note='Qwen3 answering everyday questions itself')
    print('wrote %s' % args.out)
    status.stage_done()


def taught(args, rows):
    """The teacher answers, many questions at once; Phaethon will learn to answer the same way, with its own
    system message and tools in front of it (the teacher sees the same system message)."""
    import concurrent.futures as cf
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tools.teacher import Teacher
    tools = [LOOK, CALC]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    status = Status('phaethon', PHAETHON_STAGES)
    status.stage('everyday answers', total=args.count, unit='answers')
    kept, t0 = 0, time.time()

    def one(g):
        conv = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': g['instruction'] + ('\n\n' + g['context'] if g.get('context') else '')}]
        try:
            text, finished = teacher.answer(conv, most=args.most)
        except Exception as e:                                  # (one question the teacher choked on: skip it)
            print('  skipped one: %s' % str(e)[:100], flush=True)
            return None
        if not finished or not text:
            return None
        reasoning, said, calls, bad = parse(text)
        if calls or bad or not said.strip() or '<tool_call>' in said:
            return None                                         # only plain answers here
        return conv + [{'role': 'assistant', 'content': said}]

    with Teacher() as teacher, open(args.out, 'w', encoding='utf-8') as f, cf.ThreadPoolExecutor(args.threads) as pool:
        for at in range(0, len(rows), args.threads * 8):
            if kept >= args.count:
                break
            for c in pool.map(one, rows[at:at + args.threads * 8]):
                if c and kept < args.count:
                    f.write(json.dumps({'kind': 'general', 'think': False, 'tools': tools, 'messages': c, 'teacher': teacher.model},
                                       ensure_ascii=False) + '\n')
                    kept += 1
            f.flush()
            print('%d answers from %s (%.0f min)' % (kept, teacher.model, (time.time() - t0) / 60), flush=True)
            status.update(step=min(kept, args.count), note='the teacher (%s) answering everyday questions' % teacher.model.split('/')[-1])
    print('wrote %s' % args.out)
    status.stage_done()


if __name__ == '__main__':
    main()
