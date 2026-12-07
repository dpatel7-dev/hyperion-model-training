"""Everyday questions, answered by the base model itself: mixed into Phaethon's training so that, while it learns
its tools, it keeps everything it already knew (self-distillation).

    python3 train_phaethon/distill.py                  # 6,000 answers: ~30 min on one A100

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
from common.status import PHAETHON_STAGES, Status  # noqa: E402

repo('phaethon')
from phaethon.agent import SYSTEM  # noqa: E402
from phaethon.chat import parse, render  # noqa: E402
from phaethon.tools import CALC, LOOK  # noqa: E402
from train_phaethon.qwen_torch import load  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default='Qwen/Qwen3-1.7B')
    ap.add_argument('--count', type=int, default=6000)
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--most', type=int, default=512, help='most new tokens an answer can have')
    ap.add_argument('--out', default='out/phaethon/data/general.jsonl')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    from datasets import load_dataset
    rows = [g for g in load_dataset('databricks/databricks-dolly-15k', split='train')
            if len(g['instruction']) + len(g.get('context') or '') < 3000]
    r = random.Random(args.seed)
    r.shuffle(rows)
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


if __name__ == '__main__':
    main()
