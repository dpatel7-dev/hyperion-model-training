"""Teach Phaethon its tools: LoRA fine-tuning of Qwen3 on the practice conversations, with Hyperion's int8 maths in
every forward pass, so what it learns is what it'll do in int8.

    python3 train_phaethon/sft.py                              # Qwen/Qwen3-1.7B: ~2.5-3 h on one A100 80 GB
    python3 train_phaethon/sft.py --base Qwen/Qwen3-4B         # the bigger one: ~6-7 h
    python3 train_phaethon/sft.py --resume                     # carry on after a stop

It reads out/phaethon/data/tools.jsonl (make_data.py) and out/phaethon/data/general.jsonl (distill.py), learns
from every one of Phaethon's turns (only from what Phaethon writes, never from the questions or the tools'
answers), and saves the LoRA to out/phaethon/lora.pt as it goes.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common import buildoff, lines  # noqa: E402
from common.status import PHAETHON_STAGES, Status  # noqa: E402

repo('phaethon')
from phaethon.chat import training_pairs  # noqa: E402
from common.hyperion_quant import q_cols, q_rows  # noqa: E402
from train_phaethon.qwen_torch import add_lora, load, lora_state, load_lora, snap_embeddings  # noqa: E402


def examples(paths, tok, most):
    """(input ids, labels) for every turn of every conversation; labels are -100 except Phaethon's own words."""
    out, skipped = [], 0
    for path in paths:
        if not os.path.exists(path):
            print('(no %s: skipping it)' % path)
            continue
        for line in open(path, encoding='utf-8'):
            d = json.loads(line)
            for prompt, target in training_pairs(d['messages'], d.get('tools'), d.get('think', False)):
                p = tok(prompt, add_special_tokens=False)['input_ids']
                t = tok(target, add_special_tokens=False)['input_ids']
                if len(p) + len(t) > most:
                    skipped += 1
                    continue
                out.append((p + t, [-100] * len(p) + t))
    print('%d turns to learn from (%d too long, left out)' % (len(out), skipped))
    return out


def batches(data, size, rng):
    """Micro-batches of similar lengths (less padding), in a random order."""
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    rng.shuffle(groups)
    return groups


def collate(data, idx, pad):
    T = max(len(data[i][0]) for i in idx)
    x = torch.full((len(idx), T), pad, dtype=torch.long)
    y = torch.full((len(idx), T), -100, dtype=torch.long)
    m = torch.zeros((len(idx), T), dtype=torch.long)
    for j, i in enumerate(idx):
        ids, lab = data[i]
        x[j, :len(ids)] = torch.tensor(ids)
        y[j, :len(lab)] = torch.tensor(lab)
        m[j, :len(ids)] = 1
    return x, y, m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P = lines.settings('phaethon')
    ap.add_argument('--base', default=P['base'])
    ap.add_argument('--data', default=os.path.join(lines.out('phaethon'), 'data'))
    ap.add_argument('--out', default=lines.out('phaethon'))
    ap.add_argument('--rank', type=int, default=P['rank'])
    ap.add_argument('--alpha', type=int, default=P['alpha'])
    ap.add_argument('--lr', type=float, default=P['lr'])
    ap.add_argument('--epochs', type=float, default=P.get('epochs', 1.0), help='passes over the practice (0.4: the first 40%%)')
    ap.add_argument('--micro', type=int, default=P['micro'])
    ap.add_argument('--accum', type=int, default=P['accum'])
    ap.add_argument('--most', type=int, default=P['most'], help='most tokens in one example')
    ap.add_argument('--every', type=int, default=50)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    model, tok = load(args.base, torch.bfloat16 if dev == 'cuda' else torch.float32, dev)
    snap_embeddings(model)
    path = os.path.join(args.out, 'lora.pt')
    state = torch.load(path) if args.resume and os.path.exists(path) else None
    init = None if state else buildoff.start_file('phaethon', 'lora.pt')
    was = torch.load(init, map_location='cpu') if init else None
    if was and next(iter(was['lora'].values()))['A'].shape[0] == args.rank:
        loras = load_lora(model, was['lora'])
        buildoff.say('phaethon', 'starts from what the earlier line\'s Phaethon learned')
    else:
        loras = load_lora(model, state['lora']) if state else add_lora(model, args.rank, args.alpha)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.enable_input_require_grads()
    params = [p for m in loras.values() for p in (m.A, m.B)]
    print('%s with LoRA rank %d: %.1f million weights learn (of %.2f billion)' % (
        args.base, args.rank, sum(p.numel() for p in params) / 1e6, sum(p.numel() for p in model.parameters()) / 1e9), flush=True)
    data = examples([os.path.join(args.data, 'tools.jsonl'), os.path.join(args.data, 'general.jsonl')], tok, args.most)
    rng = random.Random(args.seed)
    plan = []
    for _ in range(math.ceil(args.epochs)):
        plan += batches(data, args.micro, rng)
    plan = plan[:int(len(plan) * args.epochs / math.ceil(args.epochs))]
    steps = len(plan) // args.accum
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    start = 0
    if state:
        opt.load_state_dict(state['opt'])
        start = state['step']
        print('carrying on from step %d of %d' % (start, steps))
    status = Status('phaethon', PHAETHON_STAGES)
    status.stage('learning', total=steps, unit='steps')
    status.update(step=start, step0=start, note='LoRA rank %d on %s, int8-aware' % (args.rank, args.base), force=True)
    warm = max(1, int(0.03 * steps))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids('<|endoftext|>')
    head = q_cols(model.get_output_embeddings().weight.detach().float().t())    # frozen: rounded once
    model.train()
    t0, losses = time.time(), []
    for step in range(start, steps):
        lr = args.lr * ((step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        for g in opt.param_groups:
            g['lr'] = lr
        total = 0.0
        for k in range(args.accum):
            x, y, m = collate(data, plan[step * args.accum + k], pad)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
                h = model.model(input_ids=x.to(dev), attention_mask=m.to(dev)).last_hidden_state
            want = y[:, 1:].to(dev)
            keep = want != -100
            hs = h[:, :-1][keep].float()                          # only where Phaethon is writing: far less memory
            logits = q_rows(hs) @ head                            # the output, in Hyperion's int8 maths too
            loss = torch.nn.functional.cross_entropy(logits, want[keep])
            (loss / args.accum).backward()
            total += float(loss) / args.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
        status.update(step=step + 1, loss=sum(losses) / len(losses))
        if (step + 1) % args.every == 0 or step + 1 == steps:
            left = (time.time() - t0) / (step + 1 - start) * (steps - step - 1) / 60
            print('step %5d of %d  loss %.3f  (%.0f min so far, about %.0f to go)' % (
                step + 1, steps, sum(losses) / len(losses), (time.time() - t0) / 60, left), flush=True)
            status.point('loss', sum(losses) / len(losses))
            losses = []
            os.makedirs(args.out, exist_ok=True)
            torch.save({'lora': lora_state(loras), 'opt': opt.state_dict(), 'step': step + 1, 'base': args.base}, path)
    print('saved %s' % path)
    status.stage_done()


if __name__ == '__main__':
    main()
