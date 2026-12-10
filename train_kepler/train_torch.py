"""Train Kepler on a GPU (RunPod), with Hyperion's int8 maths in every multiply, and export it for Hyperion.

    python3 train_kepler/train_torch.py                         # the base Kepler (configs/base.json): ~2-3 h on an RTX 4090
    python3 train_kepler/train_torch.py --config small --steps 3000      # a quick small one, to try things
    python3 train_kepler/train_torch.py --resume                # carry on after a stop

It makes fresh practice questions every step (money, tables, a company's books: Kepler's kepler/jobs.py, in
worker processes so the GPU never waits), and every --every steps it asks 64 new questions and counts the
programs that give exactly the right answer. It saves out/kepler/last.pt as it goes, and out/kepler/kepler.hyp.npz
(the int8 export Kepler reads) whenever it gets more right.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common import buildoff, hyperion_quant, lines  # noqa: E402
from common.cores import cores  # noqa: E402
from common.status import KEPLER_STAGES, Status  # noqa: E402

KEPLER = repo('kepler')
from kepler import calc, jobs, tasks  # noqa: E402
from train_kepler.model_torch import KeplerTorch  # noqa: E402


class Questions(torch.utils.data.IterableDataset):
    """Endless batches of fresh practice questions, a different stream in every worker."""

    def __init__(self, batch, ctx, job, seed):
        self.batch, self.ctx, self.job, self.seed = batch, ctx, job, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        r = tasks.rng(self.seed * 1000 + (info.id if info else 0))
        make = tasks.job(None if self.job == 'all' else self.job)
        while True:
            x, y, m = tasks.batch(r, self.batch, self.ctx, make=make)
            yield torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


@torch.no_grad()
def answer(model, questions, ctx, most=160):
    dev = next(model.parameters()).device
    rows = [tasks.encode(q)[-(ctx - most - 1):] + [tasks.SEP] for q in questions]
    out = [[] for _ in rows]
    done = [False] * len(rows)
    for _ in range(most):
        T = max(len(r) for r in rows)
        ids = torch.zeros((len(rows), T), dtype=torch.long)
        for j, r in enumerate(rows):
            ids[j, :len(r)] = torch.tensor(r)
        logits = model(ids.to(dev))
        for j, r in enumerate(rows):
            if done[j]:
                continue
            nxt = int(logits[j, len(r) - 1].argmax())
            if nxt == tasks.END or len(r) >= ctx:
                done[j] = True
                continue
            r.append(nxt)
            out[j].append(nxt)
        if all(done):
            break
    return [tasks.decode(o) for o in out]


def exactly_right(model, ctx, seed, n=64, job=None):
    r = jobs.rng(seed)
    exs = [jobs.example(r, job) for _ in range(n)]
    got = answer(model, [tasks.prompt(c, q) for c, q, _, _ in exs], ctx)
    right = 0
    for (c, q, p, t), g in zip(exs, got):
        try:
            right += calc.run(g, t) == calc.run(p, t)
        except calc.CalcError:
            pass
    return right / n, [(q, p, g) for (c, q, p, t), g in zip(exs[:2], got)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    L = lines.settings('kepler')
    ap.add_argument('--config', default=L['config'], help='tiny, small or base (Kepler\'s configs/), nyx (this repo\'s '
                    'train_kepler/configs/), or a JSON file. Default: the line\'s (%s)' % L['config'])
    ap.add_argument('--job', default='all', choices=('all',) + jobs.JOBS)
    ap.add_argument('--steps', type=int, default=L['steps'])
    ap.add_argument('--batch', type=int, default=L['batch'])
    ap.add_argument('--lr', type=float, default=L['lr'])
    ap.add_argument('--warmup', type=int, default=L['warmup'])
    ap.add_argument('--every', type=int, default=L['every'])
    ap.add_argument('--fast', action=argparse.BooleanOptionalAction, default=L['fast'],
                    help='the int8 multiplies on bfloat16 tensor cores (the same numbers, faster; Nyx uses it)')
    ap.add_argument('--workers', type=int, default=min(8, cores()))
    ap.add_argument('--out', default=lines.out('kepler'))
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', args.config + '.json')
    path = args.config if args.config.endswith('.json') else here if os.path.exists(here) else os.path.join(KEPLER, 'configs', args.config + '.json')
    hyperion_quant.set_fast(args.fast)
    cfg = dict(json.load(open(path)), vocab=len(tasks.CHARS))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    model = KeplerTorch(cfg, seed=args.seed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    start, best = 0, -1.0
    last = os.path.join(args.out, 'last.pt')
    if args.resume and os.path.exists(last):
        z = torch.load(last, map_location=dev)
        model.load_state_dict(z['model'])
        opt.load_state_dict(z['opt'])
        start, best = z['step'], z['best']
        print('carrying on from step %d' % start)
    elif buildoff.start_file('kepler', 'kepler.hyp.npz'):
        w, had = buildoff.kepler_weights(buildoff.start_file('kepler', 'kepler.hyp.npz'))
        if all(had.get(k) == cfg.get(k) for k in ('dim', 'layers', 'heads', 'ff', 'ctx', 'vocab')):
            model.load_numpy(w)
            buildoff.say('kepler', 'starts from the earlier line\'s Kepler (%d of its weights)' % len(w))
        else:
            print('(the earlier line\'s Kepler is another size: this one starts from nothing)', flush=True)
    n = sum(p.numel() for p in model.parameters())
    print('Kepler: %s weights, %s, on %s' % ('{:,}'.format(n), json.dumps(cfg), dev), flush=True)
    status = Status('kepler', KEPLER_STAGES, fresh=start == 0)
    status.update(about='%s · %s weights · %s%s' % (lines.name('kepler'), '{:,}'.format(n), torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU',
                                                    ' · bf16' if args.fast else ''))
    status.stage('learning', total=args.steps, unit='steps')
    status.update(step=start, step0=start, force=True)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))

    data = torch.utils.data.DataLoader(Questions(args.batch, cfg['ctx'], args.job, args.seed + start),
                                       batch_size=None, num_workers=args.workers, prefetch_factor=4 if args.workers else None)
    t0, losses = time.time(), []
    for step, (x, y, m) in zip(range(start, args.steps), data):
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        logits = model(x)
        nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction='none')
        loss = (nll * m.reshape(-1)).sum() / m.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
        status.update(step=step + 1, loss=float(np.mean(losses[-50:])))
        if (step + 1) % args.every == 0 or step + 1 == args.steps:
            model.eval()
            acc, seen = exactly_right(model, cfg['ctx'], 10 ** 6 + step)
            model.train()
            print('step %6d  loss %.3f  exactly right %3d%%  (%.0f min)  e.g. %s -> %s' % (
                step + 1, float(np.mean(losses)), round(100 * acc), (time.time() - t0) / 60, seen[0][0][-60:], seen[0][2][:80]), flush=True)
            status.point('loss', float(np.mean(losses)))
            status.metric('exactly right', acc, '%d%%' % round(100 * acc))
            status.update(note='e.g. %s -> %s' % (seen[0][0][-50:].replace('\n', ' '), seen[0][2][:60]), force=True)
            losses = []
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step + 1, 'best': max(best, acc), 'cfg': cfg}, last)
            if acc > best:
                best = acc
                model.export(os.path.join(args.out, 'kepler.hyp.npz'), {'step': step + 1, 'right': acc, 'trained': 'GPU, int8-aware', 'model': lines.name('kepler')})
                print('         saved %s (%d%% right)' % (os.path.join(args.out, 'kepler.hyp.npz'), round(100 * acc)), flush=True)
    status.done('the best: %d%% exactly right' % round(100 * max(best, 0)))


if __name__ == '__main__':
    try:
        main()
    except Exception as e:                       # tell the studio, then show the error as usual
        Status('kepler').failed('%s: %s' % (type(e).__name__, e))
        raise
