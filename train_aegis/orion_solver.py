"""Orion-Aegis's route solver: a network that looks at every stop of a day at once and builds the routes, learned on
the GPU. It solves Orion's own problems (orion.routes: one van round every stop, vans that carry so much, several
vans with delivery windows and a shift, a warehouse's aisles) and is scored by Orion's own cost (distance, plus a
big charge for any stop left out), so its routes go wherever Orion's do.

How it learns (the "attention model" with POMO, from the research on learned routing):
  - an encoder reads every stop (where it is, what it wants, its window) and how each relates to the others;
  - a decoder builds a route a stop at a time, only ever choosing what's allowed right now (fits in the van, on
    time, back before the shift ends), with the distance from where the van is as a hint;
  - every day is solved once from each possible first stop; each try is rewarded for being shorter than the
    average of its own day's tries (no second network needed), and the network moves towards the good ones.
At the end it tries every first stop (and the map turned 8 ways) and keeps the best route, which Orion checks.

    python3 train_aegis/orion_solver.py                         # the line's settings (Aegis: 60,000 steps)
    python3 train_aegis/orion_solver.py --steps 200 --stops 20  # a quick try
    python3 train_aegis/orion_solver.py --resume

It saves out-aegis/orion/solver.pt (its settings and weights). serve/handler.py uses it for {"do": "solve"}.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common import buildoff, lines  # noqa: E402
from common.status import ORION_STAGES, Status  # noqa: E402

repo('orion')
from orion.routes import Map, cost, nearest, two_opt  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

FEATS = 9
BIG = 1e9


# ── maps as tensors ───────────────────────────────────────────────────────────────────────────────────────────
def batch_of(maps, device):
    """Orion maps (all with the same number of stops) as one batch of tensors."""
    n = maps[0].n
    if any(m.n != n for m in maps):
        raise ValueError('a batch needs maps of the same size')

    def arr(key, dtype=np.float32):
        return torch.tensor(np.stack([np.asarray(getattr(m, key), dtype=np.float64) for m in maps]).astype(dtype), device=device)

    dist = arr('dist')
    xy = arr('xy')
    demand = arr('demand')
    cap = torch.tensor([float(min(m.capacity, BIG)) for m in maps], device=device)
    speed = torch.tensor([float(min(m.speed, BIG)) for m in maps], device=device)
    start = torch.tensor([float(m.start) for m in maps], device=device)
    shift = torch.tensor([float(min(m.shift, BIG)) for m in maps], device=device)
    vans = torch.tensor([int(m.vans) for m in maps], device=device)
    timed = torch.tensor([bool(m.timed) for m in maps], device=device)
    can_return = torch.tensor([bool(m.can_return) for m in maps], device=device)
    open_ = arr('open')
    close = torch.clamp(arr('close'), max=BIG)
    service = arr('service')
    penalty = torch.tensor([float(m.penalty) for m in maps], device=device)
    return {'n': n, 'dist': dist, 'xy': xy, 'demand': demand, 'cap': cap, 'speed': speed, 'start': start, 'shift': shift,
            'vans': vans, 'timed': timed, 'can_return': can_return, 'open': open_, 'close': close, 'service': service,
            'penalty': penalty}


def features(b):
    """Per stop: where (scaled to the map), what it wants of the van, its window and its time there."""
    B, N = b['xy'].shape[:2]
    lo = b['xy'].amin(1, keepdim=True)
    span = (b['xy'].amax(1, keepdim=True) - lo).amax(-1, keepdim=True).clamp_min(1e-9)
    xy = (b['xy'] - lo) / span
    hours = torch.where(b['timed'], b['shift'] - b['start'], torch.ones_like(b['shift'])).clamp_min(1e-6)[:, None]
    tm = b['timed'][:, None].float()
    dscale = b['dist'][:, 0].amax(1, keepdim=True).clamp_min(1e-9)
    f = torch.stack([xy[..., 0], xy[..., 1],
                     (b['demand'] / b['cap'][:, None]).clamp(max=1.0),
                     tm * ((b['open'] - b['start'][:, None]) / hours).clamp(-1, 2),
                     tm * ((b['close'] - b['start'][:, None]) / hours).clamp(-1, 2),
                     tm * (b['service'] / hours).clamp(max=1.0),
                     b['dist'][:, 0] / dscale,
                     torch.zeros(B, N, device=xy.device),
                     torch.zeros(B, N, device=xy.device)], -1)
    f[:, 0, 7] = 1.0                                                   # the depot
    f[..., 8] = (b['vans'].float()[:, None] / 4.0)
    return f


def augment8(b):
    """The same maps turned and flipped 8 ways (only where things are changes; the distances don't)."""
    out = []
    for k in range(8):
        x, y = b['xy'][..., 0], b['xy'][..., 1]
        if k & 1:
            x = 1 - x
        if k & 2:
            y = 1 - y
        if k & 4:
            x, y = y, x
        c = dict(b)
        c['xy'] = torch.stack([x, y], -1)
        out.append(c)
    return out


# ── the network ───────────────────────────────────────────────────────────────────────────────────────────────
class Solver(nn.Module):
    def __init__(self, dim=256, layers=6, heads=16):
        super().__init__()
        self.cfg = {'dim': dim, 'layers': layers, 'heads': heads}
        self.embed = nn.Linear(FEATS, dim)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, batch_first=True,
                                                                        norm_first=True, activation='gelu'), layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.k, self.v, self.k2 = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.dyn = nn.Linear(3, dim, bias=False)                       # what's changing about each stop (slack, wait, reach)
        self.ctx = nn.Linear(2 * dim + 4, dim, bias=False)            # where the van is, the map, and the van's state
        self.out = nn.Linear(dim, dim, bias=False)
        self.heads = heads
        self.near = nn.Parameter(torch.tensor(1.0))                   # how much "it's close by" counts

    def encode(self, b):
        h = self.norm(self.encoder(self.embed(features(b))))
        return h, self.k(h), self.v(h), self.k2(h)

    def logits(self, enc, at, state, dyn, mask, dnorm):
        """Scores for every stop next (B, R, N), from R tries at once per map."""
        h, K, V, K2 = enc
        B, N, D = h.shape
        R = at.shape[1]
        here = torch.gather(h, 1, at[..., None].expand(B, R, D))
        q = self.ctx(torch.cat([here, h.mean(1, keepdim=True).expand(B, R, D), state], -1))        # (B, R, D)
        Kd = K[:, None] + self.dyn(dyn)                                                           # (B, R, N, D)
        H, dh = self.heads, D // self.heads
        qh = q.view(B, R, H, 1, dh)
        kh = Kd.view(B, R, N, H, dh).transpose(2, 3)                                             # (B, R, H, N, dh)
        att = (qh @ kh.transpose(-1, -2)).squeeze(-2) / math.sqrt(dh)                            # (B, R, H, N)
        att = att.masked_fill(mask[:, :, None], -1e9).softmax(-1)
        vh = V.view(B, 1, N, H, dh).transpose(2, 3)                                              # (B, 1, H, N, dh)
        glimpse = self.out((att[..., None, :] @ vh).squeeze(-2).reshape(B, R, D))
        score = torch.einsum('brd,bnd->brn', glimpse, K2) / math.sqrt(D)                          # (B, R, N)
        score = 10.0 * torch.tanh(score) - self.near.abs() * dnorm
        return score.masked_fill(mask, -1e9)


# ── building routes (many tries per map at once), with Orion's rules ─────────────────────────────────────────────
def rollout(model, b, tries, greedy=False, first=None):
    """tries routes per map, built by the network. Returns (cost (B, R), log-probability (B, R), routes)."""
    dev = b['dist'].device
    B, N = b['dist'].shape[:2]
    R = tries
    enc = model.encode(b)
    ar = torch.arange(B, device=dev)[:, None].expand(B, R)
    at = torch.zeros(B, R, dtype=torch.long, device=dev)
    seen = torch.zeros(B, R, N, dtype=torch.bool, device=dev)
    seen[..., 0] = True
    load = torch.zeros(B, R, device=dev)
    V = max(1, int(b['vans'].max()))
    vans_free = b['start'][:, None, None].expand(B, R, V).clone()
    vmask = torch.arange(V, device=dev)[None, None] >= b['vans'][:, None, None]
    vans_free = vans_free.masked_fill(vmask, BIG)
    t = vans_free.min(-1).values
    van = vans_free.argmin(-1)
    length = torch.zeros(B, R, device=dev)
    logp = torch.zeros(B, R, device=dev)
    done = torch.zeros(B, R, dtype=torch.bool, device=dev)
    in_trip = torch.zeros(B, R, dtype=torch.bool, device=dev)
    route = [at.clone()]
    speed = b['speed'][:, None, None]
    hours = torch.where(b['timed'], b['shift'] - b['start'], torch.ones_like(b['shift'])).clamp_min(1e-6)[:, None, None]
    dscale = b['dist'][:, 0].amax(1).clamp_min(1e-9)[:, None, None]
    step = 0
    while not bool(done.all()) and step < 3 * N + 4:
        d_here = torch.gather(b['dist'], 1, at[..., None].expand(B, R, N))                     # (B, R, N): from here to each
        arrive = t[..., None] + d_here / speed
        begin = torch.maximum(arrive, b['open'][:, None])
        back = begin + b['service'][:, None] + b['dist'][:, :, 0][:, None, :] / speed          # done there, then home
        ok = (~seen) & (load[..., None] + b['demand'][:, None] <= b['cap'][:, None, None] + 1e-6) \
            & (arrive <= b['close'][:, None] + 1e-9) & (back <= b['shift'][:, None, None] + 1e-9)
        ok[..., 0] = False
        any_ok = ok[..., 1:].any(-1)
        # back to the depot: allowed mid-trip if the map allows it; forced when nothing else is possible
        go_home = in_trip & (b['can_return'][:, None] | ~any_ok)
        ok[..., 0] = go_home
        finished = (~in_trip) & (~any_ok)                              # at the depot and nothing reachable: the rest are left out
        done = done | finished
        ok[..., 0] = ok[..., 0] | done                                 # (finished tries just stay at the depot)
        mask = ~ok
        dyn = torch.stack([((b['close'][:, None] - arrive) / hours).clamp(-1, 2) * b['timed'][:, None, None],
                           ((b['open'][:, None] - arrive).clamp_min(0) / hours).clamp(max=2) * b['timed'][:, None, None],
                           ok.float()], -1)
        state = torch.stack([(b['cap'][:, None] - load) / b['cap'][:, None],
                             ((t - b['start'][:, None]) / hours[..., 0]).clamp(-1, 2) * b['timed'][:, None],
                             seen.float().mean(-1), in_trip.float()], -1)
        score = model.logits(enc, at, state, dyn, mask, d_here / dscale)
        lp = F.log_softmax(score, -1)
        if first is not None and step == 0:
            pick = first.clone()
            allowed = torch.gather(ok, 2, pick[..., None])[..., 0]
            fallback = lp.argmax(-1)
            pick = torch.where(allowed, pick, fallback)
        elif greedy:
            pick = lp.argmax(-1)
        else:
            pick = torch.distributions.Categorical(logits=lp).sample()
        pick = torch.where(done, torch.zeros_like(pick), pick)
        logp = logp + torch.where(done, torch.zeros_like(logp), torch.gather(lp, 2, pick[..., None])[..., 0])
        # move
        d = torch.gather(d_here, 2, pick[..., None])[..., 0]
        length = length + torch.where(done, torch.zeros_like(d), d)
        to_stop = (pick != 0) & ~done
        to_home = (pick == 0) & ~done & in_trip
        tt = torch.gather(begin, 2, pick[..., None])[..., 0] + torch.gather(b['service'][:, None].expand(B, R, N), 2, pick[..., None])[..., 0]
        t_home = t + d / speed[..., 0]
        t = torch.where(to_stop, tt, torch.where(to_home, t_home, t))
        load = torch.where(to_stop, load + torch.gather(b['demand'][:, None].expand(B, R, N), 2, pick[..., None])[..., 0],
                           torch.where(to_home, torch.zeros_like(load), load))
        seen = seen | (F.one_hot(pick, N).bool() & to_stop[..., None])
        # a van that's back is free again; the next trip goes to the van that's free first
        vans_free = torch.where(to_home[..., None] & (torch.arange(V, device=dev)[None, None] == van[..., None]), t[..., None], vans_free)
        nxt_t, nxt_v = vans_free.min(-1)
        t = torch.where(to_home, nxt_t, t)
        van = torch.where(to_home, nxt_v, van)
        in_trip = torch.where(to_stop, torch.ones_like(in_trip), torch.where(to_home, torch.zeros_like(in_trip), in_trip))
        at = pick
        route.append(pick.clone())
        done = done | (seen.all(-1) & ~in_trip)
        step += 1
    missing = (~seen).sum(-1).float()
    total = length + missing * b['penalty'][:, None]
    return total, logp, torch.stack(route, -1)


def tidy_route(seq):
    out = [0]
    for s in seq:
        s = int(s)
        if s == 0 and out[-1] == 0:
            continue
        out.append(s)
    return out if out[-1] == 0 else out + [0]


@torch.no_grad()
def solve(model, m, augment=True, device=None):
    """The best route the solver finds for an Orion map (every first stop, and 8 turns of the map), checked by Orion.
    Falls back to Orion's own nearest-then-2-opt if anything about it isn't allowed."""
    device = device or next(model.parameters()).device
    b = batch_of([m], device)
    tries = max(1, m.n)
    first = torch.arange(1, m.n + 1, device=device)[None]
    best, best_cost = None, float('inf')
    for c in (augment8(b) if augment else [b]):
        total, _, routes = rollout(model, c, tries, greedy=True, first=first)
        k = int(total[0].argmin())
        if float(total[0, k]) < best_cost:
            best_cost, best = float(total[0, k]), tidy_route(routes[0, k].tolist())
    if best is None or m.check(best, allow_missing=True) is not None:
        best = two_opt(m, nearest(m))
    return best, cost(m, best)


# ── learning ──────────────────────────────────────────────────────────────────────────────────────────────────────
def make_maps(count, n, kind, seed):
    return [Map(n, kind, seed * 100003 + i) for i in range(count)]


def orion_baseline(m):
    r = two_opt(m, nearest(m))
    return cost(m, r)


def evaluate(model, val, device):
    model.eval()
    gap = []
    for m, base in val:
        _, c = solve(model, m, augment=False, device=device)
        gap.append((base - c) / max(base, 1e-9))
    model.train()
    return float(np.mean(gap))


def save(path, model, opt, step, best, extra=None):
    tmp = path + '.tmp'
    torch.save({'cfg': model.cfg, 'state': model.state_dict(), 'opt': opt.state_dict() if opt else None, 'step': step,
                'best': best, 'extra': extra or {}}, tmp)
    os.replace(tmp, path)


def load(path, device='cpu'):
    z = torch.load(path, map_location=device, weights_only=False)
    model = Solver(**z['cfg']).to(device)
    model.load_state_dict(z['state'])
    model.eval()
    return model, z


def main(argv=None):
    S = lines.settings('orion').get('solver') or lines.LINES['aegis']['orion']['solver']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, default=S['steps'])
    ap.add_argument('--batch', type=int, default=S['batch'])
    ap.add_argument('--stops', type=lambda t: [int(x) for x in str(t).split(',')], default=S['stops'])
    ap.add_argument('--kinds', type=lambda t: str(t).split(','), default=S['kinds'])
    ap.add_argument('--dim', type=int, default=S['dim'])
    ap.add_argument('--layers', type=int, default=S['layers'])
    ap.add_argument('--heads', type=int, default=S['heads'])
    ap.add_argument('--lr', type=float, default=S['lr'])
    ap.add_argument('--every', type=int, default=S['every'])
    ap.add_argument('--out', default=lines.out('orion'))
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--then', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'solver.pt')
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    model = Solver(a.dim, a.layers, a.heads).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    start, best = 0, -float('inf')
    first = None if os.path.exists(path) else buildoff.start_file('orion', 'solver.pt')     # (a line that builds off another)
    if first:
        z = torch.load(first, map_location=dev, weights_only=False)
        model.load_state_dict(z['state'])                   # its weights, with a fresh schedule
        buildoff.say('orion', 'starts from the earlier line\'s route solver')
    if a.resume and os.path.exists(path):
        z = torch.load(path, map_location=dev, weights_only=False)
        model.load_state_dict(z['state'])
        if z.get('opt'):
            opt.load_state_dict(z['opt'])
        start, best = z['step'], z['best']
    status = Status('orion', ORION_STAGES)
    status.stage('solver', total=a.steps, unit='steps')
    weights = sum(p.numel() for p in model.parameters())
    status.update(about='%s · route solver · %.1fM weights · %s' % (lines.name('orion'), weights / 1e6, dev), step=start, step0=start, force=True)
    # a fixed check: days Orion's own nearest-then-2-opt also solves, never seen while learning
    val = [(m, orion_baseline(m)) for kind in a.kinds for m in make_maps(8, min(a.stops), kind, 10 ** 6 + a.seed)]
    print('Orion-Aegis solver: %.1fM weights on %s; days of %s stops; %s' % (weights / 1e6, dev, a.stops, ', '.join(a.kinds)), flush=True)
    rng = np.random.default_rng(a.seed + start)
    t0 = time.time()
    use_bf16 = dev.type == 'cuda'
    for step in range(start, a.steps):
        n = int(rng.choice(a.stops))
        kind = str(rng.choice(a.kinds))
        bsz = max(4, a.batch * min(a.stops) // n)                        # (bigger days, fewer of them)
        b = batch_of(make_maps(bsz, n, kind, a.seed * 7 + step), dev)
        tries = n
        first = torch.arange(1, n + 1, device=dev)[None].expand(bsz, n)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            total, logp, _ = rollout(model, b, tries, first=first)
        mean = total.float().mean(1, keepdim=True)
        adv = (total.float() - mean) / mean.clamp_min(1e-9)               # (better or worse than its own day's tries, in %)
        loss = (adv.detach() * logp.float()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        status.update(step=step + 1, loss=float(total.mean()))
        if (step + 1) % a.every == 0 or step + 1 == a.steps:
            gap = evaluate(model, val, dev)
            status.point('shorter than Orion\'s', 100 * gap)
            status.metric('vs Orion\'s heuristic', gap, '%+.1f%% shorter' % (100 * gap))
            print('step %6d  mean cost %.3f  %+.2f%% shorter than nearest+2-opt  (%.0f min)' % (
                step + 1, float(total.mean()), 100 * gap, (time.time() - t0) / 60), flush=True)
            if gap > best:
                best = gap
            save(path, model, opt, step + 1, best, {'kinds': a.kinds, 'stops': a.stops, 'model': lines.name('orion')})
    status.done('the solver: %+.1f%% shorter than Orion\'s nearest+2-opt' % (100 * best), last=not a.then)
    return 0


if __name__ == '__main__':
    sys.exit(main())
