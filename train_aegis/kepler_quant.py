"""Kepler-Aegis's quant: a deep trader that reads many markets at once and decides how much of the money goes into
each (long or short, the rest in cash), learned on the GPU.

  - Each market's last 128 days go through a transformer over time (what this market has been doing), then a
    transformer across markets (how they move together), then one number per market: its share of the money.
  - It learns by trading: every step it decides for 16 days in a row on a batch of markets, pays for every
    change it makes (5 basis points of what it trades), and moves towards a better Sharpe ratio (return for the
    risk taken), so it learns to trade only when it's worth the cost.
  - First on made-up markets that switch between calm, trending, falling and choppy moods, with markets that
    lead, lag and move together, so it learns what those look like; then (--csv) on real prices you give it, the
    oldest 80% of them, and it's judged on the newest 20%, which it never saw, against holding everything
    equally and against simple momentum.

It's a quant, not a promise: markets change, and a backtest is not the future. Paper-trade it first.

    python3 train_aegis/kepler_quant.py                          # made-up markets (the line's settings)
    python3 train_aegis/kepler_quant.py --csv my-prices/          # then your markets: one CSV per market,
                                                                  #   date,close[,volume] (oldest first)
    python3 train_aegis/kepler_quant.py --steps 50 --dim 64       # a quick try

It saves out-aegis/kepler/quant.pt and quant-report.json. serve/handler.py uses it for {"do": "quant"}.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import buildoff, lines  # noqa: E402
from common.status import KEPLER_STAGES, Status  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

FEATS = 5
PATCH = 8
HORIZON = 16
YEAR = 252


# ── features (each day sees only that day and before) ───────────────────────────────────────────────────────────
def features(r, vol=None):
    """r: log returns (B, A, T); vol: volumes or None. -> (B, A, T, FEATS)."""
    B, A, T = r.shape
    s2 = torch.full((B, A), 1e-4, device=r.device)
    long2 = torch.full((B, A), 1e-4, device=r.device)
    sig, sigl = [], []
    for t in range(T):                                                # (EWMA volatility, fast and slow)
        s2 = 0.94 * s2 + 0.06 * r[:, :, t] ** 2
        long2 = 0.99 * long2 + 0.01 * r[:, :, t] ** 2
        sig.append(s2.sqrt())
        sigl.append(long2.sqrt())
    sig = torch.stack(sig, -1).clamp_min(1e-5)
    sigl = torch.stack(sigl, -1).clamp_min(1e-5)
    c = torch.cumsum(r, -1)

    def back(k):
        prev = torch.cat([torch.zeros(B, A, k, device=r.device), c[:, :, :-k]], -1)
        return (c - prev) / (sig * math.sqrt(k))

    if vol is None:
        vz = torch.zeros_like(r)
    else:
        lv = torch.log(vol.clamp_min(1.0))
        m = torch.cumsum(lv, -1) / torch.arange(1, T + 1, device=r.device)
        vz = ((lv - m) / (lv.std(-1, keepdim=True) + 1e-6)).clamp(-5, 5)
    f = torch.stack([(r / sig).clamp(-8, 8), back(5).clamp(-8, 8), back(20).clamp(-8, 8),
                     torch.log(sig / sigl).clamp(-3, 3), vz], -1)
    return f


# ── made-up markets: moods, markets moving together, some that can be read ──────────────────────────────────────────
def made_up(B, A, T, g, device):
    """Log returns (B, A, T) of made-up markets, and their volumes."""
    def rnd(*shape):
        return torch.randn(*shape, generator=g, device=device)

    def uni(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=g, device=device)
    # four moods: (drift, volatility) of the market as a whole, per day
    drift = torch.tensor([0.0004, 0.0012, -0.0015, 0.0], device=device)
    vol = torch.tensor([0.007, 0.010, 0.025, 0.014], device=device)
    stay = uni(0.97, 0.995, B, 1)
    mood = torch.randint(0, 4, (B,), generator=g, device=device)
    beta = 1.0 + 0.35 * rnd(B, A)
    beta2 = 0.6 * rnd(B, A)                                           # a second factor (sectors)
    mom = uni(-0.08, 0.18, B, A)                                      # how much each market follows its own last 20 days
    lead = (torch.rand(B, A, generator=g, device=device) < 0.2).float() * uni(0.05, 0.25, B, A)   # some follow the market's yesterday
    w0, a0, b0 = uni(2e-6, 1e-5, B, A), uni(0.03, 0.10, B, A), uni(0.85, 0.94, B, A)
    s2 = torch.full((B, A), 1e-4, device=device)
    r = torch.zeros(B, A, T, device=device)
    mkt_prev = torch.zeros(B, device=device)
    hist = torch.zeros(B, A, device=device)
    for t in range(T):
        switch = torch.rand(B, generator=g, device=device) > stay[:, 0]
        mood = torch.where(switch, torch.randint(0, 4, (B,), generator=g, device=device), mood)
        mkt = drift[mood] + vol[mood] * rnd(B)
        f2 = 0.006 * rnd(B)
        eps = rnd(B, A)
        idio = s2.sqrt() * eps
        signal = mom * hist / 20.0 + lead * mkt_prev[:, None]
        r[:, :, t] = beta * mkt[:, None] + beta2 * f2[:, None] + idio + signal
        s2 = w0 + a0 * (idio ** 2) + b0 * s2
        hist = 0.95 * hist + r[:, :, t]
        mkt_prev = mkt
    r = r.clamp(-0.4, 0.4)
    volu = torch.exp(10 + 0.5 * rnd(B, A, 1) + 20 * r.abs() + 0.2 * rnd(B, A, T))
    return r, volu


# ── the network ─────────────────────────────────────────────────────────────────────────────────────────────────────
class Quant(nn.Module):
    def __init__(self, dim=384, layers=8, heads=8, window=128):
        super().__init__()
        self.cfg = {'dim': dim, 'layers': layers, 'heads': heads, 'window': window}
        self.window = window
        self.embed = nn.Linear(FEATS * PATCH, dim)
        self.pos = nn.Parameter(torch.zeros(window // PATCH, dim))

        def stack(n):
            return nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.1, batch_first=True, norm_first=True,
                                                                    activation='gelu'), max(1, n), enable_nested_tensor=False)
        self.time = stack(layers // 2)
        self.across = stack(layers - layers // 2)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, x, mask=None):
        """x: (B, A, window, FEATS); mask: (B, A) True where a market is real. -> shares (B, A), sum |shares| <= 1."""
        B, A, T, F_ = x.shape
        p = x.reshape(B * A, T // PATCH, PATCH * F_)
        h = self.time(self.embed(p) + self.pos)[:, -1].reshape(B, A, -1)
        pad = None if mask is None else ~mask
        h = self.norm(self.across(h, src_key_padding_mask=pad))
        s = torch.tanh(self.head(h).squeeze(-1))
        if mask is not None:
            s = s * mask
        return s / s.abs().sum(-1, keepdim=True).clamp_min(1.0)


def windows(f, starts, window):
    """(B, A, T, F) -> (B, len(starts), A, window, F): the window ending just before each start."""
    return torch.stack([f[:, :, s - window:s] for s in starts], 1)


def trade(model, f, r, window, cost, mask=None):
    """Decide for HORIZON days in a row. Returns each day's portfolio return (B, HORIZON) and the shares."""
    B, A, T, _ = f.shape
    starts = list(range(T - HORIZON, T))
    x = windows(f, starts, window).reshape(B * HORIZON, A, window, FEATS)
    m = None if mask is None else mask[:, None].expand(B, HORIZON, A).reshape(B * HORIZON, A)
    w = model(x, m).reshape(B, HORIZON, A)
    nxt = torch.expm1(r[:, :, T - HORIZON:T]).transpose(1, 2)        # (B, HORIZON, A): each market's return that day
    prev = torch.cat([torch.zeros(B, 1, A, device=w.device), w[:, :-1]], 1)
    first = torch.ones(B, HORIZON, device=w.device)
    first[:, 0] = 0                                                    # (the first day's buying isn't counted)
    turnover = (w - prev).abs().sum(-1) * first
    return (w * nxt).sum(-1) - cost * turnover, w


def sharpe(pr):
    return pr.mean() / (pr.std() + 1e-8) * math.sqrt(YEAR)


# ── real prices ─────────────────────────────────────────────────────────────────────────────────────────────────────
def read_csvs(folder):
    """One CSV per market (date,close[,volume]): their returns on the dates they all have."""
    series = {}
    for path in sorted(glob.glob(os.path.join(folder, '*.csv'))):
        with open(path, newline='', encoding='utf-8-sig') as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        keys = {k.lower().strip(): k for k in rows[0]}
        dk = keys.get('date') or list(rows[0])[0]
        ck = keys.get('close') or keys.get('adj close') or keys.get('price')
        vk = keys.get('volume')
        if not ck:
            raise SystemExit('%s: needs a "close" column' % path)
        d = {}
        for row in rows:
            try:
                d[row[dk]] = (float(row[ck]), float(row[vk]) if vk and row.get(vk) not in (None, '') else 0.0)
            except (TypeError, ValueError):
                continue
        series[os.path.splitext(os.path.basename(path))[0]] = d
    if len(series) < 2:
        raise SystemExit('%s: at least two markets (one CSV each), please.' % folder)
    dates = sorted(set.intersection(*[set(d) for d in series.values()]))
    names = list(series)
    close = np.array([[series[n][d][0] for d in dates] for n in names])
    volume = np.array([[series[n][d][1] for d in dates] for n in names])
    r = np.diff(np.log(np.maximum(close, 1e-9)), axis=1)
    return names, dates[1:], r, volume[:, 1:]


def real_batch(r, v, B, A, window, g, lo, hi, device):
    """B random stretches of the real markets (from day lo to hi), A markets each (padded, with a mask)."""
    n, T = r.shape
    span = window + HORIZON
    starts = torch.randint(lo, max(lo + 1, hi - span), (B,), generator=g).tolist()
    rr = torch.zeros(B, A, span)
    vv = torch.ones(B, A, span)
    mask = torch.zeros(B, A, dtype=torch.bool)
    for i, s in enumerate(starts):
        pick = torch.randperm(n, generator=g)[:A].tolist()
        rr[i, :len(pick)] = torch.tensor(r[pick, s:s + span], dtype=torch.float32)
        vv[i, :len(pick)] = torch.tensor(v[pick, s:s + span] + 1.0, dtype=torch.float32)
        mask[i, :len(pick)] = True
    return rr.to(device), vv.to(device), mask.to(device)


@torch.no_grad()
def walk_forward(model, r, v, lo, cost, device):
    """Trade the real markets from day lo to the end, a day at a time, as if live. Returns the numbers, and baselines'."""
    model.eval()
    n, T = r.shape
    W = model.window
    rt = torch.tensor(r, dtype=torch.float32, device=device)[None]
    vt = torch.tensor(v + 1.0, dtype=torch.float32, device=device)[None]
    f = features(rt, vt)
    out = {'quant': [], 'equal': [], 'momentum': []}
    prev = {k: torch.zeros(n, device=device) for k in out}
    for t in range(max(lo, W), T):
        x = f[:, :, t - W:t]
        w = {'quant': model(x)[0],
             'equal': torch.full((n,), 1.0 / n, device=device),
             'momentum': torch.sign(rt[0, :, t - 20:t].sum(-1)) / n}
        nxt = torch.expm1(rt[0, :, t])
        for k in out:
            out[k].append(float((w[k] * nxt).sum() - cost * (w[k] - prev[k]).abs().sum()))
            prev[k] = w[k]
    model.train()
    return {k: stats(np.array(vs)) for k, vs in out.items()}


def stats(pr):
    if len(pr) == 0:
        return {}
    curve = np.cumprod(1 + pr)
    dd = float((1 - curve / np.maximum.accumulate(curve)).max())
    return {'days': int(len(pr)), 'year_return_pct': round(100 * (curve[-1] ** (YEAR / len(pr)) - 1), 2),
            'sharpe': round(float(pr.mean() / (pr.std() + 1e-12) * math.sqrt(YEAR)), 3), 'worst_drop_pct': round(100 * dd, 2)}


@torch.no_grad()
def check_made_up(model, A, window, cost, device, seed=12345):
    g = torch.Generator(device=device).manual_seed(seed)
    r, v = made_up(256, A, window + HORIZON + 40, g, device)
    f = features(r, v)[:, :, 40:]
    r = r[:, :, 40:]
    model.eval()
    pr, _ = trade(model, f, r, window, cost)
    model.train()
    eq = (torch.expm1(r[:, :, -HORIZON:]).mean(1))                       # holding everything equally
    mom = torch.sign(r[:, :, -HORIZON - 20:-HORIZON].sum(-1, keepdim=True)) / A
    mo = (mom * torch.expm1(r[:, :, -HORIZON:])).sum(1)
    return float(sharpe(pr)), float(sharpe(eq)), float(sharpe(mo))


def allocate(model, closes, volumes=None, device='cpu'):
    """Today's shares for markets given as {name: [closing prices, oldest first]} (at least window+1 of each)."""
    names = list(closes)
    W = model.window
    c = np.array([np.asarray(closes[n], float)[-(W + 1 + 40):] for n in names])
    if c.shape[1] < W + 1:
        raise ValueError('at least %d closing prices for each market' % (W + 1))
    r = torch.tensor(np.diff(np.log(np.maximum(c, 1e-9)), axis=1), dtype=torch.float32, device=device)[None]
    v = None
    if volumes:
        vv = np.array([np.asarray(volumes[n], float)[-(c.shape[1] - 1):] for n in names]) + 1.0
        v = torch.tensor(vv, dtype=torch.float32, device=device)[None]
    f = features(r, v)
    with torch.no_grad():
        w = model.eval()(f[:, :, -W:])[0].cpu().numpy()
    return {n: round(float(x), 4) for n, x in zip(names, w)}


def load(path, device='cpu'):
    z = torch.load(path, map_location=device, weights_only=False)
    model = Quant(**z['cfg']).to(device)
    model.load_state_dict(z['state'])
    model.eval()
    return model, z


def save(path, model, opt, step, extra):
    tmp = path + '.tmp'
    torch.save({'cfg': model.cfg, 'state': model.state_dict(), 'opt': opt.state_dict(), 'step': step, 'extra': extra}, tmp)
    os.replace(tmp, path)


def main(argv=None):
    Q = lines.settings('kepler').get('quant') or lines.LINES['aegis']['kepler']['quant']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, default=Q['steps'])
    ap.add_argument('--batch', type=int, default=Q['batch'])
    ap.add_argument('--assets', type=int, default=Q['assets'])
    ap.add_argument('--window', type=int, default=Q['window'])
    ap.add_argument('--dim', type=int, default=Q['dim'])
    ap.add_argument('--layers', type=int, default=Q['layers'])
    ap.add_argument('--heads', type=int, default=Q['heads'])
    ap.add_argument('--lr', type=float, default=Q['lr'])
    ap.add_argument('--cost-bp', type=float, default=Q['cost_bp'], help='what trading costs, in basis points of what\'s traded')
    ap.add_argument('--every', type=int, default=Q['every'])
    ap.add_argument('--csv', help='a folder of your markets\' prices: one CSV each (date,close[,volume]), oldest first')
    ap.add_argument('--real-steps', type=int, default=None, help='steps on your markets after the made-up ones (default: a quarter)')
    ap.add_argument('--out', default=lines.out('kepler'))
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--then', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    if a.window % PATCH:
        raise SystemExit('--window has to be a multiple of %d' % PATCH)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'quant.pt')
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    cost = a.cost_bp / 1e4
    model = Quant(a.dim, a.layers, a.heads, a.window).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    start = 0
    first = None if os.path.exists(path) else buildoff.start_file('kepler', 'quant.pt')     # (a line that builds off another)
    if first:
        z = torch.load(first, map_location=dev, weights_only=False)
        model.load_state_dict(z['state'])                   # its weights, with a fresh schedule
        buildoff.say('kepler', 'starts from the earlier line\'s quant')
    if a.resume and os.path.exists(path):
        z = torch.load(path, map_location=dev, weights_only=False)
        model.load_state_dict(z['state'])
        opt.load_state_dict(z['opt'])
        start = z['step']
    real = read_csvs(a.csv) if a.csv else None
    if real and real[2].shape[1] < a.window + HORIZON + 60:
        raise SystemExit('Your markets need at least %d days that they all have (they have %d).' % (a.window + HORIZON + 60, real[2].shape[1]))
    real_steps = (a.real_steps if a.real_steps is not None else a.steps // 4) if real else 0
    total = a.steps + real_steps
    status = Status('kepler', KEPLER_STAGES)
    status.stage('quant', total=total, unit='steps')
    weights = sum(p.numel() for p in model.parameters())
    status.update(about='%s · the quant · %.1fM weights · %d markets at once · %s' % (lines.name('kepler'), weights / 1e6, a.assets, dev),
                  step=start, step0=start, force=True)
    print('Kepler-Aegis quant: %.1fM weights, %d markets at once, %d-day window, on %s' % (weights / 1e6, a.assets, a.window, dev), flush=True)
    g = torch.Generator(device=dev).manual_seed(a.seed + start)
    gc = torch.Generator().manual_seed(a.seed + start)
    use_bf16 = dev.type == 'cuda'
    report = {'model': lines.name('kepler'), 'cost_bp': a.cost_bp, 'weights': weights}
    t0 = time.time()
    for step in range(start, total):
        for grp in opt.param_groups:                                    # (warm up, then cosine down)
            grp['lr'] = a.lr * min(1.0, (step + 1) / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, total))))
        if step < a.steps:
            r, v = made_up(a.batch, a.assets, a.window + HORIZON + 40, g, dev)
            f, r, mask = features(r, v)[:, :, 40:], r[:, :, 40:], None
        else:
            names, dates, rr, vv = real
            cut = int(0.8 * rr.shape[1])
            r, v, mask = real_batch(rr, vv, a.batch, a.assets, a.window, gc, 0, cut, dev)
            f = features(r, v)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            pr, w = trade(model, f, r, a.window, cost, mask)
        loss = -sharpe(pr.float()) + 0.1 * (w.float() ** 2).sum(-1).mean()     # (and don't put it all in one market)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        status.update(step=step + 1, loss=loss.item())
        if (step + 1) % a.every == 0 or step + 1 == total:
            q, eq, mo = check_made_up(model, a.assets, a.window, cost, dev)
            report['made_up'] = {'sharpe': round(q, 3), 'equal_sharpe': round(eq, 3), 'momentum_sharpe': round(mo, 3)}
            text = 'made-up markets: Sharpe %.2f (holding all equally %.2f, momentum %.2f)' % (q, eq, mo)
            if real and step >= a.steps:
                names, dates, rr, vv = real
                cut = int(0.8 * rr.shape[1])
                report['real'] = walk_forward(model, rr, vv, cut, cost, dev)
                report['real']['markets'], report['real']['from'], report['real']['to'] = names, dates[cut], dates[-1]
                text += '; yours, days it never saw: Sharpe %.2f (equal %.2f, momentum %.2f)' % (
                    report['real']['quant'].get('sharpe', 0), report['real']['equal'].get('sharpe', 0), report['real']['momentum'].get('sharpe', 0))
            status.point('Sharpe', q)
            status.metric('Sharpe (made-up markets)', q, '%.2f vs %.2f holding all' % (q, eq))
            print('step %6d  %s  (%.0f min)' % (step + 1, text, (time.time() - t0) / 60), flush=True)
            save(path, model, opt, step + 1, report)
            with open(os.path.join(a.out, 'quant-report.json'), 'w') as fh:
                json.dump(report, fh, indent=1)
    status.done('the quant: Sharpe %.2f on made-up markets%s' % (
        report.get('made_up', {}).get('sharpe', 0),
        (', %.2f on yours (unseen days)' % report['real']['quant'].get('sharpe', 0)) if 'real' in report else ''), last=not a.then)
    return 0


if __name__ == '__main__':
    sys.exit(main())
