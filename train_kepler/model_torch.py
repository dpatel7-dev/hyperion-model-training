"""Kepler in PyTorch, exactly the shape of Kepler's numpy model (kepler/model.py), with Hyperion's int8 maths in
every multiply (common/hyperion_quant.py), so it trains on a GPU the way the chip will run it.

    letters -> embedding + position -> [RMSNorm -> attention -> + ; RMSNorm -> MLP (ReLU) -> +] x layers
            -> RMSNorm -> scores for the next letter
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.hyperion_quant import int8_cols, qmm  # noqa: E402

MATRICES = ('qkv', 'o', 'up', 'down')


def rmsnorm(x, g, eps=1e-5):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * g


class KeplerTorch(torch.nn.Module):
    def __init__(self, cfg, seed=0):
        super().__init__()
        self.cfg = c = dict(cfg)
        r = np.random.default_rng(seed)
        d, f, v = c['dim'], c['ff'], c['vocab']
        out_std = 0.5 / np.sqrt(d * 2 * c['layers'])
        p = {'tok': r.normal(0, 0.5, (v, d)), 'pos': r.normal(0, 0.1, (c['ctx'], d)), 'norm': np.ones(d),
             'head': r.normal(0, 1 / np.sqrt(d), (d, v))}
        for i in range(c['layers']):
            p['%d.n1' % i] = np.ones(d)
            p['%d.qkv' % i] = r.normal(0, 1 / np.sqrt(d), (d, 3 * d))
            p['%d.o' % i] = r.normal(0, out_std, (d, d))
            p['%d.n2' % i] = np.ones(d)
            p['%d.up' % i] = r.normal(0, np.sqrt(2 / d), (d, f))
            p['%d.down' % i] = r.normal(0, out_std, (f, d))
        self.p = torch.nn.ParameterDict({k.replace('.', '_'): torch.nn.Parameter(torch.tensor(v, dtype=torch.float32)) for k, v in p.items()})

    def w(self, name):
        return self.p[name.replace('.', '_')]

    def forward(self, ids, hidden=False):
        c = self.cfg
        B, T = ids.shape
        d, H = c['dim'], c['heads']
        dh = d // H
        x = self.w('tok')[ids] + self.w('pos')[:T]
        mask = torch.triu(torch.full((T, T), -1e9, device=ids.device), 1)
        for i in range(c['layers']):
            h = rmsnorm(x, self.w('%d.n1' % i))
            qkv = qmm(h, self.w('%d.qkv' % i)).view(B, T, 3, H, dh)
            q, k, v = (qkv[:, :, j].transpose(1, 2) for j in range(3))          # B x H x T x dh
            s = qmm(q, k.transpose(-1, -2)) / math.sqrt(dh) + mask
            a = torch.softmax(s, -1)
            o = qmm(a, v).transpose(1, 2).reshape(B, T, d)
            x = x + qmm(o, self.w('%d.o' % i))
            h2 = rmsnorm(x, self.w('%d.n2' % i))
            x = x + qmm(torch.relu(qmm(h2, self.w('%d.up' % i))), self.w('%d.down' % i))
        hf = rmsnorm(x, self.w('norm'))
        logits = qmm(hf, self.w('head'))
        return (logits, hf) if hidden else logits

    def numpy_weights(self):
        return {k.replace('_', '.', 1) if k[0].isdigit() else k: v.detach().cpu().numpy() for k, v in self.p.items()}

    def load_numpy(self, weights):
        with torch.no_grad():
            for k, v in weights.items():
                self.w(k).copy_(torch.tensor(np.asarray(v, dtype=np.float32)))
        return self

    def export(self, path, extra=None):
        """The .hyp.npz Kepler reads: int8 with a scale per column for every matrix it multiplies by, float32 for
        the rest (letters, positions, norms)."""
        out = {'__cfg__': json.dumps(self.cfg), '__extra__': json.dumps(extra or {})}
        for k, v in self.numpy_weights().items():
            if k == 'head' or k.split('.')[-1] in MATRICES:
                out[k], out[k + '.s'] = int8_cols(self.w(k))
            else:
                out[k] = v.astype(np.float32)
        np.savez(path, **out)
        return path
