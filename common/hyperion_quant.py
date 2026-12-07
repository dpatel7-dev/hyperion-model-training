"""Hyperion's int8 maths, for PyTorch: train (or measure) a model the way the chip will run it.

    q_rows(x)    x rounded to int8 with one scale per row (the last dimension): how Hyperion takes in activations
    q_cols(w)    w rounded to int8 with one scale per column (the second-to-last dimension): how weights are kept
    qmm(x, w)    q_rows(x) @ q_cols(w): one of Hyperion's multiplies, in floating point but with int8 values

The rounding is round-half-to-even (like numpy's rint and the engine), scales are max|x| / 127 (1 where it's all
zero), and values are clamped to -127..127. Gradients pass straight through the rounding (straight-through
estimator), so a model can train with it and end up with weights that are exactly right in int8.
"""
import torch


def _q(x, dim):
    s = x.detach().abs().amax(dim=dim, keepdim=True) / 127.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.clamp(torch.round(x / s), -127, 127) * s
    return x + (q - x).detach()


def q_rows(x):
    return _q(x, -1)


def q_cols(w):
    return _q(w, -2)


def qmm(x, w):
    return q_rows(x) @ q_cols(w)


def int8_cols(w):
    """A float weight (in x out) as the exporter writes it: (int8 values, float32 scale per column)."""
    w = w.detach().float()
    s = w.abs().amax(dim=0, keepdim=True) / 127.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.clamp(torch.round(w / s), -127, 127)
    return q.to(torch.int8).cpu().numpy(), s.reshape(-1).cpu().numpy().astype('float32')


def int8_rows(w):
    """A float matrix (rows x n) with a scale per row (the embedding table)."""
    q, s = int8_cols(w.t())
    return q.T.copy(), s


class FakeInt8Linear(torch.nn.Module):
    """A Linear layer that does Hyperion's maths: what Phaethon's numpy code does with the exported int8 weights."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self._cache = None

    def forward(self, x):
        v = self.linear.weight._version
        if torch.is_grad_enabled() or self._cache is None or self._cache[0] != v:
            w = q_cols(self.linear.weight.t())           # (in x out), a scale per output column
            if not torch.is_grad_enabled():
                self._cache = (v, w)                     # not learning: round the weight once, not every token
        else:
            w = self._cache[1]
        out = q_rows(x) @ w.to(x.dtype)
        if self.linear.bias is not None:
            out = out + self.linear.bias
        return out


def fake_int8(model, skip=('lm_head',)):
    """Swap every nn.Linear in model (but those named in skip) for FakeInt8Linear. Returns the model."""
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Linear) and child_name not in skip:
                setattr(mod, child_name, FakeInt8Linear(child))
    return model
