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


FAST = False          # set_fast(True): the same multiply, on the GPU's bfloat16 tensor cores (Nyx's Kepler)


def set_fast(on=True):
    global FAST
    FAST = bool(on)


def _int8(x, dim):
    s = x.detach().abs().amax(dim=dim, keepdim=True) / 127.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    return torch.clamp(torch.round(x.detach() / s), -127, 127), s


_OUT_DTYPE = {}


def _mm32(a, b):
    """a @ b for bfloat16 a and b holding whole numbers, added up and given back in float32. On a GPU whose PyTorch
    has mm's out_dtype (2.12 and newer), the bfloat16 tensor cores do it; anywhere else, float32 does (the same
    numbers, without the speed). A plain bfloat16 matmul would round its answer to bfloat16: not exact."""
    if a.is_cuda and _OUT_DTYPE.get('ok', True):
        try:
            lead = a.shape[:-2]
            if b.dim() == 2:
                out = torch.mm(a.reshape(-1, a.shape[-1]), b, out_dtype=torch.float32)
                return out.reshape(*a.shape[:-1], b.shape[-1])
            aa, bb = a.reshape(-1, *a.shape[-2:]), b.expand(*lead, *b.shape[-2:]).reshape(-1, *b.shape[-2:])
            return torch.bmm(aa, bb, out_dtype=torch.float32).reshape(*lead, a.shape[-2], b.shape[-1])
        except TypeError:
            _OUT_DTYPE['ok'] = False                   # (an older PyTorch: float32 from now on)
    return torch.matmul(a.float(), b.float())


class _FastQMM(torch.autograd.Function):
    """q_rows(x) @ q_cols(w), with the int8 values themselves multiplied in bfloat16 (they fit exactly: bfloat16
    holds every whole number up to 256), added up in float32 (_mm32), then scaled. Gradients go straight through
    the rounding, as in the slow way, and are worked out in bfloat16 (as mixed-precision training does)."""

    @staticmethod
    def forward(ctx, x, w):
        xi, sx = _int8(x, -1)
        wi, sw = _int8(w, -2)
        xb, wb = xi.to(torch.bfloat16), wi.to(torch.bfloat16)
        ctx.save_for_backward(xb, sx, wb, sw)
        ctx.w2d = w.dim() == 2
        return _mm32(xb, wb) * sx * sw

    @staticmethod
    def backward(ctx, g):
        xb, sx, wb, sw = ctx.saved_tensors
        gb = g.to(torch.bfloat16)
        wq = (wb.float() * sw).to(torch.bfloat16)
        xq = (xb.float() * sx).to(torch.bfloat16)
        gx = torch.matmul(gb, wq.transpose(-1, -2)).float()
        if ctx.w2d:
            gw = torch.matmul(xq.reshape(-1, xq.shape[-1]).t(), gb.reshape(-1, gb.shape[-1])).float()
        else:
            gw = torch.matmul(xq.transpose(-1, -2), gb).float()
        return gx, gw


def qmm(x, w):
    if FAST:
        return _FastQMM.apply(x, w)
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
