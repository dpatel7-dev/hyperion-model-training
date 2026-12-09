"""A whole generation's crowd of Hermes pilots at once, on the GPU (or the CPU), with exactly the same numbers.

Evolution strategies scores a crowd of pilots (each one the current pilot nudged a little) on the same worlds.
The old way flew them one pilot at a time, a process per CPU core. Here the crowd's worlds are one big world
(pilot after pilot, each with its own copy of the same worlds), and each layer of every pilot is one batched
multiply: thousands of worlds a step, on the GPU.

It gives the same scores as hermes.es.evaluate, bit for bit:
  - Hyperion's multiply gives every row of the left side its own int8 scale, so a row's answer doesn't depend
    on the rows beside it; every pilot's weights get their own column scales, as before.
  - On the GPU the int8 values multiply in float32 with TF32 off: every sum is a whole number under 2^24, so
    it's exact whatever order the GPU adds in (the sums are at most 127 x 127 x K, and K is at most 1,000).
  - The worlds' random numbers (a new parcel, a gust) are drawn for one copy and given to every pilot, the
    way each pilot's own world would have drawn them; and "trying things out" uses the same dice for every
    pilot, as before.
The tests check it against evaluate() for every skill.

    scores = Crowd('home', sizes, worlds=32, backend='gpu').scores(thetas, seed)     # thetas: pilots x weights
"""
import numpy as np

from .paths import repo

repo('hermes')
from hermes.skills import make  # noqa: E402

K_MOST = 1040            # sums stay exact in float32 up to here (127 * 127 * 1040 < 2^24)


class TiledRNG:
    """Draws for one copy of the worlds, given to every pilot: what each pilot's own world would have drawn."""

    def __init__(self, rng, worlds, crowd):
        self.rng, self.worlds, self.crowd = rng, worlds, crowd

    def _draw(self, name, size, *args, **kw):
        n = self.worlds * self.crowd
        for a in list(args) + list(kw.values()):
            if isinstance(a, np.ndarray) and a.size > 1:
                raise NotImplementedError('a draw with a different setting for every world, in the middle of a run')
        f = getattr(self.rng, name)
        if size is None:
            return f(*args, **kw)
        shape = (size,) if np.isscalar(size) else tuple(size)
        axes = [i for i, s in enumerate(shape) if s == n]
        if len(axes) != 1:
            return f(*args, size=shape, **kw)
        one = list(shape)
        one[axes[0]] = self.worlds
        reps = [1] * len(shape)
        reps[axes[0]] = self.crowd
        return np.tile(f(*args, size=tuple(one), **kw), reps)

    def random(self, size=None, **kw):
        return self._draw('random', size, **kw)

    def integers(self, low, high=None, size=None, **kw):
        return self._draw('integers', size, low, high, **kw)

    def uniform(self, low=0.0, high=1.0, size=None):
        return self._draw('uniform', size, low, high)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return self._draw('normal', size, loc, scale)

    def standard_normal(self, size=None, **kw):
        return self._draw('standard_normal', size, **kw)

    def beta(self, a, b, size=None):
        return self._draw('beta', size, a, b)

    def choice(self, a, size=None, replace=True, p=None):
        return self._draw('choice', size, a, replace=replace, p=p)


def crowd_world(skill, worlds, crowd, seed=0, wind=0.0):
    """One world with crowd x worlds copies: pilot 0's worlds, then pilot 1's (the same ones), and so on."""
    env = make(skill, worlds, seed, wind)
    if crowd == 1:
        return env
    probe = make(skill, worlds + 1, seed, wind)              # (which way each of its arrays has one row per world)
    for name, v in list(vars(env).items()):
        if not isinstance(v, np.ndarray):
            continue
        p = getattr(probe, name)
        axes = [i for i in range(v.ndim) if p.shape[i] == v.shape[i] + 1]
        if len(axes) > 1:
            raise ValueError('%s.%s has a row per world in more than one direction' % (skill, name))
        if axes:
            reps = [1] * v.ndim
            reps[axes[0]] = crowd
            setattr(env, name, np.tile(v, reps))
    env.n = worlds * crowd
    env.rng = TiledRNG(env.rng, worlds, crowd)
    return env


# ── the multiplies: numpy (exactly the engine's maths) or torch (the same, batched on the GPU) ─────────────────────
def _q_np(x, axis):
    big = np.max(np.abs(x), axis=axis, keepdims=True)
    scale = np.where(big > 0, big / 127.0, 1.0).astype(np.float32)
    return np.clip(np.rint(x / scale), -127, 127), scale


class NumpyMats:
    name = 'cpu'

    def __init__(self, layers):
        # layers: per layer, the crowd's weights (crowd x K x N, float32) -> int8 values and a scale per column
        self.layers = [_q_np(w, 1) for w in layers]

    def scores(self, obs, crowd):
        h = np.asarray(obs, dtype=np.float32)
        P = crowd
        for i, (qw, sw) in enumerate(self.layers):
            qa, sa = _q_np(h, 1)                                                   # a scale per row
            W = qa.shape[0] // P
            c = np.matmul(qa.reshape(P, W, -1).astype(np.float64), qw.astype(np.float64))   # exact whole numbers
            c = np.rint(c).astype(np.int64).astype(np.float32)
            h = (c * sa.reshape(P, W, 1) * sw).astype(np.float32).reshape(P * W, -1)
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return h


class TorchMats:
    name = 'gpu'

    def __init__(self, layers, device=None):
        import torch
        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = False          # (TF32 would round the sums)
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.layers = []
        for w in layers:
            if w.shape[1] > K_MOST:
                raise ValueError('a layer %d wide: past %d the GPU\'s float32 sums might not be exact' % (w.shape[1], K_MOST))
            q, s = _q_np(w, 1)                                                     # (the weights: once a generation, on the CPU)
            self.layers.append((torch.from_numpy(q.astype(np.float32)).to(self.device), torch.from_numpy(s).to(self.device)))

    def scores(self, obs, crowd):
        torch = self.torch
        h = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32)).to(self.device)
        P = crowd
        for i, (qw, sw) in enumerate(self.layers):
            big = h.abs().amax(dim=1, keepdim=True)
            sa = torch.where(big > 0, big / 127.0, torch.ones_like(big))
            qa = torch.clamp(torch.round(h / sa), -127, 127)
            W = qa.shape[0] // P
            c = torch.bmm(qa.reshape(P, W, -1), qw)
            h = (c * sa.reshape(P, W, 1) * sw).reshape(P * W, -1)
            if i < len(self.layers) - 1:
                h = torch.clamp_min(h, 0)
        return h.cpu().numpy()


def gpu_ready():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


class Crowd:
    """Scores a crowd of pilots (rows of weights) on the same worlds, all at once."""

    def __init__(self, skill, sizes, worlds=16, wind=0.0, backend='auto', device=None):
        self.skill, self.sizes, self.worlds, self.wind = skill, tuple(sizes), worlds, wind
        self.shapes = list(zip(self.sizes[:-1], self.sizes[1:]))
        self.backend = ('gpu' if gpu_ready() else 'cpu') if backend == 'auto' else backend
        self.device = device

    def _layers(self, thetas):
        out, at = [], 0
        for a, b in self.shapes:
            out.append(thetas[:, at:at + a * b].reshape(len(thetas), a, b).astype(np.float32))
            at += a * b
        return out

    def scores(self, thetas, seed=0, explore=True):
        """Each pilot's mean score over the same worlds: what hermes.es.evaluate gives for each row of thetas.
        (For the lander, self.landed then has the share each pilot landed.)"""
        thetas = np.atleast_2d(np.asarray(thetas, dtype=np.float64))
        P = len(thetas)
        mats = (TorchMats if self.backend == 'gpu' else NumpyMats)(self._layers(thetas), *([self.device] if self.backend == 'gpu' else []))
        env = crowd_world(self.skill, self.worlds, P, seed, self.wind)
        dice = np.random.default_rng(seed + 7) if explore else None
        while not env.done.all():
            s = mats.scores(env.observe(), P)
            if dice is None:
                act = np.argmax(s, 1)
            else:                                                  # (Pilot.act's way, with the same dice for every pilot)
                p = np.exp(s - s.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                u = np.tile(dice.random((self.worlds, 1)), (P, 1))
                act = (p.cumsum(1) < u).sum(1).clip(0, s.shape[1] - 1)
            env.step(act)
        res = env.result().reshape(P, self.worlds)
        self.landed = np.array([float(x.mean()) for x in env.landed.reshape(P, self.worlds)]) if hasattr(env, 'landed') else None
        return np.array([float(r.mean()) for r in res])
