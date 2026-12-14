"""Building off: a line whose models start from another line's trained models instead of from nothing.

Aether builds off Nyx (the same sizes, so Nyx's weights fit Aether's models), an Aether update builds off the last
saved Aether, and the next Aegis will build off Aether. Each model's own training, the first time it starts, calls
ensure(job): that gets the earlier line's saved files into out-<line>/start/ (from this pod if they're here, else
from your Hugging Face repos), and the trainer starts from them with a fresh schedule. Once a model has saves of
its own, it carries on from those as usual, and this does nothing.

The earlier line is the line's own builds_off (lines.py), or HYPERION_FROM (python3 studio.py --from aether).
"""
import os
import shutil
import sys

from common import lines

HF_USER = os.environ.get('HF_USER', 'dpateldev7')

# what each model starts from: paths inside a line's folder, the same as inside its Hugging Face repo
NEED = {
    'kepler': ['kepler/kepler.hyp.npz', 'kepler/trader-base.npz', 'kepler/trader-base-short.npz'],
    'hermes': ['hermes/hermes-%s.npz' % s for s in lines.HERMES_NYX],
    'orion': ['orion/orion.npz', 'orion/crew.npz'],
    'phaethon': ['phaethon/lora.pt'],
    'code': ['code/lora/'],                  # (a folder: Phaethon Code's LoRA, at the top of its own repo)
}


def need(job, line=None):
    """What this model starts from in this line: NEED, and the GPU halves when the line has them (Kepler's quant,
    Orion's route solver) and the line it builds off made them."""
    got = list(NEED.get(job, []))
    try:
        mine = lines.settings(job, line)
    except KeyError:
        return got
    if job == 'kepler' and mine.get('quant'):
        got.append('kepler/quant.pt')
    if job == 'orion' and mine.get('solver'):
        got.append('orion/solver.pt')
    return got


def source(line=None):
    """The line this one builds off (None: it starts from nothing)."""
    got = os.environ.get('HYPERION_FROM', '').strip().lower() or lines.get(line).get('builds_off')
    if got and got not in lines.LINES:
        raise SystemExit('HYPERION_FROM: there\'s no line called "%s".' % got)
    return got or None


def start_dir(line=None):
    return os.path.join(lines.out(line=line), 'start')


def start_file(job, name, line=None):
    """A file this model starts from (kepler.hyp.npz, hermes-home.npz...), or None."""
    if not source(line):
        return None
    p = os.path.join(start_dir(line), job, name)
    return p if os.path.exists(p) else None


def _local(src, rel):
    p = os.path.join(lines.out(line=src), rel)
    return p if os.path.exists(p) else None


def ensure(job, line=None, fetch=None):
    """Get what this model starts from, once (copied from this pod, or downloaded). Returns the folder, or None."""
    src = source(line)
    if not src or job not in NEED:
        return None
    line = line or lines.current()
    top = start_dir(line)
    missing = [rel for rel in need(job, line) if not os.path.exists(os.path.join(top, rel))]
    if not missing:
        return top
    got, down = [], []
    for rel in missing:
        here = _local(src, rel) if src != line else None        # (an update builds off the saved one, not this folder)
        if here:
            dst = os.path.join(top, rel)
            os.makedirs(os.path.dirname(dst.rstrip('/')), exist_ok=True)
            if os.path.isdir(here):
                shutil.copytree(here, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(here, dst)
            got.append(rel)
        else:
            down.append(rel)
    if down:
        if fetch is None:
            from huggingface_hub import snapshot_download as fetch
        hf = lines.LINES[src]['hf']
        token = os.environ.get('HF_TOKEN') or None
        files = [rel for rel in down if not rel.startswith('code/')]
        try:
            if files:
                fetch(repo_id='%s/%s' % (HF_USER, hf['files']), local_dir=top, allow_patterns=files, token=token)
            if any(rel.startswith('code/') for rel in down) and hf.get('code'):
                fetch(repo_id='%s/%s' % (HF_USER, hf['code']), local_dir=os.path.join(top, 'code', 'lora'), token=token)
            got += [rel for rel in down if os.path.exists(os.path.join(top, rel))]
        except Exception as e:                                  # (not saved there, or no token: it starts from nothing)
            print('Building off %s: couldn\'t get %s from Hugging Face (%s). Those start from nothing.' % (
                lines.LINES[src]['name'], ', '.join(down), str(e)[:160]), flush=True)
    if got:
        print('Building off %s: %s starts from %s.' % (lines.LINES[src]['name'], lines.name(job, line), ', '.join(sorted(got))), flush=True)
    return top


def kepler_weights(path):
    """Kepler's float weights from its exported .hyp.npz (int8 times each column's scale: exactly the numbers it computed
    with, since it learns the way the chip computes), and its settings."""
    import json
    import numpy as np
    z = np.load(path)
    cfg = json.loads(str(z['__cfg__']))
    w = {}
    for k in z.files:
        if k.startswith('__') or k.endswith('.s'):
            continue
        v = z[k]
        w[k] = v.astype(np.float32) * z[k + '.s'][None, :] if k + '.s' in z.files else v.astype(np.float32)
    return w, cfg


def say(job, what):
    print('Building off %s: %s %s.' % (lines.LINES[source()]['name'], lines.name(job), what), file=sys.stdout, flush=True)
