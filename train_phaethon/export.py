"""Fold the LoRA into Qwen3 and write Phaethon for Hyperion: out/phaethon/phaethon.hyp.npz and tokenizer.json.
Nyx also gets a copy in Hugging Face's own format (out-nyx/phaethon/hf/), with the same int8 weights, for serving
it on RunPod's API with vLLM.

    python3 train_phaethon/export.py
    python3 train_phaethon/export.py --hf            # and the Hugging Face copy
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import lines  # noqa: E402
from common.status import PHAETHON_STAGES, Status  # noqa: E402
from train_phaethon.qwen_torch import export, fold, load, load_lora, snap_embeddings  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=lines.out('phaethon'))
    ap.add_argument('--hf', action=argparse.BooleanOptionalAction, default=lines.settings('phaethon')['hf_copy'],
                    help='also a Hugging Face copy, for vLLM (Nyx does this)')
    args = ap.parse_args(argv)
    status = Status('phaethon', PHAETHON_STAGES)
    status.stage('export', total=1, unit='file')
    state = torch.load(os.path.join(args.out, 'lora.pt'), map_location='cpu')
    model, tok = load(state['base'], torch.float32, 'cuda' if torch.cuda.is_available() else 'cpu')
    snap_embeddings(model)
    load_lora(model, state['lora'])
    fold(model)
    cfg = export(model, tok, args.out, {'base': state['base'], 'lora_steps': state['step'], 'model': lines.name('phaethon')})
    size = os.path.getsize(os.path.join(args.out, 'phaethon.hyp.npz')) / 1e9
    print('wrote %s (%.2f GB: %d layers, width %d) and tokenizer.json' % (os.path.join(args.out, 'phaethon.hyp.npz'), size, cfg['layers'], cfg['hidden']))
    status.update(step=1, note='phaethon.hyp.npz: %.2f GB, int8' % size)
    if args.hf:
        hf_copy(model, tok, os.path.join(args.out, 'hf'))
    status.stage_done()


@torch.no_grad()
def hf_copy(model, tok, where):
    """The same model in Hugging Face's format (bfloat16 safetensors): every Linear's weights put on Hyperion's
    int8 grid first (a scale per output, as phaethon.hyp.npz has them), so what vLLM serves is what the chip runs."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight.data
            s = w.abs().amax(dim=1, keepdim=True) / 127.0
            s = torch.where(s > 0, s, torch.ones_like(s))
            mod.weight.data = torch.clamp(torch.round(w / s), -127, 127) * s
    os.makedirs(where, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(where, safe_serialization=True, max_shard_size='5GB')
    tok.save_pretrained(where)
    with open(os.path.join(where, 'README.md'), 'w') as f:
        f.write('# %s\n\nHyperion\'s %s, in Hugging Face\'s format (the int8 weights, kept as bfloat16), for vLLM.\n'
                'Trained by hyperion-model-training (github.com/dpatel7-dev/hyperion-model-training).\n' % (lines.name('phaethon'), lines.name('phaethon')))
    gb = sum(os.path.getsize(os.path.join(where, n)) for n in os.listdir(where)) / 1e9
    print('wrote %s/ (%.1f GB, Hugging Face format, for vLLM)' % (where, gb), flush=True)


if __name__ == '__main__':
    main()
