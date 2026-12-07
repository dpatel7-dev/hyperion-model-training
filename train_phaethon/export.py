"""Fold the LoRA into Qwen3 and write Phaethon for Hyperion: out/phaethon/phaethon.hyp.npz and tokenizer.json.

    python3 train_phaethon/export.py
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.status import PHAETHON_STAGES, Status  # noqa: E402
from train_phaethon.qwen_torch import export, fold, load, load_lora, snap_embeddings  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='out/phaethon')
    args = ap.parse_args(argv)
    status = Status('phaethon', PHAETHON_STAGES)
    status.stage('export', total=1, unit='file')
    state = torch.load(os.path.join(args.out, 'lora.pt'), map_location='cpu')
    model, tok = load(state['base'], torch.float32, 'cuda' if torch.cuda.is_available() else 'cpu')
    snap_embeddings(model)
    load_lora(model, state['lora'])
    fold(model)
    cfg = export(model, tok, args.out, {'base': state['base'], 'lora_steps': state['step']})
    size = os.path.getsize(os.path.join(args.out, 'phaethon.hyp.npz')) / 1e9
    print('wrote %s (%.2f GB: %d layers, width %d) and tokenizer.json' % (os.path.join(args.out, 'phaethon.hyp.npz'), size, cfg['layers'], cfg['hidden']))
    status.update(step=1, note='phaethon.hyp.npz: %.2f GB, int8' % size)
    status.stage_done()


if __name__ == '__main__':
    main()
