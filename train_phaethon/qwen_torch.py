"""Qwen3 with Hugging Face transformers, made ready for Hyperion: LoRA that trains with Hyperion's int8 maths in the
forward pass, folding it in, and writing the int8 file Phaethon reads (phaethon/qwen.py's Qwen.load).

No peft: the LoRA here is a few lines, so the forward pass can quantise the weight *with* the LoRA folded in,
exactly as it will be after export.
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.hyperion_quant import FakeInt8Linear, int8_cols, int8_rows, q_cols, q_rows  # noqa: E402

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


class QATLoRA(torch.nn.Module):
    """A frozen Linear plus a trainable low-rank change B·A, used the way Hyperion will: (W + scale·B·A) rounded
    to int8 per column, the input rounded to int8 per row (in float32), then multiplied."""

    def __init__(self, base, r=32, alpha=64):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        out_f, in_f = base.weight.shape
        self.A = torch.nn.Parameter(torch.empty(r, in_f, dtype=torch.float32, device=base.weight.device))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = torch.nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32, device=base.weight.device))
        self.scale = alpha / r

    def merged(self):
        return self.base.weight.float() + (self.B @ self.A) * self.scale

    def forward(self, x):
        w = q_cols(self.merged().t())
        out = (q_rows(x.float()) @ w).to(x.dtype)
        if self.base.bias is not None:
            out = out + self.base.bias
        return out


def rope_theta(cfg):
    t = getattr(cfg, 'rope_theta', None)
    if t is None:
        t = (getattr(cfg, 'rope_parameters', None) or getattr(cfg, 'rope_scaling', None) or {}).get('rope_theta', 1e6)
    return float(t)


def load(name, dtype=torch.bfloat16, device='cuda'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device)
    return model, tok


def snap_embeddings(model):
    """Put the embedding (and the tied output) on Hyperion's int8 grid, one scale per token, as export will."""
    with torch.no_grad():
        e = model.get_input_embeddings().weight
        q, s = int8_rows(e)
        e.copy_(torch.tensor(q.astype(np.float32) * s[:, None], dtype=e.dtype, device=e.device))
        if not model.config.tie_word_embeddings:
            for p in model.get_output_embeddings().parameters():
                p.requires_grad_(False)


def add_lora(model, r=32, alpha=64):
    """Every target Linear in every layer gets a QATLoRA; everything else is frozen. Returns the LoRA modules."""
    for p in model.parameters():
        p.requires_grad_(False)
    loras = {}
    for name, mod in list(model.named_modules()):
        for child, lin in list(mod.named_children()):
            if child in TARGETS and isinstance(lin, torch.nn.Linear):
                q = QATLoRA(lin, r, alpha)
                setattr(mod, child, q)
                loras[name + '.' + child] = q
    return loras


def lora_state(loras):
    return {k: {'A': m.A.detach().cpu(), 'B': m.B.detach().cpu(), 'scale': m.scale} for k, m in loras.items()}


def load_lora(model, state):
    loras = add_lora(model, r=next(iter(state.values()))['A'].shape[0])
    with torch.no_grad():
        for k, v in state.items():
            loras[k].A.copy_(v['A'])
            loras[k].B.copy_(v['B'])
            loras[k].scale = v['scale']
    return loras


def fold(model):
    """Fold every QATLoRA into its Linear (W + scale·B·A) and put the plain Linear back."""
    with torch.no_grad():
        for name, mod in list(model.named_modules()):
            for child, q in list(mod.named_children()):
                if isinstance(q, QATLoRA):
                    lin = q.base
                    lin.weight.copy_(q.merged().to(lin.weight.dtype))
                    setattr(mod, child, lin)
    return model


def hyperion_maths(model):
    """Every Linear (the output too) doing Hyperion's int8 maths, as Phaethon's numpy code does: for measuring."""
    from common.hyperion_quant import fake_int8
    return fake_int8(model, skip=())


def export(model, tok, out_dir, extra=None):
    """phaethon.hyp.npz (int8 weights, a scale per column; the embedding with a scale per row; float32 norms) and
    tokenizer.json, in out_dir."""
    c = model.config
    m = model.model
    cfg = {'layers': c.num_hidden_layers, 'hidden': c.hidden_size, 'intermediate': c.intermediate_size,
           'heads': c.num_attention_heads, 'kv_heads': c.num_key_value_heads,
           'head_dim': getattr(c, 'head_dim', None) or c.hidden_size // c.num_attention_heads,
           'vocab': c.vocab_size, 'rope_theta': rope_theta(c), 'rms_eps': float(c.rms_norm_eps),
           'tied': bool(c.tie_word_embeddings)}
    w = {'__cfg__': json.dumps(cfg), '__extra__': json.dumps(extra or {})}

    def lin(key, layer):
        layer = layer.base if isinstance(layer, QATLoRA) else layer
        layer = layer.linear if isinstance(layer, FakeInt8Linear) else layer
        w[key], w[key + '.s'] = int8_cols(layer.weight.t())

    w['embed'], w['embed.s'] = int8_rows(m.embed_tokens.weight)
    for i, L in enumerate(m.layers):
        p = '%d.' % i
        a, f = L.self_attn, L.mlp
        lin(p + 'q', a.q_proj)
        lin(p + 'k', a.k_proj)
        lin(p + 'v', a.v_proj)
        lin(p + 'o', a.o_proj)
        lin(p + 'gate', f.gate_proj)
        lin(p + 'up', f.up_proj)
        lin(p + 'down', f.down_proj)
        w[p + 'qn'] = a.q_norm.weight.detach().float().cpu().numpy()
        w[p + 'kn'] = a.k_norm.weight.detach().float().cpu().numpy()
        w[p + 'n1'] = L.input_layernorm.weight.detach().float().cpu().numpy()
        w[p + 'n2'] = L.post_attention_layernorm.weight.detach().float().cpu().numpy()
    w['norm'] = m.norm.weight.detach().float().cpu().numpy()
    if not cfg['tied']:
        lin('lm_head', model.lm_head)
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, 'phaethon.hyp.npz'), **w)
    tmp = os.path.join(out_dir, '_tok')
    tok.save_pretrained(tmp)
    shutil.copy(os.path.join(tmp, 'tokenizer.json'), os.path.join(out_dir, 'tokenizer.json'))
    shutil.rmtree(tmp)
    return cfg


def load_hyp(model, path):
    """Put the weights of a phaethon.hyp.npz into a Qwen3 model of the same shape (exactly: int8 times its scales),
    so the model in PyTorch is the one Phaethon runs. Returns the model."""
    z = np.load(path, allow_pickle=False)

    def put(param, value):
        with torch.no_grad():
            param.copy_(torch.tensor(np.asarray(value, dtype=np.float32), dtype=param.dtype, device=param.device))

    def lin(layer, key):
        put(layer.weight, (z[key].astype(np.float32) * z[key + '.s']).T)

    m = model.model
    put(m.embed_tokens.weight, z['embed'].astype(np.float32) * z['embed.s'].reshape(-1, 1))
    for i, L in enumerate(m.layers):
        p = '%d.' % i
        for key, layer in (('q', L.self_attn.q_proj), ('k', L.self_attn.k_proj), ('v', L.self_attn.v_proj), ('o', L.self_attn.o_proj),
                           ('gate', L.mlp.gate_proj), ('up', L.mlp.up_proj), ('down', L.mlp.down_proj)):
            lin(layer, p + key)
        put(L.self_attn.q_norm.weight, z[p + 'qn'])
        put(L.self_attn.k_norm.weight, z[p + 'kn'])
        put(L.input_layernorm.weight, z[p + 'n1'])
        put(L.post_attention_layernorm.weight, z[p + 'n2'])
    put(m.norm.weight, z['norm'])
    if 'lm_head' in z.files:
        lin(model.lm_head, 'lm_head')
    return model
