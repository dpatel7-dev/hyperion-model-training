"""Phaethon-Code-Nyx learns from its own practice: a LoRA on Qwen3.8-27B (its brain), trained on the attempts whose
tests passed (practice.py). It learns only from what Phaethon Code wrote (its replies and its tool calls), never
from the task, the files it read or what the commands said back.

    python3 train_code/learn.py              # out-nyx/code/lora/ (adapter_config.json, adapter_model.safetensors)

Then the brain runs with it on top: LORA=out-nyx/code/lora bash serve.sh (all.py does this), and on RunPod's API,
vLLM loads the same adapter from Hugging Face.
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import buildoff, lines  # noqa: E402
from common.status import CODE_LEARN_STAGES, Status  # noqa: E402

START, END = '<|im_start|>assistant\n', '<|im_end|>'      # (Qwen's chat format marks every reply this way)


def load_model(name, dtype):
    """The brain in Hugging Face's own classes. Qwen3.8 is a vision-language model: its text half is what learns."""
    import transformers
    last = None
    for cls in ('AutoModelForCausalLM', 'AutoModelForImageTextToText', 'AutoModelForMultimodalLM'):
        auto = getattr(transformers, cls, None)
        if auto is None:
            continue
        try:
            return auto.from_pretrained(name, dtype=dtype, device_map={'': 0} if _cuda() else None)
        except (ValueError, KeyError, TypeError) as e:          # this class doesn't know the model: the next one
            last = e
    raise SystemExit('transformers can\'t load %s (%s): pip install -U transformers' % (name, last))


def _cuda():
    import torch
    return torch.cuda.is_available()


def example(tok, row, most):
    """(token ids, which of them to learn) for one passed attempt, or None if it's too long or can't be read."""
    tools = row.get('tools') or None                 # (as the brain sees them when it's served: OpenAI's shape)
    try:
        text = tok.apply_chat_template(row['messages'], tools=tools, tokenize=False)
    except Exception:
        return None
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc['input_ids'], enc['offset_mapping']
    if len(ids) > most:
        return None
    spans, at = [], 0
    while True:                                   # every reply: from just after "assistant\n" to its <|im_end|>
        a = text.find(START, at)
        if a < 0:
            break
        b = text.find(END, a + len(START))
        if b < 0:
            break
        spans.append((a + len(START), b + len(END)))
        at = b + len(END)
    if not spans:
        return None
    learn = [any(s <= o[0] < e for s, e in spans) for o in offs]
    return ids, learn


def main(argv=None):
    C = lines.settings('code')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default=C['brain'])
    ap.add_argument('--out', default=lines.out('code'))
    ap.add_argument('--rank', type=int, default=C.get('rank', 32))
    ap.add_argument('--alpha', type=int, default=C.get('alpha', 64))
    ap.add_argument('--lr', type=float, default=C.get('lr', 1e-4))
    ap.add_argument('--epochs', type=float, default=C.get('epochs', 2))
    ap.add_argument('--accum', type=int, default=C.get('accum', 16))
    ap.add_argument('--most', type=int, default=C.get('most', 12288), help='most tokens in one attempt')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    rows = [json.loads(ln) for ln in open(os.path.join(a.out, 'practice.jsonl'))]
    tok = AutoTokenizer.from_pretrained(a.base)
    data = [e for e in (example(tok, r, a.most) for r in rows) if e]
    if not data:
        raise SystemExit('Nothing to learn from: practice.jsonl has no attempts that fit (%d rows).' % len(rows))
    print('%d passed attempts to learn from (%d left out: too long, or unreadable)' % (len(data), len(rows) - len(data)), flush=True)
    status = Status('code', CODE_LEARN_STAGES)
    total = max(1, int(math.ceil(len(data) * a.epochs / a.accum)))
    status.stage('learning', total=total, unit='steps')

    torch.manual_seed(a.seed)
    model = load_model(a.base, torch.bfloat16 if _cuda() else torch.float32)
    model.config.use_cache = False
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if hasattr(model, 'enable_input_require_grads'):
        model.enable_input_require_grads()
    # every Linear of the language half (not the eyes, not the output layer): q, k, v, o, the MLP, and whatever its
    # newer attention layers call theirs
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, target_modules='all-linear',
                     exclude_modules=r'.*(visual|vision|image|audio|mm_projector|merger).*', task_type='CAUSAL_LM')
    was = buildoff.start_file('code', 'lora')
    if was and os.path.exists(os.path.join(was, 'adapter_config.json')) and \
            json.load(open(os.path.join(was, 'adapter_config.json'))).get('r') == a.rank:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, was, is_trainable=True)
        buildoff.say('code', 'starts from what the earlier line\'s Phaethon Code learned')
    else:
        model = get_peft_model(model, cfg)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('LoRA rank %d: %s weights learn, on %s' % (a.rank, '{:,}'.format(n), a.base), flush=True)
    status.update(about='%s · LoRA rank %d on %s · %d passed attempts' % (lines.name('code'), a.rank, a.base.split('/')[-1], len(data)), force=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    dev = next(model.parameters()).device
    order = []
    r = random.Random(a.seed)
    while len(order) < len(data) * a.epochs:
        idx = list(range(len(data)))
        r.shuffle(idx)
        order += idx
    order = order[:int(len(data) * a.epochs)]
    warm = max(1, total // 20)
    model.train()
    t0, losses, step = time.time(), [], 0
    for k, i in enumerate(order):
        ids, learn = data[i]
        x = torch.tensor([ids], device=dev)
        y = torch.tensor([[t if keep else -100 for t, keep in zip(ids, learn)]], device=dev)
        loss = model(input_ids=x, labels=y).loss / a.accum
        loss.backward()
        losses.append(float(loss) * a.accum)
        if (k + 1) % a.accum == 0 or k + 1 == len(order):
            lr = a.lr * min(1.0, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, step / total))))
            for g in opt.param_groups:
                g['lr'] = lr
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            mean = sum(losses[-a.accum:]) / len(losses[-a.accum:])
            status.update(step=step, loss=mean)
            if step % 10 == 0 or step == total:
                status.point('loss', mean)
                print('step %4d / %d  loss %.3f  (%.0f min)' % (step, total, mean, (time.time() - t0) / 60), flush=True)
    where = os.path.join(a.out, 'lora')
    model.save_pretrained(where)
    with open(os.path.join(where, 'README.md'), 'w') as f:
        f.write('# %s\n\nA LoRA (rank %d) for %s: Phaethon Code, trained on %d of its own attempts whose tests passed.\n'
                'Serve it with vLLM: --enable-lora --lora-modules phaethon-code=THIS_FOLDER (or this Hugging Face repo).\n'
                % (lines.name('code'), a.rank, a.base, len(data)))
    print('saved %s/' % where, flush=True)
    status.stage_done()


if __name__ == '__main__':
    main()
