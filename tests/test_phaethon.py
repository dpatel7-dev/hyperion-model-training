"""Phaethon's training pieces: Qwen3 in PyTorch (Hugging Face) and Phaethon's numpy Qwen3 give the same numbers
once exported; the int8-aware LoRA is exactly the folded model; the practice data is real; and (when the
tokenizer can be downloaded) Phaethon writes conversations exactly as Qwen3's own chat template does."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402

repo('phaethon')
from phaethon.qwen import Qwen  # noqa: E402
from train_phaethon import qwen_torch as qt  # noqa: E402


def tiny(tied=True):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=128, rope_theta=10000.0,
                      rms_norm_eps=1e-6, tie_word_embeddings=tied)
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if 'norm' in n:
                p.add_(torch.randn_like(p) * 0.1)
    return m


class Tok:
    def save_pretrained(self, d):
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, 'tokenizer.json'), 'w').write('{}')


class SameNumbers(unittest.TestCase):
    def check(self, tied):
        m = tiny(tied)
        qt.snap_embeddings(m)
        with tempfile.TemporaryDirectory() as d:
            cfg = qt.export(m, Tok(), d, {'base': 'tiny'})
            mine = Qwen.load(os.path.join(d, 'phaethon.hyp.npz'))
            ids = [3, 77, 150, 299, 12, 8, 41]
            got, h = mine.forward(ids)
            ref = qt.hyperion_maths(qt.load_hyp(tiny(tied), os.path.join(d, 'phaethon.hyp.npz')))
            with torch.no_grad():
                out = ref(torch.tensor([ids]), output_hidden_states=True)
            want = out.logits[0].numpy()
            self.assertEqual(cfg['tied'], tied)
            self.assertLess(np.abs(got - want).max(), 2e-3 * np.abs(want).max(), 'logits')
            self.assertTrue(np.allclose(h, out.hidden_states[-1][0].numpy(), atol=2e-3), 'hidden')
            # the cache, in numpy, gives the same as all at once
            c = mine.new_cache()
            mine.forward(ids[:4], c)
            last = mine.forward(ids[4:], c)[0]
            self.assertTrue(np.allclose(last, got[4:], atol=1e-4))

    def test_tied(self):
        self.check(True)

    def test_untied(self):
        self.check(False)

    def test_lora_is_the_folded_model(self):
        m = tiny()
        qt.snap_embeddings(m)
        loras = qt.add_lora(m, r=4, alpha=8)
        with torch.no_grad():
            for q in loras.values():
                q.B.normal_(0, 0.05)
        ids = torch.tensor([[5, 9, 200, 33]])
        with torch.no_grad():
            a = m(ids).logits
        state = qt.lora_state(loras)
        m2 = tiny()
        qt.snap_embeddings(m2)
        qt.load_lora(m2, state)
        qt.fold(m2)
        qt.hyperion_maths(m2)
        with torch.no_grad():
            b = m2.model(ids).last_hidden_state
            a_h = m.model(ids).last_hidden_state
        self.assertTrue(torch.allclose(a_h, b, atol=1e-4))       # training's int8 forward is the exported model's
        self.assertEqual(a.shape[-1], 300)


class Data(unittest.TestCase):
    def test_practice_conversations(self):
        from phaethon.chat import parse, training_pairs
        from train_phaethon import make_data
        with tempfile.TemporaryDirectory() as d:
            make_data.main(['--out', d, '--money', '3', '--tables', '2', '--company', '2', '--deliveries', '1', '--home', '1', '--missing', '1'])
            rows = [json.loads(line) for line in open(os.path.join(d, 'tools.jsonl'))]
        self.assertEqual(len(rows), 10)
        for r in rows:
            pairs = training_pairs(r['messages'], r['tools'], r['think'])
            self.assertTrue(pairs)
            for prompt, target in pairs:
                self.assertTrue(prompt.endswith('<|im_start|>assistant\n' + ('' if r['think'] else '<think>\n\n</think>\n\n')))
                self.assertTrue(target.endswith('<|im_end|>'))
            calls = [c for m in r['messages'] if m['role'] == 'assistant' for c in (m.get('tool_calls') or [])]
            tools = [m['content'] for m in r['messages'] if m['role'] == 'tool']
            self.assertEqual(len(calls), len(tools))
            self.assertFalse(any(t.startswith('error') for t in tools), tools)
        self.assertEqual(make_data.number_words('What do I pay?', '1234.5'), '$1,234.50')
        self.assertEqual(make_data.number_words('How many months will it take?', '36'), '36')
        self.assertEqual(make_data.number_words('By what percent did it change?', '-12.5'), '-12.5%')


class Template(unittest.TestCase):
    def test_the_same_as_qwen3s_own(self):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')
        except Exception as e:                                  # no network: nothing to compare with
            self.skipTest('no Qwen3 tokenizer here (%s)' % type(e).__name__)
        from phaethon.chat import render
        from phaethon.tools import CALC, LOOK
        mine = [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'What is 2+3?'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'calc', 'arguments': {'program': '2+3'}}]},
                {'role': 'tool', 'content': '5'}]
        theirs = mine[:2] + [{'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': {'name': 'calc', 'arguments': {'program': '2+3'}}}]},
                             {'role': 'tool', 'content': '5'}]
        for think in (False, True):
            want = tok.apply_chat_template(theirs, tools=[LOOK, CALC], tokenize=False, add_generation_prompt=True, enable_thinking=think)
            self.assertEqual(render(mine, [LOOK, CALC], think), want)


if __name__ == '__main__':
    unittest.main()
