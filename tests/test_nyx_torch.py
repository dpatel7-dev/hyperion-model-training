"""Nyx's PyTorch parts: the bfloat16 int8 multiply gives the slow way's numbers (and gradients), Kepler-Nyx learns
with it, and Phaethon-Code-Nyx's learning step runs end to end on a tiny Qwen3."""
import json
import os
import sys
import tempfile
import unittest

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from common import hyperion_quant as hq  # noqa: E402


class FastInt8(unittest.TestCase):
    def tearDown(self):
        hq.set_fast(False)

    def both(self, x, w):
        out = []
        for fast in (False, True):
            hq.set_fast(fast)
            xx, ww = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            y = hq.qmm(xx, ww)
            (y * torch.linspace(-1, 1, y.numel()).reshape(y.shape)).sum().backward()
            out.append((y.detach(), xx.grad, ww.grad))
        return out

    def test_the_same_numbers(self):
        g = torch.Generator().manual_seed(0)
        for xs, ws in (((4, 7, 64), (64, 48)), ((2, 3, 5, 16), (2, 3, 16, 5))):     # a layer, and attention's batched multiply
            x, w = torch.randn(*xs, generator=g), torch.randn(*ws, generator=g)
            (y0, gx0, gw0), (y1, gx1, gw1) = self.both(x, w)
            self.assertTrue(torch.allclose(y0, y1, rtol=1e-4, atol=1e-4))            # exact int8 values, added in float32
            self.assertLess(float((gx0 - gx1).norm() / gx0.norm()), 0.02)           # gradients in bfloat16: close
            self.assertLess(float((gw0 - gw1).norm() / gw0.norm()), 0.02)

    def test_kepler_nyx_learns_with_it(self):
        from common.paths import repo
        repo('kepler')
        from train_kepler.model_torch import KeplerTorch
        from kepler import tasks
        cfg = {'ctx': 32, 'dim': 32, 'heads': 2, 'layers': 2, 'ff': 64, 'vocab': len(tasks.CHARS)}
        hq.set_fast(True)
        torch.manual_seed(0)
        m = KeplerTorch(cfg, seed=0)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        x = torch.randint(0, cfg['vocab'], (8, 32))
        first = None
        for _ in range(30):
            loss = torch.nn.functional.cross_entropy(m(x)[:, :-1].reshape(-1, cfg['vocab']), x[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = first or float(loss)
        self.assertLess(float(loss), first * 0.8)


class CodeLearns(unittest.TestCase):
    def test_learning_from_passed_attempts(self):
        try:
            import peft  # noqa: F401
            from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
            tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
        except Exception as e:                       # (no peft, or no tokenizer to download here)
            self.skipTest('%s: %s' % (type(e).__name__, e))
        from train_code import learn
        cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=8, max_position_embeddings=512, tie_word_embeddings=True)
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, 'base')
            Qwen3ForCausalLM(cfg).save_pretrained(base)
            tok.save_pretrained(base)
            tools = [{'type': 'function', 'function': {'name': 'write_file', 'description': 'write a file',
                                                       'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}]
            conv = [{'role': 'system', 'content': 'You are Phaethon Code.'}, {'role': 'user', 'content': 'Add two numbers.'},
                    {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function',
                                                                       'function': {'name': 'write_file', 'arguments': {'path': 'solution.py'}}}]},
                    {'role': 'tool', 'tool_call_id': 'c1', 'name': 'write_file', 'content': 'wrote solution.py'},
                    {'role': 'assistant', 'content': 'Done: the tests pass.'}]
            ids, keep = learn.example(tok, {'tools': tools, 'messages': conv}, 4096)
            text = tok.decode([i for i, k in zip(ids, keep) if k])
            self.assertIn('Done: the tests pass.', text)                              # it learns its own words...
            self.assertIn('write_file', text)                                         # ...and its own tool calls,
            self.assertNotIn('Add two numbers', text)                                 # never the task
            self.assertNotIn('wrote solution.py', text)                               # or what the tools said back
            with open(os.path.join(d, 'practice.jsonl'), 'w') as f:
                for _ in range(4):
                    f.write(json.dumps({'id': '0001', 'tools': tools, 'messages': conv}) + '\n')
            from common import status as S
            old, S.ROOT = S.ROOT, os.path.join(d, 'status')
            try:
                learn.main(['--base', base, '--out', d, '--accum', '2', '--epochs', '1', '--rank', '4', '--alpha', '8'])
            finally:
                S.ROOT = old
            self.assertTrue(os.path.exists(os.path.join(d, 'lora', 'adapter_config.json')))
            with open(os.path.join(d, 'lora', 'adapter_config.json')) as f:
                self.assertEqual(json.load(f)['r'], 4)


if __name__ == '__main__':
    unittest.main()
