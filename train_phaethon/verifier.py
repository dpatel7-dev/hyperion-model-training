"""Phaethon's verifier, and how well Phaethon does, measured on Phaethon exactly as exported (Hyperion's int8 maths).

    python3 train_phaethon/verifier.py                  # ~45 min on one A100

1. 2,000 new questions with known answers (money, tables, a company's books: Kepler's practice questions).
2. Phaethon answers each one 4 times (temperature 0.7), with real tool calls.
3. Each answer is marked right if it has the right number(s) in it.
4. The hidden state where each answer ends -> the verifier learns right from wrong (the first 1,500 questions).
5. On the other 500: how often a single answer is right, and how often best-of-4 (the verifier and the vote) is.

Writes out/phaethon/verifier.npz and out/phaethon/report.json.
"""
import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.paths import repo  # noqa: E402
from common import lines  # noqa: E402
from common.status import PHAETHON_STAGES, Status  # noqa: E402

repo('kepler')
repo('phaethon')
import hyperion_engine  # noqa: E402
from kepler import calc, jobs  # noqa: E402
from phaethon.agent import SYSTEM, key  # noqa: E402
from phaethon.chat import parse, render  # noqa: E402
from phaethon.tools import CALC, LOOK, Tools  # noqa: E402
from phaethon.verify import Verifier, last_turn  # noqa: E402
from train_phaethon.make_data import write_table  # noqa: E402
from train_phaethon.qwen_torch import hyperion_maths, load_hyp  # noqa: E402

NUM = re.compile(r'-?\d[\d,]*(?:\.\d+)?')


def numbers(text):
    return [float(n.replace(',', '')) for n in NUM.findall(text.replace('$', ''))]


def right(answer, expected):
    """Every number in the right answer is in Phaethon's (to the cent)."""
    got = numbers(answer)
    want = numbers(expected) if '\n' in expected or ': ' in expected else numbers(expected)[-1:]
    return bool(want) and all(any(abs(g - w) <= max(0.005, 1e-6 * abs(w)) for g in got) for w in want)


def questions(n, root, seed):
    r = random.Random(seed)
    out = []
    for k in range(n):
        job = jobs.JOBS[k % len(jobs.JOBS)]
        ctx, q, p, table = jobs.example(r, job)
        if job == 'money':
            out.append((q, calc.show(calc.run(p))))
            continue
        rel = 'tables/check_%d.csv' % k
        write_table(table, os.path.join(root, rel))
        out.append(('In %s, %s' % (rel, q[0].lower() + q[1:]), calc.show(calc.run(p, table))))
    return out


def answer_all(model, tok, convs, tools, specs, rounds=4, batch=64, most=200, status=None):
    """Every conversation answered, tools and all, in batches. Changes convs in place."""
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    todo = list(range(len(convs)))
    for r in range(rounds):
        if not todo:
            break
        finished = len(convs) - len(todo)
        nxt = []
        for at in range(0, len(todo), batch):
            idx = todo[at:at + batch]
            enc = tok([render(convs[i], specs) for i in idx], return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=most, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                     eos_token_id=[im_end, tok.eos_token_id], pad_token_id=tok.pad_token_id,
                                     stop_strings=['</tool_call>'], tokenizer=tok)
            for i, ids in zip(idx, gen[:, enc['input_ids'].shape[1]:]):
                text = tok.decode(ids, skip_special_tokens=False).split('<|im_end|>')[0].replace(tok.pad_token, '')
                reasoning, said, calls, bad = parse(text)
                convs[i].append({'role': 'assistant', 'content': said, 'tool_calls': calls})
                if calls:
                    for c in calls:
                        convs[i].append({'role': 'tool', 'content': tools.run(c['name'], c['arguments'])})
                    nxt.append(i)
            if status:                            # answers finished: before this round, plus this round's that need no more
                status.update(step=finished + at + len(idx) - len(nxt), note='answering, round %d of up to %d' % (r + 1, rounds))
        todo = nxt


def ends(model, tok, convs, specs, batch=16):
    """The hidden state at the end of each conversation's last answer (as Phaethon had it when it wrote it)."""
    rows = []
    for c in convs:
        prompt, said = last_turn(c, specs)
        rows.append(tok(prompt + said, add_special_tokens=False)['input_ids'])
    out = []
    for at in range(0, len(rows), batch):
        part = rows[at:at + batch]
        T = max(len(r) for r in part)
        x = torch.full((len(part), T), tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(part), T), dtype=torch.long)
        for j, r in enumerate(part):
            x[j, :len(r)] = torch.tensor(r)
            m[j, :len(r)] = 1
        with torch.no_grad():
            h = model.model(input_ids=x.to(model.device), attention_mask=m.to(model.device)).last_hidden_state
        out += [h[j, len(r) - 1].float().cpu().numpy() for j, r in enumerate(part)]
    return np.array(out, np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=lines.out('phaethon'))
    ap.add_argument('--questions', type=int, default=lines.settings('phaethon')['questions'])
    ap.add_argument('--tries', type=int, default=4)
    ap.add_argument('--held', type=int, default=lines.settings('phaethon')['held'], help='questions kept back to measure on')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=777)
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hyp = os.path.join(args.out, 'phaethon.hyp.npz')
    base = json.loads(str(np.load(hyp, allow_pickle=False)['__extra__']))['base']
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = '<|endoftext|>'
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32).to(dev)
    hyperion_maths(load_hyp(model, hyp))
    model.eval()
    root = os.path.join(args.out, 'verify')
    os.makedirs(os.path.join(root, 'tables'), exist_ok=True)
    tools = Tools(root)
    specs = [LOOK, CALC]
    qs = questions(args.questions, root, args.seed)
    convs = [[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': q}] for q, _ in qs for _ in range(args.tries)]
    t0 = time.time()
    status = Status('phaethon', PHAETHON_STAGES)
    status.stage('verifier', total=len(convs), unit='answers')
    answer_all(model, tok, convs, tools, specs, status=status)
    status.update(step=len(convs), note='the verifier is learning right from wrong', force=True)
    print('%d answers in %.0f min' % (len(convs), (time.time() - t0) / 60), flush=True)
    finals = [c[-1]['content'] if c[-1]['role'] == 'assistant' else '' for c in convs]
    y = np.array([right(a, qs[i // args.tries][1]) for i, a in enumerate(finals)], np.float32)
    tok.padding_side = 'right'
    H = ends(model, tok, convs, specs)
    cut = (args.questions - args.held) * args.tries
    v = Verifier(H.shape[1])
    v.train(hyperion_engine.Engine('float'), H[:cut], y[:cut], steps=args.steps, lr=1e-3, log=print)
    p = v.score(hyperion_engine.Engine('float'), H[cut:])
    one, best = [], []
    for q in range(args.held):
        s = slice(q * args.tries, (q + 1) * args.tries)
        ys, ps, texts = y[cut:][s], p[s], finals[cut:][s]
        one.append(ys[0])
        votes = {}
        for t, pp in zip(texts, ps):
            votes[key(t)] = votes.get(key(t), 0) + pp
        win = max(votes, key=votes.get)
        pick = max((k for k in range(args.tries) if key(texts[k]) == win), key=lambda k: ps[k])
        best.append(ys[pick])
    agree = float(((p > 0.5) == (y[cut:] > 0.5)).mean())
    report = {'questions': args.questions, 'tries': args.tries, 'right, one answer': float(np.mean(one)),
              'right, best of %d' % args.tries: float(np.mean(best)), 'verifier agrees': agree,
              'answers right in training': float(y[:cut].mean())}
    v.save(os.path.join(args.out, 'verifier.npz'), {'base': base, **report})
    json.dump(report, open(os.path.join(args.out, 'report.json'), 'w'), indent=1)
    print('On %d new questions: one answer right %.0f%%; best of %d (verifier + vote) right %.0f%%; the verifier agrees '
          'with the marks %.0f%% of the time.' % (args.held, 100 * np.mean(one), args.tries, 100 * np.mean(best), 100 * agree))
    print('wrote %s and report.json' % os.path.join(args.out, 'verifier.npz'))
    status.metric('right, best of %d' % args.tries, float(np.mean(best)), '%d%%' % round(100 * np.mean(best)))
    status.done('one answer right %d%% · best of %d right %d%%' % (round(100 * np.mean(one)), args.tries, round(100 * np.mean(best))))


if __name__ == '__main__':
    main()
