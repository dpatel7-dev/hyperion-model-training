# hyperion-model-training: the exact settings

## Hyperion's int8 maths (`common/hyperion_quant.py`)

Every multiply x @ W: x rounded to int8 with one scale per row, W with one scale per column; scale = max|·| / 127
(1 if all zero); round half to even; clamp to ±127. Gradients pass straight through the rounding. The same
rounding as `hyperion_engine.quantize` (the tests check it number for number).

## Kepler (`train_kepler/`)

| | |
|---|---|
| Model | Kepler's `configs/base.json`: width 384, 6 heads, 8 layers, MLP 1,536, context 288, 99 letters: 14,348,928 weights |
| Same as numpy | the same shapes, the same start (the same random numbers), every multiply (attention's too) with int8 maths |
| Data | fresh every step: money, tables, a company's books (Kepler's `kepler/jobs.py`), made in 8 worker processes |
| Optimiser | AdamW, betas 0.9 / 0.98, weight decay 0.01, gradient clip 1.0 |
| Learning rate | 3e-4; 500 warm-up steps; cosine down to 10% |
| Batch, steps | 128 sequences; 30,000 steps (about 1.1 billion letters) |
| Checked | every 1,000 steps: 64 new questions, greedy; right = the program gives exactly the right answer |
| Out | `out/kepler/kepler.hyp.npz`: `qkv`, `o`, `up`, `down`, `head` as int8 + `.s` (float32 per column); `tok`, `pos`, norms float32; `__cfg__`, `__extra__` |
| GPU | RTX 4090 (24 GB), TF32 |

### Kepler's trading base (`train_kepler/trading_base.py`, after the learning, on the CPU)

The same learning as Kepler's own `trade.py base` (see Kepler's SPEC: the network, the made-up markets, the
score), run twice: `trader-base.npz` (out, half, all in) and `trader-base-short.npz` (also half and all short).

| | |
|---|---|
| Markets | 240 made-up ones to learn from, 500 traded days each (+200 warm-up); 48 others to check on |
| Each generation | 24 markets; 12 pairs; σ 0.04; Adam 0.01; held as softmax(scores / 0.5) while learning |
| Generations | 300 each; checked every 10, the best saved (+ `-last.npz` to carry on) |
| Measured | 44-45 s each on one CPU. On the 48 check markets: holding only +12.0% a year, worst drop 14%; able to short +12.7%, worst drop 18%; buying and holding +8.3%, 26% |

## Phaethon (`train_phaethon/`)

| Step | Settings |
|---|---|
| `make_data.py` | 4,000 money, 4,000 tables, 4,000 company books (look → calc → answer), 1,000 deliveries (Orion), 500 home heating (Hermes), 500 "there's no such column"; 20% with thinking on; tools offered: look and calc always, the others 30% of the time (and always when needed) |
| `distill.py` | 6,000 Dolly-15k prompts (CC BY-SA 3.0) answered by the base model with Phaethon's system message and tools (temperature 0.7, top-p 0.8, top-k 20, up to 512 tokens); only whole, plain answers kept |
| `sft.py` | LoRA rank 32, α 64 on q, k, v, o, gate, up, down in every layer (34.9 million weights for the 1.7B); forward pass with (W + 2·B·A) and the input in int8; the embedding (and tied output) put on the int8 grid first; the output in int8 maths too; AdamW, learning rate 1e-4, 3% warm-up then cosine to 0; 1 pass; 8 a micro-batch × 4 = 32; up to 2,048 tokens; bfloat16 with gradient checkpointing; loss only on Phaethon's turns, each turn trained with exactly the prompt it'll have when answering |
| `export.py` | LoRA folded in (float32), every Linear int8 per column, the embedding int8 per row, norms float32; `tokenizer.json` |
| `verifier.py` | the exported model loaded back into PyTorch exactly, with int8 maths everywhere; 2,000 new questions × 4 answers (temperature 0.7, real tool calls, up to 4 rounds); right = every number of the right answer appears (to the cent); hidden state at the end of each answer; the verifier (hidden → 64 → 1) trained 2,000 steps on 1,500 questions; measured on the other 500: one answer, and best-of-4 with the verifier and the vote |

| GPU | 1.7B | 4B |
|---|---|---|
| A100 80 GB | about 4-5 h in all | about 8-10 h |

## Hermes (`train_hermes/train_es.py`) and Orion (`train_orion/train_es.py`)

The same learning as their own `train.py` (Hermes: copy the rule, then evolution strategies; Orion: evolution
strategies), with the crowd's evaluations spread over a process pool.

| | Hermes (each skill) | Orion: routes | Orion: crews (`--kind crew`) |
|---|---|---|---|
| Generations | 600 | 600 | 300 |
| Crowd | 16 pairs, 24 worlds each | 24 pairs, 48 maps each | 24 pairs, 48 made-up days each |
| Nudge, step | σ 0.05, Adam 0.03 | σ 0.05, Adam 0.02 | σ 0.03, Adam 0.004 |
| Checked | | every 25 generations, 128 maps | every 10 generations, 64 days, against the plain rule |
| Out | `out/hermes/hermes-SKILL.npz` (+ `.es.npz`) | `out/orion/orion.npz` (+ `.es.npz`) | `out/orion/crew.npz` (+ `.es.npz`) |

In the studio, Orion's `all.py` runs routes and then crews, on all the pod's cores but 6 (left for Kepler's and
Phaethon's helper processes).
