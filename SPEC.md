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

In the studio, Orion's `all.py` runs routes and then crews, and Hermes's `all.py` runs home, battery, robot,
sorting and lander in turn (each `--resume`, so a stop carries on). Each gets half of the pod's cores but 6 (the 6
are left for Kepler's and Phaethon's helper processes). Measured on 2 cores, a generation takes about 3 s for
the robot, 0.9 s for home and less for the others: 600 generations of all five is about an hour on 5 cores.

## Phaethon Code's brain (`tools/code_brain.py`)

Not trained. When started (from the studio, or by hand) it waits while Kepler or Phaethon is training (their
status says running and their process is alive) or while more than 4 GB of GPU memory is in use, checking every
20 s. Then it runs Phaethon Code's `serve.sh`, which installs vLLM (once, into `/workspace/vllm-env`), downloads
Qwen3.8-27B (bf16 on an A100, about 58 GB; FP8 on an H100 or newer, about 32 GB, into `/workspace/hf`) and
serves it on 127.0.0.1:8000, then says it's ready. The card shows ready while the brain's process
(`Phaetheon-Code/logs/brain.pid`) is alive; stopping it runs `serve.sh stop`. It needs about 75 GB of free disk.

## The studio

Cards for Kepler, Phaethon, Orion, Hermes and Phaethon Code (3 across from 120 columns, 2 from 80, else 1; 11
rows tall, 10 when that leaves room for the log). The menu (m): start everything, start everything from scratch
(stops the training, moves `out/kepler`, `out/phaethon`, `out/orion` and `out/hermes` to `out/old-TIME/`,
forgets their status, starts everything), start or stop the chosen one, stop everything, its log, save, and
the settings kept in `out/status/studio.json` (the price an hour, Phaethon's base: Qwen3-1.7B or Qwen3-4B, the
Hugging Face repo). While it's open, the studio draws through its own copy of the terminal, and anything else
that would print (a library's progress bars or warnings) goes to `logs/studio.log`.

Saving (u): Hugging Face's progress bars and messages are switched off, and the saving runs in the background,
file by file, shown in a box in the studio. Saving by itself (`--autosave`, or the menu; kept in studio.json)
runs `tools/autosave.py` in the background (its own session, so it outlives the studio): every 60 s it saves the
files of each model whose status is done and that aren't saved unchanged already, writes how it's going to
`out/status/save.json` (the studio draws it), and stops once it has seen training going and none is left. The token is checked (`whoami`) before it's kept, in Hugging Face's
usual place (mode 600). A file whose size and time haven't changed since it was last saved to that repo
(`out/status/uploaded.json`) is skipped.
