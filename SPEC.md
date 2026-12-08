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

## The lines (`common/lines.py`)

Everything above is **Primal** (the default; files in `out/`). `HYPERION_LINE=nyx` (or `studio.py --line nyx`)
makes every script take **Nyx**'s settings instead, and keep its files in `out-nyx/` (status in
`out-nyx/status/`, logs as `logs/nyx-*.log`). Only what's different:

| | Primal | Nyx |
|---|---|---|
| Pod | one A100 SXM 80 GB, about 5-6 h | one H200 141 GB, about 12-15 h; 300 GB volume |
| Kepler | `base.json`, 14.3M; 30,000 steps, batch 128, lr 3e-4, 500 warm-up, checked every 1,000 | `nyx.json`: width 640, 10 heads, 12 layers, MLP 2,560, context 384 (59M); 60,000 steps, batch 192, lr 2.5e-4, 1,500 warm-up, checked every 2,000; **fast int8**: the int8 values (exact in bfloat16) multiplied on the bfloat16 tensor cores and added up in float32 (`torch.mm`/`bmm` with `out_dtype`, PyTorch 2.12 and newer; older ones do it in float32), the scales applied after: the same numbers as float32 int8 maths (tested) |
| Kepler's trader | 32 wide, 300 generations, 240 markets, 24 a generation, 12 pairs | 96 wide, 900 generations, 720 markets, 48 a generation, 32 pairs |
| Hermes | 5 skills, Hermes's own sizes (64×64; lander 32×32); 600 generations, 16 pairs, 24 worlds, σ 0.05, Adam 0.03 | 7 skills (adds `ev` and `building`), 128×128 (lander 64×64); 1,200 generations, 24 pairs, 32 worlds, σ 0.04, Adam 0.02; wider worlds (below); lander wind 1.0 |
| Orion routes | 32 wide, 600 generations, 24 pairs, 20 stops | 96 wide, 1,200 generations, 32 pairs, 25 stops |
| Orion crews | 32 wide, 300 generations, 24 pairs, made-up days of 2-6 people and 10-35 jobs | 96 wide, 600 generations, 32 pairs; a quarter of the days company-sized: 8-30 people, 40-200 jobs (the 64 check days too) |
| Phaethon | Qwen3-1.7B; LoRA r32 α64; data 4,000 / 4,000 / 4,000 / 1,000 / 500 / 500, 20% thinking; distill 6,000 by the base model; micro-batch 8 × 4; up to 2,048 tokens; verifier on 2,000 questions (500 held) | Qwen3-8B; LoRA r64 α128; data 12,000 / 12,000 / 12,000 / 3,000 / 1,500 / 1,500, 30% thinking, **plus** 3,000 crews' days (half re-planned), 1,500 charging (30% fleets), 1,500 buildings, 1,000 portfolios; distill 12,000 answered by the teacher (Qwen3.8-27B bf16 through vLLM at 50% of the GPU, 32 at once, thinking off, plain answers only); micro-batch 4 × 8; up to 3,072 tokens; verifier on 1,200 (300 held); also an API copy (`phaethon/hf/`: every Linear on the int8 grid, saved as bfloat16 safetensors for vLLM) |
| Phaethon Code | Qwen3.8-27B, not trained | learns: MBPP's 974 tasks as projects (a stub and its tests); 2 attempts each by the brain (Qwen3.8-27B bf16, temperature 0.7); kept only if the tests pass unchanged; LoRA r32 α64 on every Linear of the language model (not the vision parts), lr 1e-4, 2 passes, 16 a step, up to 12,288 tokens, loss only on its own turns; then served with the LoRA (`--enable-lora`, model `phaethon-code`) |
| Hugging Face | `hyperion-models` | `hyperion-nyx`, `phaethon-nyx` (the API copy), `phaethon-code-nyx` (the LoRA) |

Nyx's wider worlds (each world's setting drawn from the range):

| Skill | Settings |
|---|---|
| home | mean_out -15-38 °C, swing 2-11, tau 6-24 h, cap 1.2-3.4, peak $0.24-0.60 |
| battery | soc 5-95%, peak_sun 0.3-9 kW, base 0.2-1.2, evening 1-4.5, peak $0.25-0.65, sell $0.02-0.12 |
| sorting | damaged 2-20%, fragile 5-35%, no label 1-12% |
| ev | arrive 14:00-23:00, leave 5:00-10:00, soc 5-70%, cap 30-135 kWh, peak $0.25-0.70, night $0.04-0.20 |
| building | mean_out -15-38 °C, swing 2-12, size 20-600 kW, people 20-100%, peak $0.12-0.55, demand $0.20-2.00/kW |

## The API (`serve/`)

`serve/handler.py` is a RunPod Serverless worker (CPU is enough) for Kepler, Hermes and Orion of every line and
the sim; its files come from the Hugging Face repos above. The same limits for everyone, sized for a company:

| | Most |
|---|---|
| jobs in a plan or re-plan | 1,000 (and 150 people) |
| rows to decide at once (`decide`) | 100,000 |
| cars or buildings in a fleet (`hermes` with `fleet`) | 5,000 |
| markets in a portfolio | 20 (each up to 20,000 days) |
| rows in a table (`ask`) | 250,000 |
| requests in a batch | 50 |

Orion fits in left-out jobs by re-timing only the person a try changes and whoever waits on their jobs (the same
plan as re-timing everyone): 150 people and 1,000 jobs plan in about 15 s.
Phaethon-Nyx and Phaethon-Code-Nyx run on RunPod's vLLM workers (`serve/README.md`).
