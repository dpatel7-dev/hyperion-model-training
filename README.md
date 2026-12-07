# hyperion-model-training

This is where Hyperion's models get their **base training**, on computers much faster than the Arty: Kepler and
Phaethon on a rented GPU (RunPod), Hermes and Orion on any computer with a few cores. Each model then goes back to
its own folder and is **specialised on Hyperion** (on the Arty, with your own data), which is the part only
Hyperion does.

| Model | Trained here on | Time | Cost | You get | Then, on the Arty |
|---|---|---|---|---|---|
| Kepler (14.3M weights) | 1 × RTX 4090 | about 2-3 h | about $1-3 | `out/kepler/kepler.hyp.npz` | `specialize.py --csv yours.csv --backend board` |
| Phaethon (1.7B, Qwen3) | 1 × A100 80 GB | about 4-5 h | about $6-10 | `out/phaethon/phaethon.hyp.npz`, `tokenizer.json`, `verifier.npz` | `specialize.py --backend board` (your /good and /bad marks) |
| Hermes (each skill) | any computer (no GPU) | 30-60 min a skill | free on yours | `out/hermes/hermes-home.npz` (etc.) | `train.py --skill home --resume --backend board --like my-home.json` |
| Orion | any computer (no GPU) | about 15 min | free on yours | `out/orion/orion.npz` | `train.py --resume --backend board --places my-stops.csv` |

Prices are RunPod's listed rates when this was written (an RTX 4090 from about $0.34 an hour, an A100 80 GB from about $1.19 an
hour on "Community Cloud"; a bit more on "Secure Cloud"). They change, so check before you start.

Everything here trains the way Hyperion computes: every multiply rounds its inputs to int8 (a scale per row) and
its weights to int8 (a scale per column), so the weights you download are exactly the ones the chip uses.

**Before you start:** merge the pull requests in Kepler, Hermes and Orion (this uses their newest versions).

## Step by step: Kepler and Phaethon on RunPod

1. **Make an account** at runpod.io and add some credit ($15 covers both models, with room to spare).
2. **Start a pod.** Go to *Pods* → *Deploy*. Pick the GPU (an **RTX 4090** for Kepler, an **A100 80GB** for
   Phaethon, or the A100 for both, one after the other). Choose the template **"RunPod PyTorch"** (any 2.x).
   Click *Edit Template* and set **Container Disk 40 GB** and **Volume Disk 60 GB** (Phaethon needs room for
   Qwen3). Then *Deploy On-Demand*.
3. **Open a terminal.** When the pod says *Running*, click *Connect* → *Jupyter Lab*, then *File* → *New* →
   *Terminal*.
4. **Get everything** (this also gets Kepler, Hermes, Orion and Phaethon):
   ```
   cd /workspace
   git clone https://github.com/dpatel7-dev/hyperion-model-training
   cd hyperion-model-training
   bash setup.sh
   ```
   The last line should say which GPU it found.
5. **Kepler** (keeps going if you close the browser; `tail -f` shows how it's doing, Ctrl+C stops watching):
   ```
   nohup python3 train_kepler/train_torch.py > kepler.log 2>&1 &
   tail -f kepler.log
   ```
   Every 1,000 steps it asks 64 new questions and says how many programs were exactly right. It saves
   `out/kepler/kepler.hyp.npz` whenever it gets more right. If the pod stops, start it again and add `--resume`.
6. **Phaethon**, four steps, one after the other (each one waits for the one before):
   ```
   nohup sh -c "python3 train_phaethon/make_data.py && python3 train_phaethon/distill.py && python3 train_phaethon/sft.py && python3 train_phaethon/export.py && python3 train_phaethon/verifier.py" > phaethon.log 2>&1 &
   tail -f phaethon.log
   ```
   - `make_data.py`: 14,000 practice conversations with real tool calls (a few minutes)
   - `distill.py`: 6,000 everyday answers from Qwen3 itself, so it keeps what it knew (about 30 min)
   - `sft.py`: the learning (about 2.5-3 h); it prints the loss and how long is left
   - `export.py`: Phaethon in int8 for Hyperion (a few minutes)
   - `verifier.py`: Phaethon answers 2,000 new questions, 4 times each; the verifier learns; and it says how
     often Phaethon is right on its own and with best-of-4 (about 45 min)

   For the bigger Phaethon, put `--base Qwen/Qwen3-4B` after `distill.py` and `sft.py` (about twice as long).
7. **Download what you made.** In Jupyter Lab's file list (left), open `hyperion-model-training/out/`, right-click
   each file, *Download*:
   - `out/kepler/kepler.hyp.npz` → put it in Kepler's `runs/kepler/` and rename it `best.npz`
   - `out/phaethon/phaethon.hyp.npz`, `tokenizer.json`, `verifier.npz` → Phaethon's `runs/phaethon/`
8. **Stop paying.** Back in RunPod's *Pods* page, click the square (stop), then the bin (terminate). A stopped
   pod's disk still costs a little; a terminated one costs nothing (and its files are gone, so download first).

## Step by step: Hermes and Orion (on your own computer)

They don't need a GPU: every core you have helps.
```
git clone https://github.com/dpatel7-dev/hyperion-model-training
cd hyperion-model-training
bash setup.sh                                  # (on Windows: run it in Git Bash, or clone the four repos by hand)
python3 train_orion/train_es.py                # about 15 min
python3 train_hermes/train_es.py --skill all   # every skill, one after the other (a few hours in all)
python3 train_hermes/train_es.py --skill home --like ../Hermes/examples/my-home.json    # one skill, like your home
```
Then copy `out/orion/orion.npz` (and its `.es.npz`) into Orion's `runs/orion/`, and `out/hermes/hermes-*.npz`
(with their `.es.npz`) into Hermes's `runs/hermes/`. Each model's own `train.py --resume` carries on from them,
on the Arty.

## Checking it works

```
python3 -m unittest discover -s tests -v
```
The tests run on an ordinary computer (no GPU) with tiny models: Kepler in PyTorch gives the same numbers as
Kepler's own numpy code (before and after export), Qwen3 in PyTorch gives the same numbers as Phaethon's numpy
Qwen3 once exported, the int8-aware LoRA is exactly the folded model, the practice conversations are real, and
Phaethon writes conversations exactly as Qwen3's own chat template does. GitHub runs them after every push.

## The files

- `setup.sh`, `requirements.txt`: getting ready
- `common/hyperion_quant.py`: Hyperion's int8 maths in PyTorch; `common/paths.py`: finding the model repos
- `train_kepler/`: Kepler in PyTorch (`model_torch.py`) and its training (`train_torch.py`)
- `train_phaethon/`: `make_data.py`, `distill.py`, `sft.py`, `export.py`, `verifier.py`, and `qwen_torch.py`
  (LoRA with Hyperion's maths, folding, export)
- `train_hermes/train_es.py`, `train_orion/train_es.py`: their learning, over every core
- `SPEC.md`: the exact settings
