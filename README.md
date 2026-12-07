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

1. **Make an account** at runpod.io and add **$25** of credit (both models on one A100 take about 6 hours; if
   the credit runs out, RunPod stops the pod, and the training with it).
2. **Start a pod.** Go to *Pods* → *Deploy*:
   - **Pod name:** anything, like `hyperion-training`.
   - **GPU:** an **A100 SXM** (80 GB) or A100 PCIe, **1** of them. Kepler and Phaethon both train on it at once.
   - **Template:** RunPod's **PyTorch** (any 2.x is fine).
   - **Storage:** where it says "Nothing mounted at the template's path", click **Add volume** and give the
     pod's own volume **60 GB** at `/workspace` (not a network volume: you won't need one).
   - **Deploy Pod.**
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
5. **Open the studio:**
   ```
   python3 studio.py --price 2.19
   ```
   (Put in what your pod costs an hour; RunPod shows it. It's only for the "so far" figure.)
   It fills the terminal with a card for Kepler and a card for Phaethon, how the GPU is doing, and what's
   ready to save. Press **a** to start both (or choose one with ← → and press **s**).

   | Key | Does |
   | --- | --- |
   | ← → | choose Kepler or Phaethon |
   | s / a | start the chosen one / start both (after a stop, it carries on from its last save) |
   | x | stop the chosen one (it asks first) |
   | l | its whole log (l again to go back) |
   | u | save the finished models to Hugging Face, in a private repo |
   | q | close the studio: **training carries on**; open it again any time with `python3 studio.py` |

   Each card shows the step it's on, a progress bar, how long is left, the loss, and the number that
   matters most (Kepler: how many questions it gets exactly right; Phaethon, at the end: how often it's right
   with one answer and with best-of-4), with little graphs of how they've moved. Phaethon's five steps
   (practice data, everyday answers, learning, export, verifier) light up as each one finishes.
6. **Save them to Hugging Face** (instead of downloading 2 GB to your computer). When the "Ready to save" box
   lists the files, press **u**. The first time, it asks for a token: on huggingface.co, click your picture →
   **Settings** → **Access Tokens** → **Create new token**, type **Write**, copy it and paste it into the
   studio (it shows dots), then press Enter twice (the second Enter saves to `YOURNAME/hyperion-models`, a
   private repo). It says when every file is saved.
7. **Stop paying.** On RunPod's *Pods* page, click the square (stop), then the bin (terminate). Terminating
   deletes the pod's files, so save first.
8. **Later, on any computer**, get the files back from Hugging Face:
   ```
   python3 -m pip install -U huggingface_hub
   hf auth login
   hf download YOURNAME/hyperion-models --local-dir hyperion-models
   ```
   then put `kepler/kepler.hyp.npz` in Kepler's `runs/kepler/` as `best.npz`, and the `phaethon/` files
   in Phaethon's `runs/phaethon/`.

Without the studio, the same things by hand: `nohup python3 train_kepler/train_torch.py > logs/kepler.log 2>&1 &`
and `nohup python3 train_phaethon/all.py > logs/phaethon.log 2>&1 &` (all.py runs Phaethon's five steps and
carries on where it got to), then `tail -f logs/phaethon.log`.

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

- `studio.py`: start, watch and save everything from one screen
- `setup.sh`, `requirements.txt`: getting ready
- `common/hyperion_quant.py`: Hyperion's int8 maths in PyTorch; `common/paths.py`: finding the model repos
- `train_kepler/`: Kepler in PyTorch (`model_torch.py`) and its training (`train_torch.py`)
- `common/status.py`: how a run is going, in a small file the studio reads (out/status/)
- `train_phaethon/`: `all.py` (the five steps in order), `make_data.py`, `distill.py`, `sft.py`, `export.py`, `verifier.py`, and `qwen_torch.py`
  (LoRA with Hyperion's maths, folding, export)
- `train_hermes/train_es.py`, `train_orion/train_es.py`: their learning, over every core
- `SPEC.md`: the exact settings
