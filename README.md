# hyperion-model-training

This is where Hyperion's models get their **base training**, on computers much faster than the Arty: Kepler,
Phaethon and Orion on a rented GPU pod (RunPod), and Hermes on any computer with a few cores. Each model then goes back to
its own folder and is **specialised on Hyperion** (on the Arty, with your own data), which is the part only
Hyperion does.

| Model | Trained here on | Time | Cost | You get | Then, on the Arty |
|---|---|---|---|---|---|
| Kepler (14.3M weights) | 1 × RTX 4090 | about 2-3 h | about $1-3 | `out/kepler/kepler.hyp.npz` | `specialize.py --csv yours.csv --backend board` |
| Kepler's trading base (656 weights) | the pod's CPU, after Kepler | 2 min | nothing extra | `out/kepler/trader-base.npz`, `trader-base-short.npz` | `trade.py learn your-prices.csv --backend board` |
| Phaethon (1.7B, Qwen3) | 1 × A100 80 GB | about 4-5 h | about $6-10 | `out/phaethon/phaethon.hyp.npz`, `tokenizer.json`, `verifier.npz` | `specialize.py --backend board` (your /good and /bad marks) |
| Hermes (each skill) | any computer (no GPU) | 30-60 min a skill | free on yours | `out/hermes/hermes-home.npz` (etc.) | `train.py --skill home --resume --backend board --like my-home.json` |
| Orion (routes, then crews) | the pod's CPU cores, alongside the others | about an hour | nothing extra | `out/orion/orion.npz`, `crew.npz` | `train.py --resume --backend board --places my-stops.csv` |

Prices are RunPod's listed rates when this was written (an RTX 4090 from about $0.34 an hour, an A100 80 GB from about $1.19 an
hour on "Community Cloud"; a bit more on "Secure Cloud"). They change, so check before you start.

Everything here trains the way Hyperion computes: every multiply rounds its inputs to int8 (a scale per row) and
its weights to int8 (a scale per column), so the weights you download are exactly the ones the chip uses.

**Before you start:** merge the open pull requests in Kepler ("Kepler the quant"), Orion ("Orion for any crew's
day of jobs") and here. This uses their newest versions: without them, Kepler's trading base and Orion's crews
stop with a message saying so.

Phaethon Code (the coding model) isn't trained here: its brain is downloaded ready-made. See its own README.

## Step by step: Kepler, Phaethon and Orion on RunPod

1. **Make an account** at runpod.io and add **$25** of credit (both models on one A100 take about 6 hours; if
   the credit runs out, RunPod stops the pod, and the training with it).
2. **Start a pod.** Go to *Pods* → *Deploy*:
   - **Pod name:** anything, like `hyperion-training`.
   - **GPU:** an **A100 SXM** (80 GB) or A100 PCIe, **1** of them. Kepler and Phaethon both train on it at once,
     and Orion uses the pod's CPU cores at the same time.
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

   **Already have the pod from before** (stopped, not terminated)? Start it, open a terminal, and update
   everything instead:
   ```
   cd /workspace/hyperion-model-training
   git pull
   bash setup.sh
   ```
   (setup.sh updates Kepler, Hermes, Orion and Phaethon too.)
5. **Open the studio:**
   ```
   python3 studio.py --price 2.19
   ```
   (Put in what your pod costs an hour; RunPod shows it. It's only for the "so far" figure.)
   It fills the terminal with a card for Kepler, Phaethon and Orion, how the GPU is doing, and what's ready
   to save. Press **a** to start all three (or choose one with ← → and press **s**).

   | Key | Does |
   | --- | --- |
   | ← → (or 1, 2, 3) | choose Kepler, Phaethon or Orion |
   | s / a | start the chosen one / start all three (after a stop, it carries on from its last save) |
   | x | stop the chosen one (it asks first) |
   | l | its whole log (l again to go back) |
   | u | save the finished models to Hugging Face, in a private repo |
   | q | close the studio: **training carries on**; open it again any time with `python3 studio.py` |

   Each card shows the step it's on, a progress bar, how long is left, the loss, and the number that
   matters most, with little graphs of how they've moved:
   - **Kepler:** how many questions it gets exactly right. Then its trading base, against buying and holding
     on made-up markets.
   - **Phaethon:** at the end, how often it's right with one answer and with best-of-4.
   - **Orion:** how much shorter its routes are than going to the nearest stop, then its crews against the
     plain rule.

   The steps light up as each one finishes: Kepler has two (learning, trading base), Phaethon five (practice
   data, everyday answers, learning, export, verifier) and Orion two (routes, crews).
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
   then put each file where its model looks for it:

   | File | Goes in | As |
   |---|---|---|
   | `kepler/kepler.hyp.npz` | Kepler's `runs/kepler/` | `best.npz` |
   | `kepler/trader-base.npz`, `trader-base-short.npz` | Kepler's `runs/kepler/` | (the same names) |
   | `phaethon/` (all of it) | Phaethon's `runs/phaethon/` | (the same names) |
   | `orion/orion.npz` | Orion's `runs/orion/` | `best.npz` (plan.py uses it), or keep `orion.npz` for `train.py --resume` |
   | `orion/crew.npz` | Orion's `runs/orion/` | `crew.npz` (plan.py jobs uses it) |

Without the studio, the same things by hand: `nohup python3 train_kepler/all.py > logs/kepler.log 2>&1 &`,
`nohup python3 train_phaethon/all.py > logs/phaethon.log 2>&1 &` and `nohup python3 train_orion/all.py > logs/orion.log 2>&1 &`
(each all.py runs its model's steps in order and carries on where it got to), then `tail -f logs/kepler.log`.

## Step by step: Hermes (on your own computer)

It doesn't need a GPU: every core you have helps. (Orion trains in the studio now, but it works here too.)
```
git clone https://github.com/dpatel7-dev/hyperion-model-training
cd hyperion-model-training
bash setup.sh                                  # (on Windows: run it in Git Bash, or clone the four repos by hand)
python3 train_hermes/train_es.py --skill all   # every skill, one after the other (a few hours in all)
python3 train_hermes/train_es.py --skill home --like ../Hermes/examples/my-home.json    # one skill, like your home
```
Then copy `out/hermes/hermes-*.npz`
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
- `train_kepler/`: `all.py` (its two steps in order), Kepler in PyTorch (`model_torch.py`), its training
  (`train_torch.py`), and its trading base (`trading_base.py`)
- `common/status.py`: how a run is going, in a small file the studio reads (out/status/); `common/steps.py`:
  a model's steps in order, carrying on where it got to
- `train_phaethon/`: `all.py` (the five steps in order), `make_data.py`, `distill.py`, `sft.py`, `export.py`, `verifier.py`, and `qwen_torch.py`
  (LoRA with Hyperion's maths, folding, export)
- `train_orion/`: `all.py` (routes, then crews) and `train_es.py` (their learning, over every core)
- `train_hermes/train_es.py`: Hermes's learning, over every core
- `SPEC.md`: the exact settings
