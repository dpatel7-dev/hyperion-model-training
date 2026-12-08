# hyperion-model-training

This is where Hyperion's models get their **base training**, on a rented GPU pod (RunPod) much faster than the
Arty. One pod trains them all at once: Kepler and Phaethon on the GPU, Orion and Hermes on its CPU cores. Then
Phaethon Code's brain can start on the same GPU. Each model then goes back to its own folder and is
**specialised on Hyperion** (on the Arty, with your own data), which is the part only Hyperion does.

| Model | On the pod's | Time | You get | Then, on the Arty |
|---|---|---|---|---|
| Kepler (14.3M weights) | GPU | about 2-3 h | `out/kepler/kepler.hyp.npz` | `specialize.py --csv yours.csv --backend board` |
| Kepler's trading base (656 weights) | CPU, after Kepler | 2 min | `out/kepler/trader-base.npz`, `trader-base-short.npz` | `trade.py learn your-prices.csv --backend board` |
| Phaethon (1.7B, Qwen3) | GPU | about 4-5 h | `out/phaethon/phaethon.hyp.npz`, `tokenizer.json`, `verifier.npz` | `specialize.py --backend board` (your /good and /bad marks) |
| Orion (routes, then crews) | CPU cores | about an hour | `out/orion/orion.npz`, `crew.npz` | `train.py --resume --backend board --places my-stops.csv` |
| Hermes (5 skills) | CPU cores | about an hour | `out/hermes/hermes-home.npz` (and battery, robot, sorting, lander) | `train.py --skill home --resume --backend board --like my-home.json` |
| Phaethon Code | GPU, once it's free | not trained: 10-30 min to download and start | a coding model ready on the pod | (it runs on a GPU, not the Arty) |

Everything here trains the way Hyperion computes: every multiply rounds its inputs to int8 (a scale per row) and
its weights to int8 (a scale per column), so the weights you download are exactly the ones the chip uses.

## Step by step

1. **Credit.** On runpod.io, have about **$25** of credit. Everything takes about 5-6 hours on an A100 SXM at
   $2.19 an hour (about $13), plus whatever time you spend using Phaethon Code afterwards. If the credit runs
   out, RunPod stops the pod, and the training with it.
2. **Make the pod.** Go to *Pods* → *Deploy*:
   - **Pod name:** anything, like `hyperion-training`.
   - **GPU:** an **A100 SXM** (80 GB), **1** of them.
   - **Template:** RunPod's **PyTorch** (any 2.x is fine).
   - **Container Disk: 50 GB.** Phaethon's starting model and some install caches go there.
   - **Storage:** where it says "Nothing mounted at the template's path", click **Add volume** and give the
     pod's own volume **150 GB** at `/workspace` (not a network volume). That's room for the training (about
     20 GB) and for Phaethon Code's brain (about 75 GB with the program that runs it).
   - **Deploy Pod.**
3. **Open a terminal.** When the pod says *Running*, click *Connect* → *Jupyter Lab*, then *File* → *New* →
   *Terminal*.
4. **Get everything.** This also gets Kepler, Hermes, Orion, Phaethon and Phaethon Code:
   ```
   cd /workspace
   git clone https://github.com/dpatel7-dev/hyperion-model-training
   cd hyperion-model-training
   bash setup.sh
   ```
   The last line should say which GPU it found. (On a pod you've used before, run `git pull` and
   `bash setup.sh` instead of the clone: setup.sh updates the other repos too.)
5. **Give the pod your Hugging Face token**, so it can save the models by itself as they finish:
   ```
   hf auth login
   ```
   - First, make a token: on huggingface.co, click your picture → **Settings** → **Access Tokens** →
     **Create new token**, type **Write**, and copy it.
   - Paste it at the prompt. Nothing shows while you paste, which is normal. Press Enter.
   - When it asks "Add token as git credential?", type **n** and press Enter.
   - If it says `hf: command not found`, use `huggingface-cli login` instead.
6. **Open the studio, saving by itself:**
   ```
   python3 studio.py --price 2.19 --autosave
   ```
   It shows a card for each model, how the GPU is doing, and what's ready to save. Press **a** to start
   everything. Kepler and Phaethon train on the GPU while Orion and Hermes use the CPU. Phaethon Code waits,
   and starts its brain by itself once the GPU is free.

   | Key | Does |
   | --- | --- |
   | **m** | **the menu**: start everything, start everything from scratch, start or stop one, stop everything, save, the settings (the price, Phaethon's base, the Hugging Face repo) and help |
   | ← → (or 1-5) | choose a card |
   | s / a | start the chosen one / start everything (after a stop, it carries on from its last save) |
   | x | stop the chosen one (it asks first) |
   | l | its whole log (l again to go back) |
   | u | save the finished models to Hugging Face, in a private repo |
   | ? | what the keys do |
   | q | close the studio: **training carries on**; open it again any time with `python3 studio.py` |

   Each card shows the step it's on, a progress bar, how long is left, and the number that matters most,
   with little graphs of how it has moved:
   - **Kepler:** how many questions it gets exactly right, then its trading base against buying and holding.
   - **Phaethon:** at the end, how often it's right with one answer and with best-of-4.
   - **Orion:** how much shorter its routes are than going to the nearest stop, then its crews against the
     plain rule.
   - **Hermes:** each skill's score against the ordinary rule.

   The steps light up as each one finishes: Kepler has 2, Phaethon 5, Orion 2 and Hermes 5. To train
   everything again from the beginning, use **m** → **Start everything from scratch**. What's there goes
   aside, into `out/old-…`, so nothing is deleted without you; delete it yourself to free the disk.
7. **Saving happens by itself.** As each model finishes, its files go to your private Hugging Face repo
   (`hyperion-models`, unless you change it in the menu). A "Saving by itself" box shows each file as it
   goes. It keeps working if you close the studio, and it stops once everything is trained and saved. You
   can also:
   - turn it on or off in the menu: **m** → **Save by itself as models finish**. If the pod has no token yet,
     it asks for one;
   - press **u** to save what's finished right now (only what's new or changed).
8. **Use Phaethon Code** when its card says **ready**. Open a second terminal (*File* → *New* → *Terminal*):
   ```
   cd /workspace/Phaetheon-Code
   python3 coder.py --check
   python3 coder.py --project examples/shop --test "python3 -m unittest -q" --attempts 3 "make the tests pass"
   ```
   Its own README has the rest. Pressing **x** on its card stops the brain.
9. **Stop paying.** When the saving box says everything is saved, on RunPod's *Pods* page, click the square (stop), then the bin
   (terminate). Terminating deletes everything on the pod.
10. **Later, on any computer**, get the files back from Hugging Face:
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
   | `hermes/hermes-SKILL.npz` | Hermes's `runs/hermes/` | (the same names: `train.py --skill SKILL --resume` carries on from them) |

Without the studio, the same things by hand: `nohup python3 train_kepler/all.py > logs/kepler.log 2>&1 &`, and
the same for `train_phaethon/all.py`, `train_orion/all.py`, `train_hermes/all.py` and `tools/code_brain.py`
(each all.py runs its model's steps in order and carries on where it got to). Then `tail -f logs/kepler.log`.

Hermes and Orion also train on any computer with a few cores, without a GPU: `bash setup.sh`, then
`python3 train_hermes/train_es.py --skill all` or `python3 train_orion/all.py`.

## Checking it works

```
python3 -m unittest discover -s tests -v
```
The tests run on an ordinary computer (no GPU) with tiny models: Kepler in PyTorch gives the same numbers as
Kepler's own numpy code (before and after export), Qwen3 in PyTorch gives the same numbers as Phaethon's numpy
Qwen3 once exported, the int8-aware LoRA is exactly the folded model, the practice conversations are real, and
Phaethon writes conversations exactly as Qwen3's own chat template does. GitHub runs them after every push.

## The files

- `studio.py`: start, watch and save everything from one screen, with a menu
- `setup.sh`, `requirements.txt`: getting ready
- `common/hyperion_quant.py`: Hyperion's int8 maths in PyTorch; `common/paths.py`: finding the model repos
- `train_kepler/`: `all.py` (its two steps in order), Kepler in PyTorch (`model_torch.py`), its training
  (`train_torch.py`), and its trading base (`trading_base.py`)
- `common/status.py`: how a run is going, in a small file the studio reads (out/status/); `common/steps.py`:
  a model's steps in order, carrying on where it got to
- `train_phaethon/`: `all.py` (the five steps in order), `make_data.py`, `distill.py`, `sft.py`, `export.py`, `verifier.py`, and `qwen_torch.py`
  (LoRA with Hyperion's maths, folding, export)
- `train_orion/`: `all.py` (routes, then crews) and `train_es.py` (their learning, over every core)
- `train_hermes/`: `all.py` (its five skills in order) and `train_es.py` (its learning, over every core)
- `tools/code_brain.py`: Phaethon Code's brain, started once the GPU is free (with Phaethon Code's serve.sh)
- `tools/autosave.py`: saving each model to Hugging Face by itself, as it finishes
- `SPEC.md`: the exact settings
