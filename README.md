# hyperion-model-training

This is where Hyperion's models get their **base training**, on a rented GPU pod (RunPod) much faster than the
Arty. One pod trains them all at once: Kepler and Phaethon on the GPU, Orion and Hermes on its CPU cores, then
Phaethon Code. Each model can then go back to its own folder and be **specialised on Hyperion** (on the Arty,
with your own data), which is the part only Hyperion does.

The models come in **lines**. Each line is the whole family, trained together, and named after it:

| Line | Names | When | On | Time | Cost |
|---|---|---|---|---|---|
| **Primal** | Kepler-Primal, Hermes-Primal, Orion-Primal, Phaethon-Primal, Phaethon-Code-Primal | December 2026 (done) | one A100 SXM (80 GB) | 5-6 h | about $13 |
| **Nyx** | Kepler-Nyx, Hermes-Nyx, Orion-Nyx, Phaethon-Nyx, Phaethon-Code-Nyx | December 2026 (done) | one H200 (141 GB) | 12-15 h | about $50-80 |
| **Aether** | Kepler-Aether, Hermes-Aether, Orion-Aether, Phaethon-Aether, Phaethon-Code-Aether | next: builds off Nyx | one H200 (141 GB) | 10-14 h | about $45-75 |
| **Aether-LTS** | the same five, as Aether 1.0 | with Aether 1.0 | nothing to train | | |
| Aegis (hidden) | | after Nyx | one B200 + Kimi K3 | 30-45 h | about $200-500 |

**Aether builds off Nyx:** the same sizes, so every model starts from what Nyx learned (`common/buildoff.py`
gets Nyx's saved models for it) and spends its time getting better instead of starting again. After Aether 1.0
come Aether updates, each starting from the last saved Aether (`python3 studio.py --line aether --from aether`),
and then, built off Aether, the next Aegis. **Aether-LTS** (Long Term Service) is Aether 1.0 kept exactly as it is
for a year: the same files, so the same answers tomorrow as today, for anyone who builds something on it. It's
only a tag on Hugging Face (`python3 tools/lts.py --line aether`, once Aether 1.0 is saved).

Everyone gets the same models with the same power: a person with one car, one house and a small crew, and a
company with a fleet, an office block and a field team. There's no smaller "personal" version.

## What Nyx adds

Nyx is bigger, learns for longer, and has new skills (`python3 -m common.lines` lists all of it):

| Model | Primal | Nyx |
|---|---|---|
| Kepler | 14.3M weights, 30,000 steps; a 656-weight trader | **59M** weights, 60,000 steps (bfloat16 on the GPU, exactly Hyperion's int8 maths); a 2,000-weight trader. **New:** several markets in one account (`trade.py portfolio`) |
| Hermes | 5 skills, about 5,000 weights each | **7 skills**, about 20,000 weights each, learned on wider worlds. **New:** charging an electric car or a whole fleet (`ev`), and an office building's heating and cooling, zone by zone (`building`) |
| Orion | routes and crews, 32 wide | 96 wide, longer. **New:** re-plans the rest of the day when a job runs late or an urgent one comes in, and learns on company-sized days (up to 30 people and 200 jobs) |
| Phaethon | Qwen3-1.7B, LoRA rank 32 | **Qwen3-8B**, LoRA rank 64, three times the practice, taught by a 27B teacher (Qwen3.8-27B). **New tools:** `plan_jobs`, `charge_plan`, `building_plan`, `portfolio` |
| Phaethon Code | Qwen3.8-27B, not trained | Qwen3.8-27B that **learns from its own fixes**: it practises on 974 coding tasks, keeps the attempts whose tests passed, and learns from them (a LoRA) |

Everything trains the way Hyperion computes: every multiply rounds its inputs to int8 (a scale per row) and its
weights to int8 (a scale per column), so the weights you download are exactly the ones the chip uses.

## Before you train Nyx

The pod gets every model's code from GitHub's `main`, so the Nyx pull requests have to be merged first. On
github.com, merge the pull request called "Nyx" (or similar) in each of these: **Kepler, Hermes, Orion,
Phaethon, Phaetheon-Code and hyperion-model-training**. (Each one's Actions tab should show a green tick
first.)

## Training Nyx, step by step

1. **Credit.** On runpod.io, have about **$90** of credit. An H200 costs about $3.60-5.30 an hour depending on
   the kind (the Deploy page shows it), and Nyx takes about 12-15 hours. If the credit runs out, RunPod stops
   the pod, and the training with it (it carries on from its last save when you start it again).
2. **Make the pod.** Go to *Pods* → *Deploy*:
   - **Pod name:** anything, like `hyperion-nyx`.
   - **GPU:** an **H200** (141 GB), **1** of them. Note its price an hour: you'll type it in step 6.
   - **Template:** RunPod's **PyTorch** (any 2.x is fine).
   - **Container Disk: 80 GB.** The install caches and vLLM go there.
   - **Storage:** click **Add volume** and give the pod's own volume **300 GB** at `/workspace` (not a
     network volume). That's room for the teacher (Qwen3.8-27B, 54 GB), Phaethon-Nyx's base (Qwen3-8B,
     16 GB), its copy for the API, and everything trained.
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
   The last line should say `GPU: NVIDIA H200`. (On a pod you've used before, run `git pull` and then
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
6. **Open the studio for Nyx, saving by itself.** Use your pod's price from step 2 (here, $3.99):
   ```
   python3 studio.py --line nyx --price 3.99 --autosave
   ```
   The top line says **Nyx**. Press **a** to start everything:
   - **Kepler-Nyx** and **Phaethon-Nyx** share the GPU. Phaethon-Nyx first starts its 27B teacher, which
     answers its practice questions, then learns from them.
   - **Hermes-Nyx** (7 skills) and **Orion-Nyx** use the CPU's cores, alongside.
   - **Phaethon-Code-Nyx** waits until the GPU is free, then practises on 974 tasks, learns from the fixes that
     passed, and starts with what it learned.

   | Key | Does |
   | --- | --- |
   | **m** | **the menu**: start everything, start everything from scratch, start or stop one, stop everything, save, the settings and help |
   | ← → (or 1-5) | choose a card |
   | s / a | start the chosen one / start everything (after a stop, it carries on from its last save) |
   | x | stop the chosen one (it asks first) |
   | l | its whole log (l again to go back) |
   | u | save the finished models to Hugging Face, in private repos |
   | ? | what the keys do |
   | q | close the studio: **training carries on**; open it again any time with `python3 studio.py --line nyx` |

   Each card shows the step it's on, a progress bar, how long is left, and the number that matters most
   (each model against the ordinary rule it has to beat). You can close the browser tab and come back later:
   the training carries on, on the pod.
7. **Saving happens by itself.** As each model finishes, its files go to three private Hugging Face repos:
   **hyperion-nyx** (Kepler, Hermes, Orion and Phaethon's Hyperion files), **phaethon-nyx** (Phaethon-Nyx in
   the format the API uses) and **phaethon-code-nyx** (what Phaethon-Code-Nyx learned). A "Saving by itself"
   box shows each file as it goes, and it stops once everything is saved. **u** saves what's finished now.
8. **Stop paying.** When the saving box says everything is saved, on RunPod's *Pods* page, click the square
   (stop), then the bin (terminate). Terminating deletes everything on the pod (your models are safe on
   Hugging Face).
9. **Use them.** Either on RunPod's API, from anywhere (`serve/README.md`, step by step), or on your own
   computer (below), or with Helios, which talks to all of them.

**Primal again?** The same steps, with an A100 SXM, 150 GB of volume and `python3 studio.py --price 2.19
--autosave` (no `--line`: Primal is the default). Its files stay in `out/`, Nyx's in `out-nyx/`.

## Training Aether

The same steps as Nyx (an H200, 300 GB of volume), with this in step 6:

```
hf auth login
python3 studio.py --line aether --price 3.99 --autosave --most 120 --stop-pod
```

- Each model first gets what it starts from: Nyx's saved models, from your Hugging Face repos (or from `out-nyx/`
  if Nyx is still on this pod). That's why `hf auth login` comes first. The log says "Building off Nyx".
- `--most 120`: the spending guard stops the training and saves it if the pod ever gets to $120 (Aether should
  take about $45-75). `--stop-pod`: the pod stops by itself once everything is trained and saved.
- Then, to make Aether-LTS: `python3 tools/lts.py --line aether` (it tags Aether 1.0's saved models on Hugging
  Face, and Aether-LTS always uses those from then on).
- **An Aether update** later: `python3 studio.py --line aether --from aether --autosave --most 80 --stop-pod`, then
  **n** in the menu (start over): every model starts from the last saved Aether. Tag it with
  `python3 tools/lts.py --line aether --version 1.1`.

## The sim: every model in a situation

`sim.py` puts every model to work at once, each next to the ordinary rule it has to beat: a winter storm (the
heating, the battery, the car, the repair crew's day and how it's re-planned when trees come down, the market
lurching), a heat wave, a market crash, a warehouse rush, a windy landing, an ordinary day, and **a company's
day** (24 people and 150 jobs, four emergencies before lunch, 40 vans to charge, an office building and a cash
reserve over three funds).

```
python3 sim.py                                              # the situations
python3 sim.py storm --models hyperion-nyx --line nyx       # your downloaded Nyx files
python3 sim.py all --api YOUR_ENDPOINT_ID                   # on RunPod's API instead
```

A model that isn't there is said so, and the ordinary rule runs in its place. The website's sim page runs the
same thing.

## On your own computer

Get the files from Hugging Face:
```
python3 -m pip install -U huggingface_hub
hf auth login
hf download YOURNAME/hyperion-nyx --local-dir hyperion-nyx            (or hyperion-models, for Primal)
```
then put each file where its model looks for it:

| File | Goes in | As |
|---|---|---|
| `kepler/kepler.hyp.npz` | Kepler's `runs/kepler/` | `best.npz` |
| `kepler/trader-base.npz`, `trader-base-short.npz` | Kepler's `runs/kepler/` | (the same names) |
| `phaethon/` (all of it) | Phaethon's `runs/phaethon/` | (the same names) |
| `orion/orion.npz` | Orion's `runs/orion/` | `best.npz` (plan.py uses it), or keep `orion.npz` for `train.py --resume` |
| `orion/crew.npz` | Orion's `runs/orion/` | `crew.npz` (plan.py jobs uses it) |
| `hermes/hermes-SKILL.npz` | Hermes's `runs/hermes/` | put it there twice: as `SKILL.npz` (like `ev.npz`: fly.py and Phaethon's tools use it), and with its own name (`train.py --skill SKILL --resume` carries on from it) |

Phaethon-Nyx (8B) and Phaethon-Code-Nyx (27B) need a big GPU: use them on RunPod's API (`serve/README.md`).

Without the studio, the same things by hand: `HYPERION_LINE=nyx nohup python3 train_kepler/all.py >
logs/nyx-kepler.log 2>&1 &`, and the same for `train_phaethon/all.py`, `train_orion/all.py`,
`train_hermes/all.py` and `train_code/all.py`. Hermes and Orion also train on any computer with a few cores,
without a GPU: `bash setup.sh`, then `HYPERION_LINE=nyx python3 train_hermes/all.py`.

## Checking it works

```
python3 -m unittest discover -s tests -v
```
The tests run on an ordinary computer (no GPU) with tiny models: Kepler in PyTorch gives the same numbers as
Kepler's own numpy code (and the fast bfloat16 way gives exactly the int8 way's numbers), Qwen3 in PyTorch gives
the same numbers as Phaethon's numpy Qwen3 once exported, the practice conversations are real, every situation
in the sim runs, and the API's worker answers every kind of request. GitHub runs them after every push.

## The files

- `studio.py`: start, watch and save everything from one screen, with a menu (`--line nyx` for Nyx; `--most` and
  `--stop-pod` for the spending guard, `tools/guard.py`; `--from` to build off another line)
- `common/lines.py`: **the lines** (Primal, Nyx, Aether, Aether-LTS, Aegis): every model's size and settings, names,
  and what's new; `common/buildoff.py`: starting a line from another line's saved models
- `tools/lts.py`: release tags (Aether-LTS is Aether 1.0's)
- `peachytime/`: **the preloader**: makes every endpoint wake up fast (serve/README.md)
- `setup.sh`, `requirements.txt`: getting ready
- `common/hyperion_quant.py`: Hyperion's int8 maths in PyTorch (and its fast bfloat16 form); `common/paths.py`:
  finding the model repos; `common/status.py`: how a run is going (`out/status/`, `out-nyx/status/`);
  `common/steps.py`: a model's steps in order, carrying on where it got to
- `train_kepler/`: `all.py`, Kepler in PyTorch (`model_torch.py`), its training (`train_torch.py`, sizes in
  `configs/`), and its trading base (`trading_base.py`)
- `train_phaethon/`: `all.py` (the five steps in order), `make_data.py`, `distill.py` (with a teacher, for Nyx),
  `sft.py`, `export.py` (also the API's copy, for Nyx), `verifier.py`, and `qwen_torch.py`
- `train_code/`: Phaethon-Code-Nyx learning: `tasks.py`, `practice.py`, `learn.py`, `all.py`
- `train_orion/`, `train_hermes/`: `all.py` and `train_es.py` (their learning, over every core)
- `tools/code_brain.py`, `tools/teacher.py`: the 27B model on the GPU (Phaethon Code's brain, Phaethon-Nyx's teacher)
- `tools/autosave.py`: saving each model to Hugging Face by itself, as it finishes
- `simulator/`, `sim.py`: the sim; `serve/`: RunPod's API (the worker, its Dockerfile, a client), and `serve/llm/`:
  the language-model worker (Kimi K3, and Phaethon's), with peachytime inside
- `SPEC.md`: the exact settings
