# Lambda: how it trains

Lambda is the redesign: every model general in its field and strong in it, each in its own workspace and on its own
computer, and a sixth model, **Euclid**, that makes 3D models in OpenSCAD. Approved by Dhruv on December 13, 2026:
"Kimi teaches, about $400", with a hard stop at $450. On December 14 he chose to wait a day so Lambda also learns
to use its own computer (`computer/`): about $75 more of the teacher, and a **hard stop at $525** for the whole run.

| Stage | Pod | Price | Time | About |
| --- | --- | --- | --- | --- |
| 1. Teacher | 8× B300 (Secure), image `vllm/vllm-openai:kimi-k3` | $74.32/hr | ~4 h | ~$300 (its own stop: $335) |
| 2. Students | 1× B300 (Secure), image `runpod/pytorch` | $9.29/hr | ~8-10 h | ~$75-95 |

Max mode (Kimi K3.1 Pro itself, on its own serverless endpoint, only while answering) is made after training, with
its own price stated first.

## 1. The teacher (`teacher.py`)

Kimi K3.1 Pro (2.8T weights, 104B active, about 1.6 TB) is served by vLLM across the 8 GPUs (`kimi.py`). Then it
teaches four things at once, and **only what checks out is kept**:

- **Phaethon**: about 9,000 everyday questions (Dolly-15k and UltraChat), answered in Phaethon-Lambda's written
  character (`character.py`); about a third thinking first, with the thinking kept (`practice_phaethon.py`).
- **Phaethon Code**: MBPP's 974 tasks, worked in Phaethon Code's own tools; only fixes whose tests pass
  (`train_code/practice.py`).
- **Euclid**: 600 printable things (`euclid_tasks.py`), made in Euclid's OpenSCAD workspace; only models that pass
  their measured check (`practice_euclid.py`). Every task's check is proven possible by a reference model (the tests
  render them).
- **The computer**: 800 everyday jobs on a computer like the models' own (`computer/tasks.py`, 16 kinds): sort
  photos into folders, total a month's spending, merge to-do lists, write and run a backup script, make a git
  commit, find the cheapest item on a shop's site, book the earliest free clinic slot, sign up for newsletters,
  copy a library's catalogue into a CSV, and say plainly when something can't be done (the clinic is shut at
  weekends). Each has an exact check (what was booked, what the files say); only runs that pass, call `done` and
  then tell the person what they did are kept (`practice_computer.py`). Phaethon learns from all of them,
  Phaethon Code from the terminal ones.

It saves everything to `dpateldev7/hyperion-lambda` under `teacher/` (`fetch.py`), stops Kimi and stops the pod.
Its money stop counts from when it starts (plus `--spent`), and it stops teaching early enough to save by $335.

### Starting it

1. Create the pod (RunPod): 8× **NVIDIA B300 SXM6 AC**, Secure cloud, image `vllm/vllm-openai:kimi-k3`,
   entrypoint `/bin/bash -c`, command `sleep infinity`, container disk 100 GB, volume 2000 GB at `/workspace`, env
   `HYPERION_LINE=lambda`, `HF_TOKEN={{ RUNPOD_SECRET_hf_token }}`, `HF_USER=dpateldev7`, `HF_HOME=/workspace/.hf`,
   `HF_HUB_ENABLE_HF_TRANSFER=1`.
2. In the pod:

   ```bash
   (command -v git >/dev/null || (apt-get update && apt-get install -y git))     # (the vLLM image may not have git)
   cd /workspace && git clone https://github.com/dpatel7-dev/hyperion-model-training && cd hyperion-model-training
   mkdir -p logs && nohup python3 train_lambda/teacher.py --spent 2 > logs/lambda-teacher.log 2>&1 &
   ```

   (`--spent`: what the pod cost before this started.) Also from this pod, once: `python3 tools/lts.py --line aether`
   tags Aether 1.0 (Aether-LTS).
3. Watch: `cat out-lambda/status/teacher.json` (state, counts, spent) and `tail logs/lambda-teacher*.log logs/kimi.log`.

It starts Kimi first, in the background, and gets everything else ready while the 1.6 TB downloads (OpenSCAD,
the Python parts, then four checks: Euclid makes and measures a 20 mm cube, the code tasks load, the everyday
questions load, and the computer's 16 kinds of job are each done by their worked answer in the box this pod uses). If any check fails, it stops Kimi and the pod right away, before the expensive part, and the reason
stays in `teacher.json`. If Kimi doesn't come up, nothing is taught: it says so, stops Kimi and stops the pod.

## 2. The students (`students.py`)

Once `teacher/report.json` is on Hugging Face (it has what the teacher stage cost):

1. Create the pod: 1× **NVIDIA B300 SXM6 AC**, Secure, image `runpod/pytorch:3.0.0-cu1331-torch2150-ubuntu2404`,
   container disk 100 GB, volume 400 GB at `/workspace`, env as above plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
2. In the pod:

   ```bash
   cd /workspace && git clone https://github.com/dpatel7-dev/hyperion-model-training && cd hyperion-model-training
   bash setup.sh && python3 train_lambda/students.py --spent 225      # the teacher stage's cost
   ```

What happens:

- **Kepler, Hermes, Orion** learn on from the biggest models trained so far (the same sizes: `common/buildoff.py`),
  Kepler's quant and Orion's route solver included.
- **Phaethon, Phaethon Code, Euclid** are LoRAs on Qwen3.8-27B, learned from the teacher (`train_code/learn.py
  --job ...`). They take turns on the GPU (`common/gpulock.py`).
  - Phaethon also practises its tools (`train_phaethon/make_data.py`).
  - Then it's checked against Phaethon-Aether (`check.py`). If it doesn't do at least as well, it isn't saved.
- The saver sends each to Hugging Face as it finishes:
  - `hyperion-lambda` gets Kepler, Hermes and Orion.
  - `phaethon-lambda`, `phaethon-code-lambda` and `euclid-lambda` get the LoRAs.
- The guard stops the pod when nothing is left. It also stops everything at $525 in all, the teacher stage counted in.

## Serving

`serve/llm` has two presets:

- `lambda-27b` is one worker with the three LoRAs (`phaethon-lambda`, `phaethon-code-lambda`, `euclid-lambda`).
- `kimi-k3.1-pro` is Max mode.

The CPU worker (`serve/handler.py`) serves Kepler, Hermes and Orion from `hyperion-lambda`. Lambda is the enterprise
line: Helios offers it with an enterprise key.
