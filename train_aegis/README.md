# Aegis: training and serving the hidden line

Aegis is hidden. It never appears in the public catalogue, on the website, or on the public API endpoint. People you
invite reach it through the website's Aegis gateway (project-site `site_aegis.py`), with a key you give them.

| Model | What it is | Where it trains | Where it runs |
| --- | --- | --- | --- |
| Kepler-Aegis | a 160M calculator + a quant across 48 markets (`kepler_quant.py`) | one B200 pod (studio) | the hyperion-aegis endpoint |
| Hermes-Aegis | 7 skills, pilots 512 x 512, 24,000 worlds at once on the GPU | one B200 pod (studio) | the hyperion-aegis endpoint |
| Orion-Aegis | routes and crews + a GPU route solver up to 100 stops (`orion_solver.py`) | one B200 pod (studio) | the hyperion-aegis endpoint |
| Phaethon-Aegis | the full Kimi K3 (2.8T, 104B active) with tools and MCP connectors | nothing to train (later: see below) | your Kimi K3 endpoint (`serve/llm`) |
| Phaethon-Code-Aegis | the same Kimi K3, as a coder (Helios gives it the coding tools) | nothing to train (later: `glm.sh`) | the same Kimi K3 endpoint |

Costs below are estimates from RunPod's prices in December 2026. Check the price on RunPod before you start
anything. Nothing here starts by itself.

## 1. Kepler, Hermes and Orion: one B200 pod, about $200-500 once (it stops itself before $950)

RunPod > Pods > **B200**, the PyTorch template (about $6-9 an hour; note the price RunPod shows). In its terminal:

    git clone https://github.com/dpatel7-dev/hyperion-model-training && cd hyperion-model-training
    bash setup.sh
    hf auth login                       # a Hugging Face "Write" token: the models save themselves as they finish
    python3 studio.py --line aegis --autosave --price 7.99 --most 950 --stop-pod

(Put the price RunPod shows instead of 7.99.) Press **a** to start all three. About 30-45 hours.

- `--most 950`: the spending guard (`tools/guard.py`). It counts what the pod has cost, and at about $950 it stops
  the training (each model keeps its last save), saves everything to Hugging Face, and stops the pod.
- `--stop-pod`: once everything has trained and been saved, it stops the pod by itself, so a finished pod never
  sits there costing money overnight. (A stopped pod still costs a few cents a day for its disk: terminate it once
  you've checked your models are on Hugging Face.)
- One more safety net, the simplest: RunPod is pay-ahead. Only put in as much credit as you're happy to spend.

**Watch it from your phone:** in a second terminal on the pod, `python3 dashboard.py --line aegis`. Expose port
7860 (your pod > Edit Pod > Expose HTTP Ports), then open the address it prints (it has a secret in it: keep it
private). Every model's progress, time left, its numbers, its log, the GPU, what it has cost so far and where it
stops.

### Finishing Kepler's trading base on a CPU pod (about $0.60)

Kepler's trading base needs no GPU. The B200 run stopped it at round 1,260 of 3,200; `finish_trading_base.py` gets
the saved files from Hugging Face, carries on from them on every core (about 3 seconds a round on 8 cores, against
23 on one), saves every 20 minutes and at the end, then stops the pod. RunPod > Pods > CPU, **8 vCPU
Compute-Optimized** (about $0.28 an hour), image `python:3.12`, env `HF_TOKEN` (a RunPod secret) and
`HYPERION_LINE=aegis`:

    git clone https://github.com/dpatel7-dev/hyperion-model-training && git clone https://github.com/dpatel7-dev/Kepler
    cd hyperion-model-training && pip install -q numpy huggingface_hub runpod
    mkdir -p logs && nohup python3 train_aegis/finish_trading_base.py --price 0.28 --most 3.5 > logs/finish.log 2>&1 &

How it's going: `cat out-aegis/status/finish.json`. Lambda's Kepler starts from both trading bases, so finish this
before Lambda's students start.

## 2. Your own Kimi K3: the full model, only while it's answering, and quick to wake (peachytime)

Phaethon-Aegis and Phaethon-Code-Aegis are one endpoint: the full Kimi K3 (its own MXFP4 weights, about 1.5 TB) on
**8 B300s**, served by vLLM in `serve/llm` (preset `kimi-k3`). It costs **about $80-96 an hour, and only while it's
answering or waking**. When nobody asks, no worker runs and it costs nothing.

**peachytime** (the preloader, `peachytime/`) is built in. The moment a worker starts, it finds Kimi K3 on the
machine (RunPod's cached models), reads it into memory with many reads at once while vLLM starts, only prepares the
batch sizes it will use, and (with a network volume) keeps vLLM's compiled kernels for the next start. And the
gateway and Helios wake it *before* you send anything: when someone opens a session, it starts loading while they
type.

RunPod > Serverless > New Endpoint:

1. **Source:** GitHub repo `dpatel7-dev/hyperion-model-training`, branch `main`, Dockerfile path `serve/llm/Dockerfile`.
   RunPod builds the image itself (the first build takes about 20-30 minutes).
2. **Model (cached models):** `moonshotai/Kimi-K3`. RunPod keeps it on its machines, so a waking worker doesn't
   download 1.5 TB, and you aren't billed while RunPod fetches it the first time.
3. **GPUs:** B300, **8 GPUs per worker**. **Allowed CUDA versions: 13.0 and newer** (vLLM's Kimi K3 image needs it).
4. **Workers:** max workers **1** (2 if many people use it), active workers **0** (this is what makes it free while idle).
5. **Idle timeout 60 s, execution timeout 3600 s, FlashBoot on.**
6. **Environment variables:** `LLM_PRESET=kimi-k3`, and `RUNPOD_INIT_TIMEOUT=3600`.
7. **Optional, quicker wakes after the first:** a network volume (Storage > New Network Volume, 20 GB, in a data centre
   with B300s), attached to the endpoint. peachytime keeps vLLM's compiled kernels there, so later wakes skip about
   2-4 minutes of compiling. (It ties the endpoint to that one data centre, so it may wait longer for free GPUs.)
8. Create it, and copy its **endpoint ID**. Then on PythonAnywhere: `python3 site_aegis.py setup`. It asks for the
   Kimi K3 endpoint ID (press Enter for Phaethon-Code: it uses the same one), the dollars an hour (86.32), and a
   **monthly limit**.

**Test it before you give anyone access:** RunPod > your endpoint > Requests, send `{"input": {"do": "peachytime"}}`.
It answers at once with how far it's got (`stage`: finding the model, reading the weights into memory, loading into
the GPUs, ready). Send it again every minute or two until `"ready": true`; `ready_after` says how long the wake took.
The first wake of a new machine is the slowest (loading 1.5 TB and compiling: possibly 10-20 minutes); later ones on
a machine that has it cached are much quicker.

**What it costs:** about $1-1.50 for a normal answer (the 8 GPUs for the 30-60 seconds it writes), plus each wake:
about $3-7 for a few minutes of loading, more for a new machine's first. 100 answers a month in 30 separate sittings
is roughly $300-400. The admin page shows this month's spending, and the monthly limit stops it. (Cheaper, with
less accuracy: `LLM_PRESET=kimi-k3-2bit` with `serve/llm/Dockerfile.llama`, Unsloth's 2-bit copy on 4 B300s at about
half the price.)

**Why it doesn't fall over:**

- Every request is a RunPod job in a queue: it's never lost, and the website never freezes. If Kimi K3 needs more
  than a few seconds (asleep, or a long answer), the gateway answers *202: still working* with a job to check, and
  Helios checks it by itself.
- If the model inside the worker crashes, the worker restarts it and tries again. If it fails twice, RunPod replaces
  the whole machine. A worker with too few GPUs says so instead of crashing.
- If Kimi K3 fails 3 times in a row, the gateway pauses it for 10 minutes instead of hammering it.
- **A quick model (optional):** give `setup` a small, cheap endpoint (Phaethon-Nyx, one GPU). While Kimi K3 is
  asleep or paused, the quick model answers at once (it says so) and Kimi K3 wakes up for the next request.
- **The monthly limit:** once it's reached, Kimi K3 stops being woken until next month (the quick model still answers).

## 3. The hyperion-aegis endpoint

This repo's `serve/` image, built with `--build-arg AEGIS=1` and the environment variable `HYPERION_AEGIS=1`. Give it
HF_TOKEN (a Read token). It runs on a CPU, at cents an hour, and peachytime loads every Aegis model as it starts.

The rest of this page (fine-tuning the big two) is for later, once Aegis earns its keep.

## Later: Phaethon-Code-Aegis: GLM-5.3 learns from its own passed fixes

On a RunPod Instant Cluster of 2 nodes x 8 B200, with a network volume of 2 TB or more:

    bash train_aegis/glm.sh check      # what's here (changes nothing)
    bash train_aegis/glm.sh smoke      # 20 steps of GLM-5.3-Flash on one node: about an hour, about $80. Do this first.
    bash train_aegis/glm.sh data       # needs GLM-5.3 served on the cluster (vLLM, as above)
    bash train_aegis/glm.sh train      # on both nodes (NODE_RANK=0 and 1). Estimate: 15-30 hours, $2,300-4,600
    bash train_aegis/glm.sh export     # the LoRA, uploaded to your private repo

`DRY=1` in front of any of these prints the commands without running them. ms-swift's Megatron trainer is what LMSYS
and ModelScope use for MoE LoRA. Whether it knows GLM-5.3 yet is the first thing `smoke` finds out. If it doesn't,
NeMo AutoModel has a GLM-5 recipe.

## Later: Phaethon-Aegis: Kimi K3, two real routes (pick one, or wait)

K3 is 2.8 trillion weights. The published K3 LoRA training used 64 GPUs: LMSYS and Miles ran reinforcement learning on
16 x 4 GB300 for 12 hours. NVIDIA's NeMo recipe for full fine-tuning used 256 GPUs. So:

- **Fireworks Serverless Training** (the simplest and cheapest): LoRA SFT or RL on K3, paid per token, and Fireworks
  serves the result too. It's in private preview, so request access. Upload `out-aegis/phaethon/data/train.jsonl`
  (made by `python3 train_aegis/phaethon_data.py`, in the format they take). Their quoted example is a small RL run
  of 860K tokens for about $65. Ours is about 200M tokens, so ask them for the price.
- **A RunPod Instant Cluster with Miles** (LoRA RL, the LMSYS recipe): 64 GPUs. This needs a limit increase from
  RunPod (16 is the default). At about $600 an hour, 12 hours is about $7,000+. The rewards are this repo's checkers
  (`improve.py`): exact numbers, plans Orion accepts, connector answers.

My advice: run base K3 for a few weeks first (step 2 above). It's already a very strong agent. Train it once you see what
it gets wrong.

## It improves itself (and you decide)

    python3 train_aegis/improve.py practice --url https://SITE/aegis/v1 --key aeg_... --model phaethon-aegis
    python3 train_aegis/improve.py small --job hermes --generations 300
    python3 train_aegis/improve.py propose --model hyperion-aegis --version hyperion-aegis-v2 --folder out-aegis --about "..."

Practice keeps only answers that check out. A new version is uploaded to a branch of its own and listed as a
candidate. On the Aegis admin page, press **Look for new versions**, then **Approve** or **Decline**. Nothing is used
until you approve it.

**A new version of a big model**: when you approve, say, `phaethon-code-aegis-v2`, add it to that endpoint's LoRA
setting (its vLLM `--lora-modules`, plus `--enable-lora`). The gateway then asks for it by name.
