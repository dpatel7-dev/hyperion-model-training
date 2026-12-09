# Aegis: training and serving the hidden line

Aegis is hidden. It never appears in the public catalogue, on the website, or on the public API endpoint. People you
invite reach it through the website's Aegis gateway (project-site `site_aegis.py`), with a key you give them.

| Model | What it is | Where it trains | Where it runs |
| --- | --- | --- | --- |
| Kepler-Aegis | a 90M calculator + a quant (`kepler_quant.py`) | one H200 pod (studio) | the hyperion-aegis endpoint |
| Hermes-Aegis | 7 skills, pilots 256 x 256, 8,000 worlds at once on the GPU | one H200 pod (studio) | the hyperion-aegis endpoint |
| Orion-Aegis | routes and crews + a GPU route solver (`orion_solver.py`) | one H200 pod (studio) | the hyperion-aegis endpoint |
| Phaethon-Aegis | Kimi K3 (2.8T, 104B active) with tools and MCP connectors | nothing to train (later: see 4) | OpenRouter, pay per use |
| Phaethon-Code-Aegis | GLM-5.3 (743B, 39B active) | nothing to train (later: `glm.sh`) | OpenRouter, pay per use |

## The budget Aegis (start here): about $50-80, then pay per use

1. **Phaethon's two need no GPU at all.** Make an OpenRouter account (openrouter.ai), add $10-20 of credit, and make an
   API key. The website's Aegis gateway sends Phaethon-Aegis to `moonshotai/kimi-k3` ($3 a million tokens in, $15 out)
   and Phaethon-Code-Aegis to `z-ai/glm-5.3` ($1.40 in, $4.40 out): a typical request costs a few cents, and nothing
   while nobody asks. No waking up, either. (`python3 site_aegis.py setup` asks for the key.)
2. **Kepler, Hermes and Orion: one H200 pod** (RunPod > Pods > H200, the PyTorch template, about $4 an hour), then:

       git clone https://github.com/dpatel7-dev/hyperion-model-training && cd hyperion-model-training
       bash setup.sh
       python3 studio.py --line aegis --autosave

   Press **a** to start all three. About 12-18 hours: roughly $50-80. Stop the pod when the studio says they're saved.

   **Watch it from your phone:** in a second terminal on the pod, `python3 dashboard.py --line aegis`. Expose port
   7860 (your pod > Edit Pod > Expose HTTP Ports), then open the address it prints (it has a secret in it: keep it
   private). Every model's progress, time left, its numbers, its log, the GPU, and what it has cost so far.
3. **The hyperion-aegis endpoint** (serve/, built with `AEGIS=1`) runs on a CPU, at cents an hour.

The rest of this page (clusters, fine-tuning the big two) is for later, once Aegis earns its keep.

Costs below are estimates from RunPod's prices when this was written. Check the price on RunPod before you start
anything. Nothing here starts by itself.

## 1. Later: the big two on your own GPUs (private, but $50-77 an hour while awake)

Kimi K3 and GLM-5.3 are already among the strongest open models at tools and coding. Serve them unchanged, and Aegis
has their full power at once. Phaethon-Aegis's tools come from the hyperion-aegis endpoint and from the person's own
connectors in Helios. Both endpoints are **on demand**: they cost nothing while asleep, and the first request after a
quiet spell waits 10-20 minutes while about 1.5 TB of weights load. A network volume keeps the weights between wakes.

- **phaethon-aegis**: RunPod > Serverless > New Endpoint > vLLM, 8 x B300, max workers 1, idle timeout 300 s.
  The model is `moonshotai/Kimi-K3`. Use the vLLM arguments `--tensor-parallel-size 8 --trust-remote-code
  --enable-auto-tool-choice --tool-call-parser kimi_k3 --reasoning-parser kimi_k3`. About $55-72 an hour while awake.
- **phaethon-code-aegis**: the same, on 8 x B200. The model is `zai-org/GLM-5.3` (FP8). Use `--tensor-parallel-size 8
  --kv-cache-dtype fp8_e4m3 --enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47`.
  About $50-77 an hour while awake.
- **hyperion-aegis**: this repo's `serve/` image, built with `--build-arg AEGIS=1` and the environment variable
  `HYPERION_AEGIS=1`. Give it HF_TOKEN (a Read token). It runs on a CPU, at cents an hour.

## 2. Kepler, Hermes and Orion, bigger (two B200s)

    python3 studio.py --line aegis          # press a: Kepler, Hermes and Orion start; p and c say "a cluster"

The budget settings above fit one H200. For bigger ones (pilots 512 x 512, a 160M calculator), raise them in
common/lines.py and use 2 x B200 with as many CPU cores as you can get: about 24-36 hours, roughly $500-700. Kepler's quant can also learn your own markets:
`python3 train_kepler/all.py --markets my-prices/` (one CSV per market: date,close[,volume]).

## 3. Phaethon-Code-Aegis: GLM-5.3 learns from its own passed fixes

On a RunPod Instant Cluster of 2 nodes x 8 B200, with a network volume of 2 TB or more:

    bash train_aegis/glm.sh check      # what's here (changes nothing)
    bash train_aegis/glm.sh smoke      # 20 steps of GLM-5.3-Flash on one node: about an hour, about $80. Do this first.
    bash train_aegis/glm.sh data       # needs GLM-5.3 served on the cluster (vLLM, as above)
    bash train_aegis/glm.sh train      # on both nodes (NODE_RANK=0 and 1). Estimate: 15-30 hours, $2,300-4,600
    bash train_aegis/glm.sh export     # the LoRA, uploaded to your private repo

`DRY=1` in front of any of these prints the commands without running them. ms-swift's Megatron trainer is what LMSYS
and ModelScope use for MoE LoRA. Whether it knows GLM-5.3 yet is the first thing `smoke` finds out. If it doesn't,
NeMo AutoModel has a GLM-5 recipe.

## 4. Phaethon-Aegis: Kimi K3, two real routes (pick one, or wait)

K3 is 2.8 trillion weights. The published K3 LoRA training used 64 GPUs: LMSYS and Miles ran reinforcement learning on
16 x 4 GB300 for 12 hours. NVIDIA's NeMo recipe for full fine-tuning used 256 GPUs. So:

- **Fireworks Serverless Training** (the simplest and cheapest): LoRA SFT or RL on K3, paid per token, and Fireworks
  serves the result too. It's in private preview, so request access. Upload `out-aegis/phaethon/data/train.jsonl`
  (made by `python3 train_aegis/phaethon_data.py`, in the format they take). Their quoted example is a small RL run
  of 860K tokens for about $65. Ours is about 200M tokens, so ask them for the price.
- **A RunPod Instant Cluster with Miles** (LoRA RL, the LMSYS recipe): 64 GPUs. This needs a limit increase from
  RunPod (16 is the default). At about $600 an hour, 12 hours is about $7,000+. The rewards are this repo's checkers
  (`improve.py`): exact numbers, plans Orion accepts, connector answers.

My advice: run base K3 for a few weeks first (step 1). It's already a very strong agent. Train it once you see what
it gets wrong.

## 5. It improves itself (and you decide)

    python3 train_aegis/improve.py practice --url https://SITE/aegis/v1 --key aeg_... --model phaethon-aegis
    python3 train_aegis/improve.py small --job hermes --generations 300
    python3 train_aegis/improve.py propose --model hyperion-aegis --version hyperion-aegis-v2 --folder out-aegis --about "..."

Practice keeps only answers that check out. A new version is uploaded to a branch of its own and listed as a
candidate. On the Aegis admin page, press **Look for new versions**, then **Approve** or **Decline**. Nothing is used
until you approve it.

**A new version of a big model**: when you approve, say, `phaethon-code-aegis-v2`, add it to that endpoint's LoRA
setting (its vLLM `--lora-modules`, plus `--enable-lora`). The gateway then asks for it by name.
