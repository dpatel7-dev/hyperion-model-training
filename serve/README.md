# Hyperion's models on RunPod's API

Use the models from anywhere, without a GPU of your own: RunPod runs them **only while you ask them something**
(Serverless), so you pay for seconds, not hours. There are three endpoints:

| Endpoint | Has | Runs on |
|---|---|---|
| **hyperion** (this folder's worker) | Kepler, Hermes and Orion of every line (Primal, Nyx, and Aether and Aether-LTS once they're trained), and the sim | CPU (no GPU needed) |
| **phaethon-nyx** | Phaethon-Nyx (8B), the one you talk to | a 48 GB GPU, `serve/llm` (or RunPod's vLLM worker) |
| **phaethon-code-nyx** | Phaethon-Code-Nyx (27B and what it learned) | an 80 GB GPU, `serve/llm` (or RunPod's vLLM worker) |

Every one wakes up fast, with **peachytime** (the preloader, below).

Everyone gets the same models and the same limits: a person or a company (see SPEC.md, "The API").

## Before you start

- Nyx is trained and saved (the training README), so Hugging Face has your private repos **hyperion-nyx**,
  **phaethon-nyx** and **phaethon-code-nyx** (Primal's is **hyperion-models**).
- A Hugging Face **Read** token: on huggingface.co, your picture → **Settings** → **Access Tokens** →
  **Create new token**, type **Read**. Copy it. The endpoints use it to fetch your private models.
- A RunPod **API key**, to call them: on runpod.io, **Settings** → **API Keys** → **Create API Key** (Read/Write
  is fine, or "restricted" to the endpoints). Copy it. Keep it secret: anyone with it can run your endpoints.

## 1. The hyperion endpoint (Kepler, Hermes, Orion, the sim)

1. On runpod.io, go to **Serverless** → **New Endpoint** → **GitHub Repo** (connect GitHub the first time; let
   it see `dpatel7-dev/hyperion-model-training`).
2. Choose **dpatel7-dev/hyperion-model-training**, branch **main**.
3. Build settings:
   - **Dockerfile path:** `serve/Dockerfile`
   - **Build context:** the repo's root (leave it as it is)
4. Endpoint settings:
   - **Endpoint name:** `hyperion`
   - **Worker type: CPU** if it's offered (the models are small and need no GPU); otherwise the smallest GPU.
   - **Active workers: 0** (nothing runs, and nothing costs, while nobody's asking). **Max workers: 2.**
   - **Idle timeout:** 30 seconds (a worker stays warm that long after a request, so the next one is quick).
   - **Container disk:** 10 GB.
   - **Environment variables:** `HF_TOKEN` = your Read token (click the lock to make it a secret), and
     `HF_USER` = `dpateldev7`.
5. **Create** (or **Deploy**). RunPod builds it from GitHub (a few minutes; the **Builds** tab shows it).
   When it's done, the endpoint's page shows its **ID** (like `abc123xyz`). Copy it.
6. **Try it** on the endpoint's **Requests** tab: paste this and click **Run**:
   ```
   {"input": {"do": "list"}}
   ```
   The first request is slow (a worker starts and fetches your models, about a minute); after that, quick.
   It answers with every model it has, by line, and the sim's situations.

From your own computer (any computer with Python; nothing to install):
```
export RUNPOD_API_KEY=your-api-key
python3 serve/client.py YOUR_ENDPOINT_ID list
python3 serve/client.py YOUR_ENDPOINT_ID sim company
python3 serve/client.py YOUR_ENDPOINT_ID ask "Dinner was $84.50 plus an 18% tip, split 3 ways. How much each?"
python3 serve/client.py YOUR_ENDPOINT_ID hermes '{"skill": "ev", "fleet": 40}'
```
(On Windows, use `set RUNPOD_API_KEY=your-api-key` instead of `export`.)

What you can ask it (`"do"`):

| do | What | Example input |
|---|---|---|
| `list` | what's here | `{}` |
| `sim` | every model in a situation | `{"situation": "storm", "line": "nyx"}` |
| `hermes` | a day of one skill, or a fleet's totals | `{"skill": "ev", "fleet": 40, "like": {"arrive": 18}}` |
| `decide` | Hermes's next move for your real thing(s), one row each | `{"skill": "battery", "observe": [[...12 numbers...]]}` |
| `plan` | Orion: a crew's day | `{"jobs": "job,minutes,priority\n...", "people": "name,start,end\n..."}` |
| `replan` | Orion: the day changed | `{"jobs": "...", "people": "...", "at": "11:00", "late": {"Fix the boiler": 40}, "add": "job,minutes,priority\n..."}` |
| `trade` | Kepler's trader on a market | `{"prices": "date,close\n..."}` |
| `portfolio` | Kepler: several markets, one account | `{"prices": ["date,close\n...", "..."], "names": ["fund A", "fund B"]}` |
| `ask` | Kepler, the calculator | `{"question": "...", "table": "csv..."}` |
| `batch` | up to 50 of these at once | `{"jobs": [{"do": "decide", ...}, {"do": "plan", ...}]}` |
| `tools`, `tool` | Phaethon's own tools, run with your files (Helios uses these for Phaethon-Nyx) | `{"name": "plan_jobs", "args": {...}, "files": {"jobs.csv": "..."}}` |
| `computer` | one step on a model's own computer (below) | `{"computer": "chat-1a2b...", "model": "phaethon", "name": "run", "args": {"command": "ls"}}` |

Every request can say `"line": "primal"`, `"line": "nyx"` (the default, the newest trained line), and, once
they're trained, `"line": "aether"` or `"line": "aether-lts"` (always Aether 1.0's files, tagged `aether-1.0`).

**Each model's own computer** (`computer/host.py`): a private Linux home folder, a terminal, its files and a web
browser, one step per request, saved in between. It needs somewhere every worker can reach, so it only works with a
network volume attached (computers live in `/runpod-volume/computers`), and Phaethon Code next to the other repos
(its box runs the commands: add `Phaetheon-Code` to the repos the worker clones). Each command gets at most a
minute, each home folder at most 200 MB, and a computer nobody has used for 30 days is deleted. `{"look": true}`
returns a computer's whole record (what Helios draws), `{"forget": true}` deletes it. When it's set up, `tools`
also returns the computer's tools (`"computer": {"system": ..., "tools": [...]}`), and Helios offers them.

**Optional, quicker starts:** a **Network Volume** (Storage → New Network Volume, 10 GB, in the same region),
attached to the endpoint. peachytime keeps your models there (`/runpod-volume/hyperion`), so a new worker
doesn't fetch them again.

## 2. The phaethon-nyx endpoint

**The quickest to wake: this repo's own language-model worker** (peachytime is built in):

1. **Serverless** → **New Endpoint** → **GitHub Repo** → `dpatel7-dev/hyperion-model-training`, branch **main**,
   **Dockerfile path** `serve/llm/Dockerfile`.
2. **GPU:** 48 GB (like an L40S). **Allowed CUDA versions:** 13.0 and newer. **Active workers: 0**, **max workers: 1**,
   **idle timeout** 30 s, **FlashBoot** on.
3. **Environment variables:** `LLM_PRESET` = `phaethon-nyx`, `HF_TOKEN` = your Read token (a secret).
4. **Model (cached models):** `dpateldev7/phaethon-nyx`, if RunPod offers it for a private model (with your token);
   if not, leave it empty: the worker downloads it when it starts.

Or, **RunPod's ready-made vLLM worker** (it doesn't have peachytime's wake-ahead, but the settings below help):

1. **Serverless** → **New Endpoint** → **vLLM** (RunPod's ready-made worker for language models).
2. **Model:** `dpateldev7/phaethon-nyx`. **Hugging Face token:** your Read token.
3. **GPU:** 48 GB (like an L40S or an RTX A6000). **Active workers: 0**, **max workers: 1**.
4. **Environment variables** (some are on the form already; add the rest):

   | Variable | Value |
   |---|---|
   | `MAX_MODEL_LEN` | `16384` |
   | `ENABLE_AUTO_TOOL_CHOICE` | `true` |
   | `TOOL_CALL_PARSER` | `hermes` |
   | `OPENAI_SERVED_MODEL_NAME_OVERRIDE` | `phaethon-nyx` |

5. **Deploy**, and copy its ID. Try it:
   ```
   python3 serve/client.py PHAETHON_ENDPOINT_ID chat "What should I check before a long drive in the snow?"
   ```
   Its address for any OpenAI-style program is `https://api.runpod.ai/v2/PHAETHON_ENDPOINT_ID/openai/v1`
   (with your RunPod API key as the key, and the model `phaethon-nyx`).

## 3. The phaethon-code-nyx endpoint

With this repo's worker (quickest to wake): the same as phaethon-nyx's, with `LLM_PRESET` = `phaethon-code-nyx`,
an 80 GB GPU (an H100), and the cached model `Qwen/Qwen3.8-27B-FP8`. It fetches what Phaethon-Code-Nyx learned
from your private repo as it starts, and answers as the model `phaethon-code`.

Or with RunPod's vLLM worker:

1. **Serverless** → **New Endpoint** → **vLLM**.
2. **Model:** `Qwen/Qwen3.8-27B-FP8` (Phaethon Code's brain). **Hugging Face token:** your Read token (it also
   fetches what Phaethon-Code-Nyx learned, from your private repo).
3. **GPU:** 80 GB (an H100 or A100). **Active workers: 0**, **max workers: 1**.
4. **Environment variables:**

   | Variable | Value |
   |---|---|
   | `MAX_MODEL_LEN` | `32768` |
   | `ENABLE_AUTO_TOOL_CHOICE` | `true` |
   | `TOOL_CALL_PARSER` | `hermes` |
   | `VLLM_EXTRA_ARGS` | `--enable-lora --max-lora-rank 32 --lora-modules phaethon-code=dpateldev7/phaethon-code-nyx` |

5. **Deploy**, copy its ID, and use Phaethon Code with it from your own computer:
   ```
   cd Phaetheon-Code
   export RUNPOD_API_KEY=your-api-key
   python3 coder.py --runpod CODE_ENDPOINT_ID --project examples/shop --test "python3 -m unittest -q" "make the tests pass"
   ```
   It asks for the model `phaethon-code` (Phaethon-Code-Nyx); `Qwen/Qwen3.8-27B-FP8` is the plain brain.

## peachytime: quick wakes, for every endpoint

Every endpoint sleeps when nobody's asking (that's why it costs nothing then), so the first request after a quiet
spell waits while a worker starts and its model loads. **peachytime** (`peachytime/`) makes that short:

- **The moment a worker starts**, before any request reaches it, it loads the model: the hyperion worker fetches and
  loads every trained line; the language-model worker (`serve/llm`) finds the model on the machine (RunPod's cached
  models), reads its files into memory with many reads at once while the model server starts, only prepares the
  batch sizes it will use, and keeps vLLM's compiled kernels on a network volume if the endpoint has one (later wakes
  skip the compiling).
- **It says how far it's got:** send `{"input": {"do": "peachytime"}}`. The answer comes at once: `stage` (finding
  the model, reading the weights into memory, loading into the GPUs, ready), `progress`, `seconds`, and once it's
  ready, `ready_after` (how long the wake took).
- **Wake it before you need it:** send `{"input": {"do": "peachytime", "hold": 180}}` when someone opens your app
  or a chat, not when they press send. The worker starts loading while they type, and stays awake for up to
  180 seconds, or until it has answered a real request (then the idle timeout keeps it warm). Helios and the Aegis
  gateway do this by themselves. A held worker is billed like a working one, so keep holds short.

On RunPod's own vLLM worker (no peachytime inside), add these environment variables for quicker starts:
`SAFETENSORS_LOAD_STRATEGY` = `prefetch`, `MAX_NUM_SEQS` = `8`, and, with a network volume attached,
`VLLM_CACHE_ROOT` = `/runpod-volume/vllm_cache`. Waking it ahead is a tiny real request instead:
`{"input": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}}`.

## What it costs

Nothing while nobody's asking (0 active workers). Each request pays for the seconds a worker runs: a CPU worker
costs a fraction of a cent a minute; a 48 GB GPU about $0.0005-0.0007 a second, an 80 GB one about $0.001-0.0015
(RunPod's Serverless page shows today's prices). The first request after a quiet spell waits for a worker to
start (a cold start): seconds for hyperion, a minute or two for the big models.

## Helios

Helios (its own repo, and an app in pca) uses all three: give it the three endpoint IDs and your API key once,
and it calls whichever model a question needs, or the one you choose.
