# DGX Spark Agent Swarm — setup for tonight

Goal: 30 subagents, organized into a handful of "B2B workforce" pods (sales
outreach, support triage, code review, research, ops/QA), running against
**local Qwen models only** (no API cost), executed in concurrency-limited
batches, with every worker output checked by a verifier model before it's
accepted as "on task."

## Reality check on the hardware

DGX Spark = **one** GB10 Grace Blackwell chip, 128GB **unified** CPU/GPU
memory, ~273GB/s memory bandwidth. That's a lot of capacity but modest
bandwidth compared to a datacenter GPU — so:

- You will NOT get 30 workers generating simultaneously at good speed. The
  win is running them in **batches** (this is why continuous-batching
  servers like vLLM matter — they interleave many in-flight requests
  efficiently even on one GPU).
- Two models loaded at once (a small worker model + a bigger verifier model)
  comfortably fit in 128GB in 4-bit/AWQ quantization, with room left for KV
  cache across a batch of ~8-10 concurrent requests.

## Model choices

| Role | Model | Quant | Why |
|---|---|---|---|
| Worker (x30 agents share this) | `Qwen2.5-14B-Instruct` or `Qwen3-14B` | AWQ / GGUF Q4_K_M | Small enough for real concurrency, still competent at short structured tasks |
| Verifier / manager | `Qwen2.5-32B-Instruct` or `Qwen3-32B` | AWQ / GGUF Q4_K_M | Stronger judgment for "did this worker actually do the assigned task" |

If you hit memory pressure, drop the worker model to 7-8B — verification
quality matters more than worker size here.

## Step 1 — get the models (on the DGX)

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download Qwen/Qwen2.5-14B-Instruct-AWQ --local-dir ~/models/qwen-worker
huggingface-cli download Qwen/Qwen2.5-32B-Instruct-AWQ --local-dir ~/models/qwen-verifier
```

(Swap in Qwen3 repo ids if you prefer those — same flow.)

## Step 2 — serve them

Try vLLM first (best batching). NVIDIA ships Spark-specific containers/wheels
because stock PyPI vLLM wheels lag on brand-new Blackwell (sm_121) support —
check `nvcr.io/nvidia/vllm` or the DGX Spark playbook if plain `pip install
vllm` fails to run on the GPU. Fallback: `llama.cpp`'s server or Ollama both
have working ARM+CUDA builds for GB10 today and are the safer bet if you're
short on time.

**vLLM (preferred):**
```bash
# worker model, port 8000
vllm serve ~/models/qwen-worker --port 8000 --gpu-memory-utilization 0.35 \
  --max-model-len 8192 --served-model-name worker

# verifier model, port 8001 (run in a second terminal/tmux pane)
vllm serve ~/models/qwen-verifier --port 8001 --gpu-memory-utilization 0.45 \
  --max-model-len 8192 --served-model-name verifier
```

**Ollama fallback:**
```bash
ollama pull qwen2.5:14b-instruct-q4_K_M
ollama pull qwen2.5:32b-instruct-q4_K_M
OLLAMA_NUM_PARALLEL=8 ollama serve   # exposes OpenAI-compatible API on :11434/v1
```
If using Ollama, set both `worker.base_url` and `verifier.base_url` in
`config.yaml` to `http://<dgx-ip>:11434/v1` and use the two model tags as
`model:` names instead of `worker`/`verifier`.

## Step 3 — run the orchestrator

Copy this folder to the DGX (or run it from your Mac pointed at the DGX's IP
— it's just HTTP calls, no GPU needed locally):

```bash
cd dgx-agent-swarm
pip install -r requirements.txt
python orchestrator.py --config config.yaml
```

Edit `config.yaml` to change the 5 workforces, their personas/tasks, worker
counts, or the global concurrency cap (`max_concurrency`, default 6 — raise
it once you've confirmed the box keeps up).

## Step 4 — check results (benchmark)

Everything lands in `results.jsonl` (one record per worker run: task,
output, verifier verdict, latency) plus a printed summary of on-task rate
per workforce. Start with a small run (drop each workforce to 2 workers) to
confirm the pipeline end-to-end before scaling to the full 30.

---

# Scout — 24/7 parks & rec discovery

Separate from the benchmark. This one does real work: finds parks &
recreation organizations continuously and banks them in SQLite for outreach.

**The model never touches the web.** SearXNG runs the search, `trafilatura`
strips the page to text, and Qwen only ever sees text that's already in the
prompt — same as any other agent harness.

## Step 1 — start SearXNG

```bash
openssl rand -hex 32   # paste into searxng/settings.yml as secret_key
docker compose up -d
curl "http://localhost:8888/search?q=test&format=json" | head -c 200
```

That `curl` is the real check. If it returns HTML or a 403 instead of JSON,
`search.formats` didn't take — stock SearXNG serves HTML only and the
limiter blocks programmatic requests. Both are already overridden in
`searxng/settings.yml`; make sure the volume mounted.

## Step 2 — run the scout

```bash
python scout.py --config scout_config.yaml --once --verbose   # one cycle, watch it
python scout.py --config scout_config.yaml                    # continuous
```

Edit `scout_config.yaml` to change states, query templates, or crawl pacing.
Defaults are deliberately slow: 15s between hits on the same host, 30s
between queries, robots.txt honored. These are municipal `.gov` sites.

## Step 3 — run it as a service

```bash
sudo cp scout.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now scout
journalctl -u scout -f
```

Adjust `User` and paths in `scout.service` first.

## What lands in the DB

`scout.db` → `orgs` table: org name, type, city/state, contact name/title,
email, phone, source URL, signals (e.g. "passed $2M bond measure"), plus a
`drafted` flag the drafter will consume.

**The verbatim guard:** a 14B model will confidently invent an email
address. Before anything is stored, every email and phone must appear
literally in the fetched page text — emails matched case-insensitively,
phones digit-normalized so reformatting doesn't false-positive. Anything
that fails is nulled out and recorded in `guard_flags`. Check that column
periodically; a high rate means the worker model is too small for extraction
and should move to the 32B.

## Not built yet

- **`drafter.py`** — reads undrafted orgs, writes outreach against the
  Rebound template, queues to Gmail drafts. Never sends; you approve a batch.
  Must dedupe against full mail history (including trash) before queueing.
- **`provocateur.py`** — daily, reads the last 24h of scout findings and
  appends grounded angles to `ideas.md`.
