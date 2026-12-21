# DGX Agent Swarm

Two tools for running local Qwen models on an NVIDIA DGX Spark. The first, `orchestrator.py`, is a benchmark: it runs 30 agents, split into five "workforces" (sales outreach, support triage, code review, research, ops QA). A separate verifier model checks every answer to see whether the agent did the task it was given. The second, `scout.py`, runs all the time. It uses a self-hosted SearXNG to search for parks and recreation departments, has a local model pull out contact details, and saves them to SQLite. A guard throws out any email or phone number that does not appear word for word on the source page.

Everything talks to an OpenAI-compatible endpoint (vLLM or Ollama), so there is no API cost.

## What's here

| Path | What it is |
|---|---|
| `orchestrator.py` | Runs the workforces through a concurrency-limited pool, verifies each output, writes `results.jsonl` and prints an on-task rate per workforce |
| `config.yaml` | Model endpoints, concurrency cap, and the five workforces (persona plus tasks) |
| `scout.py` | Search, fetch, extract, verbatim guard, store; honors robots.txt and rate-limits each host |
| `scout_config.yaml` | SearXNG URL, model endpoint, crawl pacing, query templates and target states |
| `scout.service` | systemd unit for running the scout around the clock |
| `docker-compose.yml`, `searxng/settings.yml` | SearXNG container with JSON output on and the limiter off |
| `requirements.txt` | Python dependencies |
| `docs/setup-guide.md` | Full setup notes: hardware limits, model choices, serving with vLLM or Ollama, running both tools |

## How to use

```bash
pip install -r requirements.txt

# Benchmark (point config.yaml at your vLLM/Ollama server first)
python orchestrator.py --config config.yaml --limit 2   # smoke test, 2 tasks per workforce
python orchestrator.py --config config.yaml             # full run

# Scout
openssl rand -hex 32        # paste into searxng/settings.yml as secret_key
docker compose up -d
python scout.py --config scout_config.yaml --once --verbose
```

Before running the scout, set `crawl.user_agent` in `scout_config.yaml` to include your own contact address. For the systemd unit, replace `youruser` and the paths in `scout.service`. See `docs/setup-guide.md` for the details.

Built with Claude.
