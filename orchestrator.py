#!/usr/bin/env python3
"""Runs a swarm of workforces (each = persona + N worker tasks) against a
local worker model, then checks every output against its original task with
a separate verifier model. Designed for one GPU serving two models, so all
requests share a single concurrency-limited pool.
"""
import argparse
import asyncio
import json
import re
import time

import yaml
from openai import AsyncOpenAI

VERIFIER_SYSTEM = """You are a strict QA reviewer for an AI agent workforce.
You will be given: the agent's role/persona, the task it was assigned, and
the agent's output. Judge ONLY whether the output actually addresses the
assigned task and stays within the persona's role — not writing quality.

Respond with ONLY a JSON object, no other text:
{"on_task": true or false, "score": 0.0-1.0, "notes": "one short sentence"}
"""


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def parse_verdict(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    # A verdict clipped by the token cap still carries its answer: on_task and score
    # are emitted before the free-text notes, so salvage them rather than discarding
    # a real judgment because the prose field got cut.
    on_task = re.search(r'"on_task"\s*:\s*(true|false)', raw)
    score = re.search(r'"score"\s*:\s*([0-9]*\.?[0-9]+)', raw)
    if on_task:
        return {"on_task": on_task.group(1) == "true",
                "score": float(score.group(1)) if score else None,
                "notes": "recovered from a truncated verdict"}
    return {"on_task": None, "score": None, "notes": f"unparseable verdict: {raw[:200]}"}


async def run_worker(client, cfg, persona, task, sem):
    async with sem:
        start = time.time()
        try:
            resp = await client.chat.completions.create(
                model=cfg["model"],
                messages=[
                    # Qwen3's chat template appends a bare " /think" or " /no_think" mode
                    # switch to the last user message. Undelimited, it reads as part of a
                    # short code snippet - a worker reviewing `return a / b` reported a bug
                    # in the "/think term". Fencing the task keeps the switch outside it.
                    {"role": "system", "content": persona.strip()},
                    {"role": "user", "content": f"<task>\n{task}\n</task>"},
                ],
                temperature=0.4,
                max_tokens=2000,
            )
            output = resp.choices[0].message.content or ""
            # a reasoning model can spend the whole cap thinking and answer nothing
            error = None if output.strip() else f"empty output (finish_reason={resp.choices[0].finish_reason})"
        except Exception as e:
            output = ""
            error = str(e)
        return output, error, time.time() - start


async def run_verifier(client, cfg, persona, task, output, sem):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=cfg["model"],
                messages=[
                    {"role": "system", "content": VERIFIER_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"PERSONA:\n{persona.strip()}\n\n"
                            f"<task>\n{task}\n</task>\n\n"
                            f"<agent_output>\n{output}\n</agent_output>\n\n/no_think"
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=1200,
            )
            # Qwen3 reasons before answering and Ollama keeps that out of `content`,
            # so a tight cap spends the whole budget thinking and returns "".
            choice = resp.choices[0]
            content = choice.message.content or ""
            if not content.strip():
                return {"on_task": None, "score": None,
                        "notes": f"verifier returned empty content (finish_reason={choice.finish_reason})"}
            return parse_verdict(content)
        except Exception as e:
            return {"on_task": None, "score": None, "notes": f"verifier error: {e}"}


async def run_job(worker_client, verifier_client, worker_cfg, verifier_cfg, sem, workforce, idx, persona, task, results_lock, out_f):
    output, error, latency = await run_worker(worker_client, worker_cfg, persona, task, sem)
    if error:
        verdict = {"on_task": False, "score": 0.0, "notes": f"worker error: {error}"}
    else:
        verdict = await run_verifier(verifier_client, verifier_cfg, persona, task, output, sem)

    record = {
        "workforce": workforce,
        "worker_idx": idx,
        "task": task,
        "output": output,
        "error": error,
        "verdict": verdict,
        "latency_sec": round(latency, 2),
    }
    async with results_lock:
        out_f.write(json.dumps(record) + "\n")
        out_f.flush()
    status = "OK" if verdict.get("on_task") else "FLAGGED"
    print(f"[{workforce}#{idx}] {status} score={verdict.get('score')} ({latency:.1f}s)")
    return record


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="cap tasks per workforce, for a smoke test")
    parser.add_argument("--out", default="results.jsonl")
    args = parser.parse_args()

    cfg = load_config(args.config)
    max_concurrency = args.max_concurrency or cfg.get("max_concurrency", 6)
    sem = asyncio.Semaphore(max_concurrency)
    results_lock = asyncio.Lock()

    worker_cfg = cfg["worker"]
    verifier_cfg = cfg["verifier"]
    worker_client = AsyncOpenAI(base_url=worker_cfg["base_url"], api_key=worker_cfg.get("api_key", "not-needed"))
    verifier_client = AsyncOpenAI(base_url=verifier_cfg["base_url"], api_key=verifier_cfg.get("api_key", "not-needed"))

    jobs = []
    with open(args.out, "w") as out_f:
        for wf in cfg["workforces"]:
            tasks = wf["tasks"][: args.limit] if args.limit else wf["tasks"]
            for idx, task in enumerate(tasks):
                jobs.append(
                    run_job(
                        worker_client, verifier_client, worker_cfg, verifier_cfg, sem,
                        wf["name"], idx, wf["persona"], task, results_lock, out_f,
                    )
                )

        print(f"Running {len(jobs)} agent jobs, concurrency={max_concurrency}...")
        records = await asyncio.gather(*jobs)

    summary = {}
    for r in records:
        wf = r["workforce"]
        summary.setdefault(wf, {"total": 0, "on_task": 0})
        summary[wf]["total"] += 1
        if r["verdict"].get("on_task"):
            summary[wf]["on_task"] += 1

    print("\n=== Summary ===")
    for wf, s in summary.items():
        print(f"{wf}: {s['on_task']}/{s['total']} on task")
    print(f"\nFull results: {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
