# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""HTTP E2E for independent upstream and patch server boots."""

import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import aiohttp
import numpy as np
from transformers import AutoTokenizer

from vllm.benchmarks.lib.endpoint_request_func import StreamedResponseHandler


def make_archive(tokenizer, size):
    cards = "\n".join(
        f"Archive code for {name} is {letter}."
        for name, letter in zip(("Atlas", "Cedar", "Jade", "Sable"), "ABCD")
    )
    filler = "\n".join(
        f"Shipment {i} has priority {23 * i % 97} and route {101 * i % 533}."
        for i in range(size // 8 + 1)
    )
    tokens = tokenizer.encode(cards + "\n" + filler, add_special_tokens=False)
    assert len(tokens) >= size
    return tokens[:size]


def suffix(tokenizer, context, length, i):
    names = ("Atlas", "Cedar", "Jade", "Sable")
    marker = tokenizer.encode(f"\nDocument {i}.\n", add_special_tokens=False)
    prompt = tokenizer.encode(
        f"\nWhat is the archive code for {names[i % 4]}? "
        "Answer with exactly one letter A, B, C, or D.\nAnswer:",
        add_special_tokens=False,
    )
    return context + marker + context[-(length - len(marker) - len(prompt)) :] + prompt


async def request(session, url, tokens, salt, generated):
    payload = {
        "model": "qwen4-qsa",
        "prompt": tokens,
        "temperature": 0,
        "seed": 17,
        "max_tokens": generated,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": salt,
    }
    started = time.perf_counter()
    first = None
    last = None
    usage = None
    fragments = []
    done = False
    parser = StreamedResponseHandler()
    async with session.post(f"{url}/v1/completions", json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {await response.text()}")
        async for chunk in response.content.iter_any():
            for message in parser.add_chunk(chunk):
                if not message.startswith("data:"):
                    continue
                encoded = message.removeprefix("data:").strip()
                if encoded == "[DONE]":
                    done = True
                    continue
                event = json.loads(encoded)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                if event.get("choices"):
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    fragments.extend(
                        choice.get("text", "") for choice in event["choices"]
                    )
                if event.get("usage"):
                    usage = event["usage"]
    assert done and usage is not None and first is not None and last is not None
    assert usage["prompt_tokens"] == len(tokens), usage
    assert usage["completion_tokens"] == generated, usage
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    decoded = "".join(fragments)
    return {
        "ttft_ms": 1000 * (first - started),
        "e2e_ms": 1000 * (last - started),
        "tpot_ms": 1000 * (last - first) / max(1, generated - 1),
        "cached_tokens": cached,
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "output_sha256": hashlib.sha256(decoded.encode()).hexdigest(),
        "answer_prefix": decoded[:24],
    }


async def batch(session, url, inputs, salts, output_len, concurrency):
    slots = asyncio.Semaphore(concurrency)

    async def send(ids, salt):
        async with slots:
            return await request(session, url, ids, salt, output_len)

    started = time.perf_counter()
    rows = await asyncio.gather(*(send(ids, salt) for ids, salt in zip(inputs, salts)))
    return rows, time.perf_counter() - started


async def run(args):
    tokenizer = AutoTokenizer.from_pretrained(
        os.environ["MODEL"], trust_remote_code=True
    )
    prefix = make_archive(tokenizer, 115200)
    cold = make_archive(tokenizer, 131072)
    short = make_archive(tokenizer, 1024)
    cases = [
        ("short-c1", 1, 12, 32, 0, short),
        ("warm-8k-c1", 1, 12, 128, 8192, prefix),
        ("warm-8k-c4", 4, 16, 128, 8192, prefix),
        ("warm-16k-c1", 1, 8, 128, 16384, prefix),
        ("cold-64k-c1", 1, 4, 64, 0, cold[:65536]),
        ("cold-64k-c4", 4, 8, 64, 0, cold[:65536]),
        ("cold-128k-c1", 1, 4, 64, 0, cold),
        ("cold-128k-c4", 4, 8, 64, 0, cold),
    ]
    report = {"arm": args.arm, "run": args.run, "source": args.source, "cases": []}
    connector = aiohttp.TCPConnector(limit=8, limit_per_host=8, force_close=True)
    async with aiohttp.ClientSession(
        connector=connector, trust_env=False, timeout=aiohttp.ClientTimeout(total=210)
    ) as session:
        for name, concurrency, size, output_len, extra, context in cases:
            if args.only and name not in args.only:
                continue
            tokens = [
                suffix(tokenizer, context, extra, i) if extra else context
                for i in range(size)
            ]
            expected = len(context) if extra else 0
            if extra:
                seeded = await request(session, args.url, context, name, 1)
                assert seeded["cached_tokens"] == 0, seeded
            warmup = [
                suffix(tokenizer, context, extra, size + i) if extra else context
                for i in range(concurrency)
            ]
            warmup_salts = [
                name if extra else f"{name}-warmup-{i}" for i in range(concurrency)
            ]
            warmed, _ = await batch(
                session, args.url, warmup, warmup_salts, 8, concurrency
            )
            assert all(row["cached_tokens"] == expected for row in warmed)
            salts = [name if extra else f"{name}-{i}" for i in range(size)]
            samples, duration = await batch(
                session, args.url, tokens, salts, output_len, concurrency
            )
            assert all(row["cached_tokens"] == expected for row in samples)
            result = {
                "case": name,
                "concurrency": concurrency,
                "requests": len(samples),
                "duration_s": duration,
                "output_tok_per_s": sum(row["output_tokens"] for row in samples)
                / duration,
                "requests_per_s": len(samples) / duration,
                "samples": samples,
            }
            for key in ("ttft_ms", "e2e_ms", "tpot_ms"):
                latencies = [row[key] for row in samples]
                for percentile in (50, 95):
                    result[f"{key}_p{percentile}"] = float(
                        np.percentile(latencies, percentile)
                    )
            report["cases"].append(result)
            args.output.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            print(
                json.dumps({k: v for k, v in result.items() if k != "samples"}),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["main", "pr", "joint"], required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18061")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    asyncio.run(run(parser.parse_args()))
