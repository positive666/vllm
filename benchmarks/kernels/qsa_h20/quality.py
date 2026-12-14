# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Natural-stop, greedy TP4 retrieval from 12 records in a shared prefix."""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

import aiohttp
import regex as re
from bench_main_ab import make_archive
from transformers import AutoTokenizer

url = "http://127.0.0.1:18061/v1/completions"
salt = "qsa-natural-v1"
labels = [
    "Orchid",
    "Cobalt",
    "Birch",
    "Lime",
    "Ruby",
    "Topaz",
    "Snow",
    "Flint",
    "Lilac",
    "Silver",
    "Indigo",
    "Copper",
]
keys = [str((i * 34729 + 17291) % 90000 + 10000) for i in range(12)]


async def serve(session, ids, limit):
    data = dict(
        model="qwen4-qsa",
        prompt=ids,
        seed=17,
        temperature=0,
        max_tokens=limit,
        cache_salt=salt,
        ignore_eos=False,
    )
    async with session.post(url, json=data) as response:
        body = await response.json()
        if response.status != 200:
            raise RuntimeError(str(body)[:320])
    u = body["usage"]
    assert u["prompt_tokens"] == len(ids)
    choice = body["choices"][0]
    return (
        choice["text"],
        choice["finish_reason"],
        (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        u["completion_tokens"],
    )


async def main():
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"], trust_remote_code=True)

    def enc(txt):
        return tok.encode(txt, add_special_tokens=False)

    def prompt(msg):
        fmt = tok.apply_chat_template(
            [{"role": "user", "content": "ARCHIVE_SENTINEL" + msg}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        return fmt.split("ARCHIVE_SENTINEL")

    pre = enc(prompt("")[0])
    prefix = pre + make_archive(tok, 115200 - len(pre))
    for i, (name, key) in enumerate(zip(labels, keys)):
        start = 2500 + 9200 * ((i * 5) % 12)
        value = enc(f"\nThe unique access number of {name} is {key}.\n")
        prefix[start : start + len(value)] = value
    assert len(prefix) == 115200
    out = []
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True),
        trust_env=False,
        timeout=aiohttp.ClientTimeout(total=180),
    ) as session:
        _, _, n, _ = await serve(session, prefix, 1)
        assert n == 0

        async def one(i):
            extra = [4096, 8192, 16384][i // 4] + i % 4
            marker = enc(f"\nQuery record {i}.\n")
            end = enc(
                prompt(
                    f"\nWhat is the unique access number of {labels[i]}?"
                    " Reply with only the five digits."
                )[1]
            )
            # Filler has no access numbers.
            tail = make_archive(tok, extra)
            ids = prefix + marker + tail[: extra - len(marker) - len(end)] + end
            assert len(ids) == len(prefix) + extra
            ans, reason, hit, num = await serve(session, ids, 96)
            assert hit == len(prefix), (hit, i)
            return dict(
                i=i,
                extra=extra,
                expected=keys[i],
                text=ans,
                stop=reason,
                cached=hit,
                length=num,
                correct=ans.strip() == keys[i],
                contains=re.findall(r"\b\d{5}\b", ans) == [keys[i]],
                input_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            )

        for j in (0, 4, 8):
            out.extend(await asyncio.gather(*(one(i) for i in range(j, j + 4))))
            Path(sys.argv[1]).write_text(json.dumps(out, indent=2))
    print(
        "Natural",
        sum(x["correct"] for x in out),
        "of",
        len(out),
        "stops",
        sum(x["stop"] == "stop" for x in out),
        flush=True,
    )

    if not all(x["correct"] and x["stop"] == "stop" for x in out):
        raise RuntimeError("Natural-stop retrieval failed. Check the saved replies.")


if __name__ == "__main__":
    asyncio.run(main())
