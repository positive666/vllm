# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check long-context retrieval through the HTTP endpoint."""

import asyncio
import json
import os
import sys
from pathlib import Path

import aiohttp
import regex as re
from bench_main_ab import make_archive, suffix
from transformers import AutoTokenizer

URL = "http://127.0.0.1:18061"


async def finish(session, ids, salt, n):
    request = dict(
        model="qwen4-qsa",
        prompt=ids,
        max_tokens=n,
        temperature=0,
        seed=17,
        ignore_eos=True,
        cache_salt=salt,
    )
    async with session.post(f"{URL}/v1/completions", json=request) as response:
        body = await response.json()
        if response.status != 200:
            raise RuntimeError(body)
    usage = body["usage"]
    assert usage["prompt_tokens"] == len(ids) and usage["completion_tokens"] == n
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return body["choices"][0]["text"], cached


async def main():
    tokenizer = AutoTokenizer.from_pretrained(
        os.environ["MODEL"], trust_remote_code=True
    )
    prefix = make_archive(tokenizer, 115200)
    cases = []
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(force_close=True),
        trust_env=False,
        timeout=aiohttp.ClientTimeout(total=180),
    ) as session:
        salt = "qsa-accuracy"
        _, cached = await finish(session, prefix, salt, 1)
        assert cached == 0
        for extra in (4096, 8192, 16384):

            async def evaluate(i, extra):
                ids = suffix(tokenizer, prefix, extra + i, i + extra)
                expected = "ABCD"[i]
                generated, cached = await finish(session, ids, salt, 16)
                letter = re.search(r"\b[ABCD]\b", generated)
                assert cached == len(prefix), cached
                return dict(
                    extra=extra + i,
                    expected=expected,
                    text=generated,
                    answer=letter.group() if letter else None,
                )

            cases.extend(await asyncio.gather(*(evaluate(i, extra) for i in range(4))))
    output = Path(sys.argv[1])
    output.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    correct = sum(case["answer"] == case["expected"] for case in cases)
    print(f"Long-context retrieval {correct}/{len(cases)}", flush=True)
    assert correct == len(cases), cases


if __name__ == "__main__":
    asyncio.run(main())
