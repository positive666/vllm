# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Aggregate the matched Qwen4 TP4 runs from the results directory."""

import csv
import json
from pathlib import Path

from prepare import JOINT, MAIN, PR

order = ["u3", "p3", "j3", "j4", "p4", "u4"]
arms = {"u": "main", "p": "pr", "j": "joint"}
cases = [
    "short-c1",
    "warm-8k-c1",
    "warm-8k-c4",
    "warm-16k-c1",
    "cold-64k-c1",
    "cold-64k-c4",
    "cold-128k-c1",
    "cold-128k-c4",
]
nums = [12, 12, 16, 8, 4, 8, 4, 8]
lengths = [1024, 123392, 123392, 131584, 65536, 65536, 131072, 131072]
gens = [32, 128, 128, 128, 64, 64, 64, 64]


def read(k):
    return json.loads(Path(k + ".json").read_text(encoding="utf8"))


def q(data, p):
    a = sorted(data)
    u = (len(a) - 1) * p
    i = int(u)
    return a[i] + (a[min(i + 1, len(a) - 1)] - a[i]) * (u - i)


def summary(groups):
    ss = [s for g in groups for s in g["samples"]]
    tt = sum(g["duration_s"] for g in groups)
    out = {"n": len(ss), "tok": sum(s["output_tokens"] for s in ss) / tt}
    for source, key, pct in [
        ("ttft_ms", "ttft50", 0.5),
        ("ttft_ms", "ttft95", 0.95),
        ("tpot_ms", "tpot95", 0.95),
        ("e2e_ms", "e2e50", 0.5),
    ]:
        out[key] = q([s[source] for s in ss], pct)
    return out


def rel(a, b):
    return (b / a - 1) * 100


def equal(x, y):
    assert len(x) == len(y)
    return [sum(a == b for a, b in zip(x, y)), len(x)]


def ex(seq, k):
    return [x[k] for x in seq]


def show(x):
    return f"{x[0]}/{x[1]}"


def runtime(log):
    records = [
        v.removeprefix("QSA_RUNTIME ")
        for v in log.splitlines()
        if v.startswith("QSA_RUNTIME ")
    ]
    assert len(records) == 1, "Missing or duplicate runtime records"
    return json.loads(records[0])


def collect(boot):
    assert Path(boot + ".exit").read_text().strip() == "0"
    log = Path(boot + ".log").read_text(encoding="utf8")
    env = runtime(log)
    assert len(env["gpus"]) == 4 and env["source"].endswith(
        "/" + arms[boot[0]] + "/vllm/__init__.py"
    )
    p = read(boot)
    assert (
        p["source"] == {"u": MAIN, "p": PR, "j": JOINT}[boot[0]]
        and p["arm"] == arms[boot[0]]
    )
    assert ex(p["cases"], "case") == cases
    for g, n, k, gen in zip(p["cases"], nums, lengths, gens, strict=True):
        assert len(g["samples"]) == n
        assert all(
            x["cached_tokens"] == (115200 if g["case"].startswith("warm") else 0)
            and x["input_tokens"] == k
            and x["output_tokens"] == gen
            for x in g["samples"]
        )
        assert abs(summary([g])["tok"] - g["output_tok_per_s"]) < 1e-5
    fixed = read(boot + "-eval")
    natural = read(boot + "-quality")
    assert len(fixed) == len(natural) == 12
    assert all(row["cached"] == 115200 for row in natural)
    with open(boot + "-gpus.csv") as f:
        gpu = [list(map(str.strip, x)) for x in csv.reader(f) if len(x) == 10]
    ids = sorted({x[1] for x in gpu})
    assert len(ids) == 4
    meta = dict(
        fixed=sum(v["answer"] == v["expected"] for v in fixed),
        exact=sum(v["text"].strip() == v["expected"] for v in natural),
        contains=sum(v["contains"] for v in natural),
        stops=sum(v["stop"] == "stop" for v in natural),
        peak_c={g: max(int(x[2]) for x in gpu if x[1] == g) for g in ids},
        thermal=sum("Active" in x[8:10] for x in gpu),
        samples=len(gpu),
    )
    print(boot, meta)
    return p["cases"], fixed, natural, meta


def compare(x, y):
    assert ex(x[2], "input_hash") == ex(y[2], "input_hash")
    out = {
        k: equal(ex(t, "text"), ex(v, "text"))
        for k, t, v in [("fixed16", x[1], y[1]), ("natural", x[2], y[2])]
    }
    for cls in ("short", "warm", "cold"):

        def seq(z, prefix):
            return [
                s["output_sha256"]
                for g in z[0]
                if g["case"].startswith(prefix)
                for s in g["samples"]
            ]

        out[cls] = equal(seq(x, cls), seq(y, cls))
    return out


def percase(runs, group):
    return {
        name: summary([runs[g][0][i] for g in group]) for i, name in enumerate(cases)
    }


def main():
    runs = {
        k: collect(k)
        for k in order
        if Path(k + "-quality.json").exists() and Path(k + ".exit").exists()
    }
    assert set(runs) in ({"p3", "j3", "j4", "p4"}, set(order)), "Incomplete run"
    fingerprint = set()
    for k in runs:
        info = runtime(Path(k + ".log").read_text())
        fingerprint.add(
            (
                tuple(info["python"]),
                info["torch"],
                info["cuda"],
                tuple(info["nccl"]),
                str(Path(info["native"]).resolve()),
                tuple(g["uuid"] for g in info["gpus"]),
            )
        )
    for k, values in runs.items():
        assert values[3]["fixed"] == values[3]["exact"] == values[3]["stops"] == 12, k
    assert len(fingerprint) == 1, "Runtime or GPU order changed"
    compare_rows = {}
    for a, b in [
        ("u3", "u4"),
        ("p3", "p4"),
        ("j3", "j4"),
        ("u3", "p3"),
        ("u4", "p4"),
        ("p3", "j3"),
        ("p4", "j4"),
        ("u3", "j3"),
        ("u4", "j4"),
    ]:
        if a in runs and b in runs:
            diff = compare(runs[a], runs[b])
            compare_rows[a + "-" + b] = diff
            print("hashes", a, b, *(f"{n}={show(z)}" for n, z in diff.items()))
    table = {k: percase(runs, [k]) for k in runs}
    for v in arms:
        names = [k for k in runs if k[0] == v]
        if names:
            table[v] = percase(runs, names)
    label = " ".join(arms[a] for a in arms if a in table)
    print(
        "case | output",
        label,
        "| relative change between adjacent arms | TTFT50",
        label,
        "| TPOT95",
        label,
    )
    for name in cases:
        z = [table[k][name] for k in arms if k in table]
        tok = [x["tok"] for x in z]
        print(
            name,
            *[round(t, 3) for t in tok],
            "|",
            *[f"{rel(x, y):+.2f}%" for x, y in zip(tok, tok[1:])],
            "|",
            *[round(x["ttft50"], 2) for x in z],
            "|",
            *[round(x["tpot95"], 3) for x in z],
        )
    for name in cases:
        print(
            name,
            "joint/pr throughput",
            *[
                f"{rel(table['p' + i][name]['tok'], table['j' + i][name]['tok']):+.2f}%"
                for i in "34"
            ],
        )
    if any(v[-1]["thermal"] for v in runs.values()):
        print("WARNING: thermal slowdown samples present, check GPU logs")
    with open("changes.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "comparison",
                "output_tok_s_pct",
                "ttft_p50_pct",
                "ttft_p95_pct",
                "tpot_p95_pct",
                "run_1_tok_s_pct",
                "run_2_tok_s_pct",
            ]
        )
        for name in cases:
            for left, right in [("u", "p"), ("p", "j"), ("u", "j")]:
                if left not in table:
                    continue
                w.writerow(
                    [
                        name,
                        arms[right] + " vs " + arms[left],
                        *[
                            rel(table[left][name][field], table[right][name][field])
                            for field in ("tok", "ttft50", "ttft95", "tpot95")
                        ],
                        *[
                            rel(
                                table[left + i][name]["tok"],
                                table[right + i][name]["tok"],
                            )
                            for i in "34"
                        ],
                    ]
                )
    data = {
        "checks": {k: v[3] for k, v in runs.items()},
        "hash_matches": compare_rows,
        "table": table,
    }
    Path("comparison.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    with open("comparison.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "case",
                "run",
                "n",
                "tok",
                "ttft50",
                "ttft95",
                "tpot95",
                "e2e50",
            ],
        )
        w.writeheader()
        for c in cases:
            for run, values in table.items():
                w.writerow(dict(case=c, run=run, **values[c]))


if __name__ == "__main__":
    main()
