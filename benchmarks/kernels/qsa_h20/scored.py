# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare grouped QSA with score and selection included, plus two diagnostics."""

import importlib.util
import json
import os as _os
import sys
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import apply_output_gate
from vllm.models.qwen4_exp.nvidia.ops.qsa_grouped_prefill import QSAKVGroupPrefill
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
    qsa_select_paged_prefill as select,
)
from vllm.utils.network_utils import get_open_port

LAYOUT_ONLY = _os.environ["QSA_COMPARE"] == "cd"


def baseline():
    if LAYOUT_ONLY:
        path = Path(__file__).with_name("reference_c.py")
    else:
        path = (
            Path(_os.environ["QSA_OUT_DIR"])
            / "pr/vllm/models/qwen4_exp/nvidia/ops/qsa_grouped_prefill.py"
        )
    name = "vllm.models.qwen4_exp.nvidia.ops._before_local_gate"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.QSAKVGroupPrefill


def run_case(rank, n, group, plans, cache, table):
    """Measure TP4 selection, communication, and attention with synthetic tensors."""
    tp = get_tp_group()
    r, h = n // 2, n // 4
    assert n % 4 == 0 and tp.world_size == 4
    a, c = plans
    torch.manual_seed(1061 + rank)
    q = torch.randn(n + 1, 4, 256, dtype=torch.bfloat16)[1:]
    gate = torch.randn_like(q)
    gate[::31, :, :3] = torch.tensor([-100.0, 0.0, 100.0], dtype=q.dtype)

    torch.manual_seed(222)
    iq = torch.randn(n, 4, 128, dtype=torch.bfloat16)
    ik = torch.randn(230, 144, 1, 128, dtype=torch.bfloat16)
    itable = torch.arange(230, dtype=torch.int32).view(1, -1)
    req = torch.zeros(n, dtype=torch.int32)
    pos = 115200 + torch.arange(n, dtype=torch.int64)
    visible = ((pos + 1) // 4).int()
    starts = torch.tensor([0, n], dtype=torch.int32)
    local_starts = torch.tensor([0, h], dtype=torch.int32)
    a_ids, c_ids, r_ids, i_ids = [
        torch.full((n, 512), -1, dtype=torch.int32) for _ in range(4)
    ]
    init = c.launch_query_exchange(q, gate)
    assert init.local_gate
    rows = init.local_rows(rank)
    init.wait()
    mine = slice(rows.start + (rank // 2) * h, rows.start + (1 + rank // 2) * h)

    def prep(x):
        raw = c.launch_query_exchange(x, gate).take_received()
        return raw.view(2, r, 4, 256).transpose(0, 1).contiguous().view(r, 8, 256)

    gq, gg = prep(q), prep(gate)
    real, paired, ret, check_out = [torch.empty_like(q) for _ in range(4)]
    ungated, ideal = torch.empty_like(gq), torch.empty_like(gq)

    def restore(grouped, out):
        src = grouped.view(r, 2, 4, 256).transpose(0, 1).contiguous().view(-1, 4, 256)
        dist.all_to_all_single(
            out, src, init.send_splits, init.receive_splits, group=group
        )

    args = (iq, ik, itable, starts, visible, 2048, 4, n)
    own = (iq[mine], ik, itable, local_starts, visible[mine], 2048, 4, h)
    seq = 115200 + n
    # Fixed synthetic indexer input. In the optimistic arms, the peer's half
    # of the selection is staged ahead of capture. Always recompute our half.
    select(*args, c_ids, seq, tp_group=tp, attention_rows=rows)
    r_ids.copy_(c_ids)
    i_ids.copy_(c_ids)

    def main(k):
        if k == 0:
            ex = a.launch_query_exchange(q, gate)
            select(
                *args,
                a_ids,
                seq,
                tp_group=tp,
                attention_rows=rows if LAYOUT_ONLY else None,
            )
            a.run(
                q,
                cache[0],
                cache[1],
                a_ids,
                table,
                req,
                real,
                gate,
                pos,
                4,
                exchange=ex,
            )
        elif k == 1:
            ex = c.launch_query_exchange(q, gate)
            select(*args, c_ids, seq, tp_group=tp, attention_rows=rows)
            c.run(
                q,
                cache[0],
                cache[1],
                c_ids,
                table,
                req,
                paired,
                gate,
                pos,
                4,
                exchange=ex,
            )
        else:
            ids = r_ids if k == 2 else i_ids
            select(*own, ids[mine], seq)
            qsa_sparse_paged_attention(
                gq,
                cache[0],
                cache[1],
                ids[rows],
                table,
                req[rows],
                True,
                out=ungated if k == 2 else ideal,
                output_gate=None if k == 2 else gg,
                positions=pos[rows],
                compress_ratio=4,
                unsharded_rows=n,
            )
            if k == 2:
                restore(ungated, ret)
                apply_output_gate(ret, gate)

    def check():
        restore(ideal, check_out)
        result = []
        ref = a_ids[rows]
        va = visible[rows, None]
        for ids, out in [(c_ids, paired), (r_ids, ret), (i_ids, check_out)]:
            sel = ids[rows]
            assert ((sel >= 0) & (sel < va)).all()
            assert torch.isfinite(out).all() and torch.isfinite(real).all()
            result.append(
                [
                    int((sel != ref).any(dim=1).sum()),
                    int((sel.sort(1).values != ref.sort(1).values).any(dim=1).sum()),
                    int((out != real).any(dim=-1).any(dim=-1).sum()),
                    float((out - real).abs().max()),
                ]
            )
        worst = torch.tensor(result, dtype=torch.float64)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=group)
        return worst.tolist()

    for _ in range(3):
        for k in range(4):
            main(k)
    torch.accelerator.synchronize()
    check()
    graphs = []
    for k in range(4):
        dist.barrier(group=group)
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            main(k)
        graphs.append(g)
    sync = torch.ones(1, dtype=torch.int32)
    q.neg_()
    gate.neg_()
    gq.copy_(prep(q))
    gg.copy_(prep(gate))
    a_ids.fill_(-1)
    c_ids.fill_(-1)
    i_ids[mine].fill_(-1)
    r_ids[mine].fill_(-1)
    for out in (real, paired, ret, ideal):
        out.fill_(float("nan"))
    for graph in graphs:
        graph.replay()
    torch.accelerator.synchronize()
    check()
    for _ in range(5):
        for graph in graphs:
            graph.replay()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    end.record()
    end.synchronize()
    samples = [[] for _ in graphs]
    for rep in range(40):
        for k in ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))[rep % 4]:
            dist.all_reduce(sync, op=dist.ReduceOp.MAX, group=group)
            start.record()
            graphs[k].replay()
            end.record()
            end.synchronize()
            samples[k].append(1000 * start.elapsed_time(end))
    times = torch.tensor(samples, dtype=torch.float64, device=q.device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
    diffs = check()
    raw = times.tolist()
    a1, c1, r1, i1 = [median(x) for x in raw]
    result = dict(
        rows=n,
        worst_diffs=diffs,
        baseline_us=a1,
        d_us=c1,
        return_only_us=r1,
        ideal_us=i1,
        saved_us=a1 - c1,
        extra_front_us=c1 - r1,
        extra_return_us=r1 - i1,
        extra_total_us=c1 - i1,
        all_ranks_max_us=raw,
    )
    if rank == 0:
        print(
            "CASE",
            json.dumps({k: v for k, v in result.items() if k != "all_ranks_max_us"}),
            flush=True,
        )
    # Outside timing, replay each real variant twice on the identical input.
    # Compare scores at every selected index to the true sorted Top-K values.
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        _prefill_logits,
        qsa_prefill_logits_width,
    )

    sets = []
    outputs = []
    for k in (0, 0, 1, 1):
        graphs[k].replay()
        sets.append((a_ids if k == 0 else c_ids)[rows].clone())
        outputs.append((real if k == 0 else paired).clone())
    diffs = []
    for x, y in [(0, 1), (2, 3), (0, 2)]:
        ordered = (sets[x] != sets[y]).any(1)
        changed = (sets[x].sort(1).values != sets[y].sort(1).values).any(1)
        diffs.append(
            [
                int(ordered.sum()),
                int(changed.sum()),
                float((outputs[x] - outputs[y]).abs().amax()),
            ]
        )
    stats = torch.tensor(diffs, dtype=torch.float64)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=group)
    width = qsa_prefill_logits_width(seq, 4, itable.shape[1] * ik.shape[1])
    workspace = torch.empty((256 * width,), dtype=torch.float32)
    columns = torch.arange(width, dtype=torch.int32)
    bad = torch.zeros((4, 3), dtype=torch.long)
    for begin in range(0, r, 256):
        offs = rows.start + begin
        length = min(r - begin, 256)
        scores = _prefill_logits(
            iq, ik, itable, starts, visible, workspace, n, width, offs, length
        )
        lens = visible[offs : offs + length, None]
        scores.masked_fill_(columns[None, :] >= lens, float("-inf"))
        expect = scores.topk(512, dim=1, sorted=True).values
        for idx, ids in enumerate(sets):
            sel = ids[begin : begin + length]
            unique = sel.sort(1).values
            bad[idx, 0] += ((sel < 0) | (sel >= lens)).any(dim=1).sum()
            bad[idx, 1] += (unique[:, 1:] == unique[:, :-1]).any(dim=1).sum()
            values = scores.gather(1, sel.long()).sort(1, descending=True).values
            bad[idx, 2] += (values != expect).any(dim=1).sum()
    dist.all_reduce(bad, op=dist.ReduceOp.SUM, group=group)
    result["within_baseline_within_joint_between_diffs"] = stats.tolist()
    result["bad_index_duplicate_score_rows"] = bad.tolist()
    if rank == 0:
        print("AUDIT", n, stats.tolist(), bad.tolist(), flush=True)
    assert bad.sum().item() == 0
    return result


def worker(rank, port):
    torch.accelerator.set_device_index(rank)
    torch.set_num_threads(1)
    device = torch.device(f"cuda:{rank}")
    config = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=4, disable_custom_all_reduce=True
        )
    )
    init_distributed_environment(
        world_size=4,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
    )
    try:
        with (
            set_current_vllm_config(config),
            device,
            torch.inference_mode(),
            torch.cuda.stream(torch.cuda.Stream()),
        ):
            initialize_model_parallel(tensor_model_parallel_size=4)
            tp = get_tp_group()
            plans = [baseline()(tp, 2), QSAKVGroupPrefill(tp, 2)]
            torch.manual_seed(rank // 2 + 723)
            kv = torch.randn(2, 230, 576, 1, 256, dtype=torch.bfloat16)
            table = torch.arange(230, dtype=torch.int32).view(1, 230)
            res = []
            for n in (4096, 8192, 16384):
                res.append(run_case(rank, n, tp.device_group, plans, kv, table))
                if rank == 0:
                    payload = dict(
                        device=torch.cuda.get_device_name(rank),
                        nccl=torch.cuda.nccl.version(),
                        torch=torch.__version__,
                        cuda=torch.version.cuda,
                        cases=res,
                    )
                    (
                        Path(_os.environ["QSA_OUT_DIR"])
                        / ("scored_cd.json" if LAYOUT_ONLY else "scored_ad.json")
                    ).write_text(json.dumps(payload, indent=2))
    finally:
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    mp.spawn(worker, args=(get_open_port(),), nprocs=4)
