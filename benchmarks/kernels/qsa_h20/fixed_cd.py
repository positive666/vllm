# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare two grouped QSA implementations using identical, fixed Top-K indices."""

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
from vllm.models.qwen4_exp.nvidia.ops.qsa import _select_config
from vllm.models.qwen4_exp.nvidia.ops.qsa_grouped_prefill import QSAKVGroupPrefill
from vllm.utils.network_utils import get_open_port


def baseline():
    path = Path(__file__).resolve().parent / "reference_c.py"
    name = "vllm.models.qwen4_exp.nvidia.ops._before_local_gate"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.QSAKVGroupPrefill


def run_case(rank, n, group, plans, cache, table):
    shape = (n, 4, 256)
    torch.manual_seed(1024 + rank)
    q = torch.randn(n + 1, 4, 256, dtype=torch.bfloat16)[1:]
    gate = torch.randn_like(q)
    gate[::31, :, :3] = torch.tensor([-100.0, 0.0, 100.0], dtype=q.dtype)
    torch.manual_seed(222)
    indices = torch.randint(0, 56, (n, 512), dtype=torch.int32) + 56 * torch.arange(
        512, dtype=torch.int32
    )
    req = torch.arange(n, dtype=torch.int32) % 2
    pos = 115200 + torch.arange(n, dtype=torch.int64) % 16000
    backing = [torch.full((n + 1, 4, 256), 17, dtype=torch.bfloat16) for _ in plans]
    outs = [x[1:] for x in backing]

    def go(k):
        plan = plans[k]
        ex = plan.launch_query_exchange(q, gate)
        assert ex.packed.shape[-1] == 256
        plan.run(
            q,
            cache[0],
            cache[1],
            indices,
            table,
            req,
            outs[k],
            gate,
            pos,
            4,
            exchange=ex,
        )

    def check():
        torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)
        assert all((x[0] == 17).all() for x in backing)

    for _ in range(3):
        go(0)
        go(1)
    torch.accelerator.synchronize()
    check()
    graphs = []
    for k in range(2):
        dist.barrier(group=group)
        torch.accelerator.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            go(k)
        graphs.append(g)
    sync = torch.ones(1, dtype=torch.int32)

    def step(k):
        dist.all_reduce(sync, op=dist.ReduceOp.MAX, group=group)
        graphs[k].replay()

    # Replays must read fresh gates, not the values at capture.
    q.neg_()
    gate.neg_()
    for k in range(2):
        outs[k].fill_(float("nan"))
        step(k)
    torch.accelerator.synchronize()
    check()
    for _ in range(4):
        step(0)
        step(1)
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    end.record()
    end.synchronize()
    samples = [[], []]
    for rep in range(36):
        for k in (rep % 2, 1 - rep % 2):
            dist.all_reduce(sync, op=dist.ReduceOp.MAX, group=group)
            start.record()
            graphs[k].replay()
            end.record()
            end.synchronize()
            samples[k].append(1000 * start.elapsed_time(end))
    times = torch.tensor(samples, dtype=torch.float64, device=q.device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
    check()
    b, c = times.tolist()
    result = dict(
        rows=n,
        shape=list(shape),
        rank0_splits=_select_config((n + 1) // 2, 1, True, 2051, False)[-1],
        q_only_us=median(b),
        direct_us=median(c),
        delta_pct=(median(c) / median(b) - 1) * 100,
        reorder_bytes_removed_per_rank=n * 4 * 256 * 2 * 4,
        all_ranks_max_us=[b, c],
    )
    if rank == 0:
        print(
            "CASE",
            json.dumps({k: v for k, v in result.items() if k != "all_ranks_max_us"}),
            flush=True,
        )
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
            kv = torch.randn(2, 480, 576, 1, 256, dtype=torch.bfloat16)
            table = torch.arange(480, dtype=torch.int32).view(2, 240)
            res = []
            for n in (7, 257, 4096, 4097, 8192, 16383, 16384):
                res.append(run_case(rank, n, tp.device_group, plans, kv, table))
                if rank == 0:
                    payload = dict(
                        device=torch.cuda.get_device_name(rank),
                        nccl=torch.cuda.nccl.version(),
                        torch=torch.__version__,
                        cuda=torch.version.cuda,
                        cases=res,
                    )
                    (Path(_os.environ["QSA_OUT_DIR"]) / "fixed_cd.json").write_text(
                        json.dumps(payload, indent=2)
                    )
    finally:
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    mp.spawn(worker, args=(get_open_port(),), nprocs=4)
