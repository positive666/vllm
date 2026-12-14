# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import GroupCoordinator

from .qsa import qsa_sparse_paged_attention
from .qsa_flashinfer import apply_output_gate


@dataclass
class QSAInputExchange:
    """Keep both NCCL buffers alive until the receive is ready to consume."""

    packed: torch.Tensor | None
    received: torch.Tensor | None
    send_splits: list[int]
    receive_splits: list[int]
    work: dist.Work | None
    local_gate: bool

    def local_rows(self, rank: int) -> slice:
        start = sum(self.send_splits[:rank])
        return slice(start, start + self.receive_splits[rank])

    def wait(self) -> None:
        if self.work is not None:
            self.work.wait()
            self.work = None

    def take_received(self) -> torch.Tensor:
        self.wait()
        received = self.received
        assert received is not None
        self.packed = None
        self.received = None
        return received


class QSAKVGroupPrefill:
    """Exchange query rows among the TP ranks that share one KV head."""

    def __init__(self, tp_group: GroupCoordinator, replicas: int) -> None:
        self.group = tp_group.device_group
        self.world_size = tp_group.world_size
        self.rank = tp_group.rank_in_group
        self.replicas = replicas

    def launch_query_exchange(
        self,
        query: torch.Tensor,
        output_gate: torch.Tensor,
        *,
        async_op: bool = True,
    ) -> QSAInputExchange:
        rows_per_rank, remainder = divmod(query.shape[0], self.replicas)
        group_start = self.rank // self.replicas * self.replicas
        group_ranks = slice(group_start, group_start + self.replicas)
        group_splits = [rows_per_rank + (i < remainder) for i in range(self.replicas)]
        local_rows = group_splits[self.rank - group_start]
        send_splits = [0] * self.world_size
        send_splits[group_ranks] = group_splits
        receive_splits = [0] * self.world_size
        receive_splits[group_ranks] = [local_rows] * self.replicas

        # Keep the gate on its head owner until the BF16 result returns.
        local_gate = self.world_size == 4 and output_gate.is_contiguous()
        packed = (
            query.contiguous()
            if local_gate
            else torch.cat((query, output_gate.view_as(query)), dim=-1)
        )
        received = packed.new_empty((local_rows * self.replicas, *packed.shape[1:]))
        work = dist.all_to_all_single(
            received,
            packed,
            receive_splits,
            send_splits,
            group=self.group,
            async_op=async_op,
        )
        return QSAInputExchange(
            packed, received, send_splits, receive_splits, work, local_gate
        )

    def run(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        output: torch.Tensor,
        output_gate: torch.Tensor,
        positions: torch.Tensor,
        compress_ratio: int,
        *,
        exchange: QSAInputExchange | None = None,
    ) -> None:
        _, heads, head_dim = query.shape
        if exchange is None:
            exchange = self.launch_query_exchange(query, output_gate, async_op=False)
        rows_per_rank = exchange.receive_splits[self.rank]
        local_rows = exchange.local_rows(self.rank)
        received = exchange.take_received()
        if exchange.local_gate:
            grouped_q = received.view(rows_per_rank, self.replicas * heads, head_dim)
            grouped_gate = None
        else:
            grouped_q, grouped_gate = (
                received.view(self.replicas, rows_per_rank, heads, 2, head_dim)
                .permute(3, 1, 0, 2, 4)
                .contiguous()
                .view(2, rows_per_rank, self.replicas * heads, head_dim)
            )
        del received
        grouped_output = qsa_sparse_paged_attention(
            grouped_q,
            key_cache,
            value_cache,
            indices[local_rows],
            block_table,
            token_to_req[local_rows],
            True,
            output_gate=grouped_gate,
            heads_per_owner=heads if exchange.local_gate else 0,
            positions=positions[local_rows],
            compress_ratio=compress_ratio,
            unsharded_rows=query.shape[0],
        )
        if not exchange.local_gate:
            grouped_output = (
                grouped_output.view(rows_per_rank, self.replicas, heads, head_dim)
                .transpose(0, 1)
                .contiguous()
            )
        per_head_owner = grouped_output.view(-1, heads, head_dim)
        dist.all_to_all_single(
            output,
            per_head_owner,
            exchange.send_splits,
            exchange.receive_splits,
            group=self.group,
        )
        if exchange.local_gate:
            apply_output_gate(output, output_gate)
