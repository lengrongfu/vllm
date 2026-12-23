# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time

import torch
import torch.distributed as dist

from vllm.config import get_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.utils import (
    allocate_group_ports,
    fetch_group_ports,
    stateless_init_torch_distributed_process_group,
)
from vllm.logger import init_logger
from vllm.utils.network_utils import get_ip

from .all2all import PassThroughAll2AllManager

logger = init_logger(__name__)


class MegaMoEFTManager(PassThroughAll2AllManager):
    """Fault recovery for the native MegaMoE communication workspace."""

    def __init__(self, cpu_group, tcp_store_group, device):
        super().__init__(cpu_group, tcp_store_group)
        config = get_current_vllm_config()
        parallel = config.parallel_config
        if (
            self.internode
            or self.world_size > 8
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.enable_elastic_ep
            or not parallel.enable_eplb
            or parallel.eplb_config.rebalance
        ):
            raise ValueError(
                "MegaMoE FT requires single-node DP+EP (at most eight ranks), "
                "TP=PP=PCP=1, static EPLB and no elastic EP."
            )
        from vllm.platforms import current_platform

        compilation = config.compilation_config
        if not config.model_config.enforce_eager and (
            not current_platform.is_device_capability_family(100)
            or compilation.mode != CompilationMode.NONE
            or compilation.cudagraph_mode != CUDAGraphMode.NONE
            or compilation.cudagraph_mm_encoder
        ):
            raise ValueError(
                "MegaMoE FT requires --enforce-eager or, on SM100-family GPUs, "
                "disabled compilation and CUDA graphs."
            )

        if not (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(100)
        ):
            raise ValueError("MegaMoE FT requires SM90 or SM100-family GPUs.")
        self.support_fault_tolerance = True
        self.device = device
        self.timeout = parallel.all2all_timeout_seconds or 30
        self.group = None
        self.active_ranks = list(range(self.world_size))
        self.dead_ranks: set[int] = set()
        self.buffers = {}
        self._old_buffers = []
        self._old_groups = []
        self._rank_indices = torch.arange(self.world_size, device=device)
        self._active_indices = self._rank_indices
        self._rank_map = None

    def register_buffer(self, key, buffer):
        if not hasattr(buffer, "enable_entry_fault_tolerance"):
            raise RuntimeError(
                "MegaMoE FT requires DeepGEMM with recoverable entry timeout support."
            )
        buffer.enable_entry_fault_tolerance(self.timeout)
        self.buffers[key] = buffer

    def query_active_mask(self) -> torch.Tensor:
        mask = torch.ones(self.world_size, device=self.device, dtype=torch.int32)
        missing = torch.zeros((), device=self.device, dtype=torch.int64)
        for buffer in self.buffers.values():
            missing = missing | buffer.query_entry_fault().reshape(())
        bits = self._rank_indices[: len(self.active_ranks)]
        mask[self._active_indices] = ((missing >> bits) & 1).int()
        return mask

    def query_fault(self) -> torch.Tensor:
        fault = torch.zeros((), device=self.device, dtype=torch.bool)
        for buffer in self.buffers.values():
            fault = fault | buffer.query_entry_fault().reshape(()).ne(0)
        return fault

    def clean_buffers(self) -> None:
        # Old IPC mappings may still be referenced by a failed peer or by
        # queued operations. Keep their ownership until the worker exits.
        self._old_buffers.extend(self.buffers.values())
        self.buffers.clear()
        self.dead_ranks.clear()

    def update_mask(self, rank: int, masked: bool = True) -> None:
        if masked:
            self.dead_ranks.add(rank)
        else:
            self.dead_ranks.discard(rank)

    def reconfigure(self, store, round_key: str) -> None:
        import torch.distributed._symmetric_memory as symm

        start = time.monotonic()
        active = sorted(set(range(self.world_size)) - self.dead_ranks)
        rank = active.index(self.rank)
        key = f"ft_megamoe_{round_key}"
        if rank == 0:
            host = get_ip()
            store.set(f"{key}_host", host)
            ports, sockets = allocate_group_ports(store, key, host, 1)
            port, sock = ports[0], sockets[0]
        else:
            host = store.get(f"{key}_host").decode()
            port, sock = fetch_group_ports(store, key, 1)[0], None
        name = f"{key}_{port}"
        group, group_store = stateless_init_torch_distributed_process_group(
            host,
            port,
            rank,
            len(active),
            backend="nccl" if len(active) > 1 else "gloo",
            group_name=name,
            return_store=True,
            listen_socket=sock,
            timeout=get_current_vllm_config().parallel_config.cpu_distributed_timeout,
        )
        if len(active) > 1:
            symm._SymmetricMemory.set_group_info(
                name, rank, len(active), dist.PrefixStore("megamoe", group_store)
            )
            from torch._C._distributed_c10d import BarrierOptions

            options = BarrierOptions()
            options.device_ids = [torch.accelerator.current_device_index()]
            group.barrier(options).wait()
        if self.group is not None:
            self._old_groups.append(self.group)
        self.group = group
        self.active_ranks = active
        self._active_indices = torch.tensor(active, device=self.device)
        self._rank_map = torch.full_like(self._rank_indices, -1)
        self._rank_map[self._active_indices] = self._rank_indices[: len(active)]
        logger.info(
            "[FT] MegaMoE group rebuilt in %.3fs: active_ranks=%s",
            time.monotonic() - start,
            active,
        )

    def remap_experts(self, ids: torch.Tensor, local_experts: int) -> None:
        if self._rank_map is None:
            return
        valid = ids >= 0
        physical = ids.clamp_min(0)
        ranks = self._rank_map[physical // local_experts]
        ids.copy_(
            torch.where(
                valid & (ranks >= 0),
                ranks * local_experts + physical % local_experts,
                -1,
            )
        )
