# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import select
from typing import Any

import torch
import torch.distributed as dist

from vllm.config import get_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.logger import init_logger
from vllm.platforms import current_platform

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
            or not 2 <= self.world_size <= 8
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or (
                parallel.enable_elastic_ep
                and (
                    parallel.elastic_ep_max_dp_size != self.world_size
                    or not parallel.data_parallel_external_lb
                )
            )
            or parallel.prefill_context_parallel_size != 1
            or not parallel.enable_eplb
            or parallel.eplb_config.rebalance
        ):
            raise ValueError(
                "MegaMoE FT requires single-node DP+EP (two to eight ranks), "
                "TP=PP=PCP=1, static EPLB. Elastic recovery needs external LB and "
                "a fixed maximum DP size equal to the initial DP size."
            )

        compilation = config.compilation_config
        if not config.model_config.enforce_eager and (
            not current_platform.is_device_capability_family(100)
            or compilation.mode != CompilationMode.NONE
            or compilation.cudagraph_mm_encoder
        ):
            raise ValueError(
                "MegaMoE FT requires --enforce-eager or, on SM100-family GPUs, "
                "disabled compilation and encoder CUDA graphs."
            )
        if compilation.cudagraph_mode != CUDAGraphMode.NONE and (
            config.speculative_config is not None
            or parallel.use_ubatching
            or config.use_cumem_cudagraph_pool
            or (
                isinstance(config.additional_config, dict)
                and config.additional_config.get("decode_backend")
                == "latency_specialized"
            )
        ):
            raise ValueError(
                "MegaMoE FT graph recovery requires the standard decoder, "
                "no speculative decoding or microbatching, and a non-cuMem graph pool."
            )

        if not (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(100)
        ):
            raise ValueError("MegaMoE FT requires SM90 or SM100-family GPUs.")
        self.support_fault_tolerance = True
        self.device = device
        timeout = parallel.all2all_timeout_seconds
        self.timeout = 30 if timeout is None else timeout
        if self.timeout <= 0:
            raise ValueError("MegaMoE requires a positive all2all timeout")
        self.group = None
        self.active_ranks = list(range(self.world_size))
        self.dead_ranks: set[int] = set()
        self.buffers = {}
        self.workers: list[tuple[int, str, str]] = []
        self._rank_indices = torch.arange(self.world_size, device=device)
        self._active_indices = self._rank_indices
        self.elastic = parallel.enable_elastic_ep
        self.joining = False
        if self.elastic:
            from vllm import envs

            self.joining = envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH
        self.epoch = 0

    def _register_workers(self):
        local = (
            os.getpid(),
            os.readlink("/proc/self/ns/pid"),
            f"GPU-{torch.cuda.get_device_properties(self.device).uuid}",
        )
        if self.tcp_store_group is not None:
            workers = self.tcp_store_group.all_gather_obj(local)
        else:
            workers: list[Any] = [None] * self.world_size
            dist.all_gather_object(workers, local, group=self.cpu_group)
        if (
            any(ns != local[1] for _, ns, _ in workers)
            or len({pid for pid, _, _ in workers}) != self.world_size
            or len({gpu for _, _, gpu in workers}) != self.world_size
            or workers[self.rank] != local
        ):
            raise RuntimeError("MegaMoE needs distinct GPUs and one PID namespace")
        self.workers = workers

    def register_buffer(self, key, buffer):
        if getattr(buffer, "FT_FIXED_SLOTS_VERSION", None) != 1:
            raise RuntimeError("DeepGEMM lacks fixed-slot MegaMoE fault recovery")
        if not self.joining:
            if not self.workers:
                self._register_workers()
            buffer.enable_entry_fault_tolerance(self.timeout)
            if self.elastic:
                assert self.tcp_store_group is not None
                descriptors = self.tcp_store_group.all_gather_obj(buffer.export_peer())
                buffer.connect_peers(descriptors, 1)
                self.epoch = 1
                self.tcp_store_group.barrier()
            else:
                buffer.set_topology(dict(enumerate(buffer.handle.buffer_ptrs)), 0)
        self.group = buffer.group
        self.buffers[key] = buffer

    @torch.inference_mode()
    def restore_slots(self, group, previous) -> None:
        """Quiesced Elastic EP commit, after the new worker has captured locally."""
        if previous is not None:
            self.buffers = previous.buffers
            self.group = previous.group
        self._register_workers()
        manifests = group.all_gather_obj(
            (
                previous.epoch if previous is not None else None,
                [(key[2:], buf.export_peer()) for key, buf in self.buffers.items()],
            )
        )
        epochs = {e for e, _ in manifests if e is not None}
        keys = [key[2:] for key in self.buffers]
        if (
            len(epochs) != 1
            or not keys
            or any([k for k, _ in entries] != keys for _, entries in manifests)
        ):
            raise RuntimeError("Inconsistent MegaMoE topology or buffer order")
        self.epoch = epochs.pop() + 1
        for i, buf in enumerate(self.buffers.values()):
            buf.enable_entry_fault_tolerance(self.timeout)
            buf.connect_peers([entries[i][1] for _, entries in manifests], self.epoch)
        self.joining = False
        self.dead_ranks.clear()
        self.active_ranks = list(range(self.world_size))
        self._active_indices = self._rank_indices
        logger.info("[FT] MegaMoE restored slots epoch=%d", self.epoch)

    def query_active_mask(self) -> torch.Tensor:
        mask = torch.ones(self.world_size, device=self.device, dtype=torch.int32)
        missing = torch.zeros((), device=self.device, dtype=torch.int64)
        for buffer in self.buffers.values():
            missing = missing | buffer.query_entry_fault().reshape(())
        mask[self._active_indices] = ((missing >> self._active_indices) & 1).int()
        return mask

    def query_fault(self) -> torch.Tensor:
        fault = torch.zeros((), device=self.device, dtype=torch.bool)
        for buffer in self.buffers.values():
            fault = fault | buffer.query_entry_fault().reshape(()).ne(0)
        return fault

    def clean_buffers(self) -> None:
        # The sentinel replays the cumulative mask before reconfiguration.
        self.dead_ranks.clear()

    def update_mask(self, rank: int, masked: bool = True) -> None:
        if masked:
            self.dead_ranks.add(rank)
        else:
            self.dead_ranks.discard(rank)

    def reconfigure(self, store, round_key: str, group) -> None:
        active = sorted(set(range(self.world_size)) - self.dead_ranks)
        if (
            not self.buffers
            or not self.workers
            or not set(active) <= set(self.active_ranks)
            or group.size() != len(active)
            or active[group.rank()] != self.rank
        ):
            raise RuntimeError("Invalid MegaMoE recovery membership")
        for rank in set(self.active_ranks) - set(active):
            pid, _, gpu = self.workers[rank]
            _require_stopped(pid, gpu)

        manifest = (self.epoch, active, self.workers, [k[2:] for k in self.buffers])
        value = repr(manifest).encode()
        key = f"ft_megamoe/{round_key}/{self.epoch}"
        if store.compare_set(key, b"", value) != value:
            raise RuntimeError("Inconsistent MegaMoE recovery manifests")
        # Every survivor must finish old replay before any workspace is reset.
        torch.accelerator.synchronize()
        group.barrier().wait()
        self.epoch += 1
        for buffer in self.buffers.values():
            ptrs = buffer.handle.buffer_ptrs
            buffer.set_topology({i: ptrs[i] for i in active}, self.epoch)
        self.active_ranks = active
        self._active_indices = self._rank_indices[active]
        torch.accelerator.synchronize()
        logger.info("[FT] MegaMoE fixed slots epoch=%d active=%s", self.epoch, active)


def _require_stopped(pid: int, gpu: str) -> None:
    from vllm.platforms.cuda import pynvml, with_nvml_context

    if not hasattr(os, "pidfd_open"):
        raise RuntimeError("MegaMoE fault recovery requires Linux pidfd support")
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        pass
    else:
        try:
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            if not any(event & select.POLLIN for _, event in poll.poll(0)):
                raise RuntimeError(f"MegaMoE worker {pid} has not exited")
        finally:
            os.close(fd)

    @with_nvml_context
    def check_gpu():
        handle = pynvml.nvmlDeviceGetHandleByUUID(gpu)
        if pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            raise RuntimeError(f"MegaMoE GPU {gpu} is still in use")

    check_gpu()
    logger.info("[FT] MegaMoE confirmed worker exit pid=%d gpu=%s", pid, gpu)
