# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from datetime import timedelta
from typing import TYPE_CHECKING, cast

import pytest
import torch.distributed as dist

from vllm.distributed.elastic_ep.external_elastic_ep import (
    ExternalElasticEPScaleCoordinator,
    _PreparedExternalElasticEPScale,
)
from vllm.v1.engine import ReconfigureDistributedRequest

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import DPAsyncMPClient


@pytest.fixture
def coordinator():
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    coordinator = ExternalElasticEPScaleCoordinator(cast("DPAsyncMPClient", None))
    coordinator.prepared_scale = _PreparedExternalElasticEPScale(
        control_store=dist.HashStore(),
        reconfig_store=store,
        epoch="scale",
        bootstrap=ReconfigureDistributedRequest(
            1, 0, 0, "127.0.0.1", 0, [], store.port
        ),
        dp_rank=0,
        cur_data_parallel_size=2,
        num_redundant_experts=0,
        scale_up=False,
        handshake_server=None,
    )
    return coordinator


@pytest.mark.parametrize("abort", [False, True])
def test_commit_ready_wakes_on_peer_or_abort(coordinator, abort):
    """A blocked drain must leave the shared connection available for writes."""

    async def run():
        prepared = coordinator.prepared_scale
        store = prepared.reconfig_store
        ready = asyncio.create_task(coordinator._wait_for_commit_ready(prepared, 5))
        await asyncio.to_thread(
            store.clone().wait,
            [coordinator.key("scale", "commit_ready", 0)],
            timedelta(seconds=5),
        )
        assert not ready.done()
        if abort:
            coordinator.abort("peer failed")
            with pytest.raises(RuntimeError, match="peer failed"):
                await ready
            assert not store.check([coordinator.key("scale", "completed")])
        else:
            store.set(coordinator.key("scale", "commit_ready", 1), b"1")
            await ready

    asyncio.run(run())


@pytest.mark.parametrize("scale_up", [False, True])
def test_rank_zero_waits_for_matching_peer_completion(coordinator, scale_up):
    async def run():
        prepared = coordinator.prepared_scale
        prepared.scale_up = scale_up
        prepared.bootstrap.new_data_parallel_size = 3 if scale_up else 1
        store = prepared.reconfig_store
        store.set(coordinator.key("scale", "old_rank_finished", 0), b"1")
        phase = "old_rank_finished" if scale_up else "shutdown_complete"
        key = coordinator.key("scale", phase, 1)
        store.set(coordinator.key("other", phase, 1), b"1")
        with pytest.raises(TimeoutError, match=phase):
            await coordinator._wait_for_reconfig_finished(prepared, 0.05)
        store.set(key, b"1")
        await coordinator._wait_for_reconfig_finished(prepared, 5)

    asyncio.run(run())
