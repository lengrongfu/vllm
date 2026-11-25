# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from vllm.models.kimi_k3.common.mm_preprocess import KimiK3VideoChunkItems
from vllm.models.kimi_k3.nvidia.model import KimiK3ForConditionalGeneration
from vllm.multimodal.media.base import MediaDecodedBudget
from vllm.multimodal.media.video import VideoMediaIO
from vllm.multimodal.video_decoders.base import charge_sampled_frames


def _encoder_owner():
    return SimpleNamespace(
        hidden_size=16,
        config=SimpleNamespace(vision_config=SimpleNamespace(merge_kernel_size=(2, 2))),
    )


def test_video_chunk_gather_rows_match_spatial_grid():
    owner = _encoder_owner()
    owner._get_grid_thws = KimiK3ForConditionalGeneration._get_grid_thws
    config = KimiK3ForConditionalGeneration.get_encoder_cudagraph_config(owner)
    assert config.modalities == ["image"]

    specs = KimiK3ForConditionalGeneration.get_encoder_cudagraph_item_specs(
        owner,
        {"video_grid_thws": [[4, 16, 12]]},
    )
    assert len(specs) == 1
    # t=4 is folded into channels; gathered rows are (16/2) * (12/2).
    assert specs[0].output_tokens == 48
    assert specs[0].output_tokens != 2**30


def test_chunk_items_count_source_videos_for_prompt_limit():
    chunks = [
        {"type": "video_chunk", "video_idx": 0},
        {"type": "video_chunk", "video_idx": 0},
        {"type": "video_chunk", "video_idx": 0},
        {"type": "video_chunk", "video_idx": 0},
    ]
    items = KimiK3VideoChunkItems(chunks)
    assert items.get_count() == 4
    assert items.get_limit_count() == 1


def test_frame_buffer_is_rejected_before_allocation(monkeypatch):
    monkeypatch.setattr(
        "vllm.multimodal.media.base.envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        100,
    )
    budget = MediaDecodedBudget()
    with pytest.raises(ValueError, match="Video decode would exceed"):
        budget.reserve_exact(3000)
    assert budget._reserved == 0


@pytest.mark.parametrize("fail_a", [False, True])
def test_concurrent_video_decode_reservations_are_independent(monkeypatch, fail_a):
    monkeypatch.setattr(
        "vllm.multimodal.media.base.envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        100,
    )
    budget = MediaDecodedBudget()
    a_reserved = Event()
    b_reserved = Event()
    finish_b = Event()

    def load_bytes(data, **kwargs):
        if data == b"a":
            charge_sampled_frames(1, 10, 1)
            a_reserved.set()
            assert b_reserved.wait(timeout=5)
            if fail_a:
                raise RuntimeError("decode failed")
            return np.empty((1, 1, 10, 3), dtype=np.uint8), {}
        if data == b"b":
            assert a_reserved.wait(timeout=5)
            charge_sampled_frames(1, 20, 1)
            b_reserved.set()
            assert finish_b.wait(timeout=5)
            return np.empty((1, 1, 20, 3), dtype=np.uint8), {}
        width = 15 if fail_a else 5
        charge_sampled_frames(1, width, 1)
        return np.empty((1, 1, width, 3), dtype=np.uint8), {}

    owner = SimpleNamespace(
        image_io=SimpleNamespace(decoded_budget=budget),
        video_loader=SimpleNamespace(load_bytes=load_bytes),
        num_frames=1,
        kwargs={},
    )

    def decode(data):
        return VideoMediaIO.load_bytes(owner, data)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(decode, b"a")
        b = pool.submit(decode, b"b")
        try:
            if fail_a:
                with pytest.raises(RuntimeError, match="decode failed"):
                    a.result(timeout=5)
            else:
                a.result(timeout=5)
            assert budget.used == (0 if fail_a else 30)
            with pytest.raises(ValueError, match="Video decode would exceed"):
                decode(b"c")
        finally:
            finish_b.set()
        b.result(timeout=5)
    assert budget.used == (60 if fail_a else 90)
    assert budget._reserved == 0


def test_video_decode_charges_backing_allocation(monkeypatch):
    monkeypatch.setattr(
        "vllm.multimodal.media.base.envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        100,
    )
    budget = MediaDecodedBudget()

    def load_bytes(data, **kwargs):
        charge_sampled_frames(2, 10, 1)
        frames = np.empty((2, 1, 10, 3), dtype=np.uint8)
        return frames[:1], {}

    owner = SimpleNamespace(
        image_io=SimpleNamespace(decoded_budget=budget),
        video_loader=SimpleNamespace(load_bytes=load_bytes),
        num_frames=2,
        kwargs={},
    )
    result = VideoMediaIO.load_bytes(owner, b"video")
    assert result.media[0].nbytes == 30
    assert budget.used == 60
    assert budget._reserved == 0
