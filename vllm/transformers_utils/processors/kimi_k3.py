# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

from transformers import BaseImageProcessor, BatchFeature, TensorType
from transformers.processing_utils import ProcessorMixin

from vllm.tokenizers.hf import HfTokenizer


def encode_k3_text_prompt(
    tokenizer: HfTokenizer,
    text: str,
    image_placeholder: str,
    *,
    add_special_tokens: bool = True,
) -> list[int]:
    """Tokenize a text prompt, encoding each image placeholder on its own.

    The placeholder is made of ordinary tokens. Encoded together with the
    surrounding text, its first and last tokens can merge with their
    neighbours, and the placeholder is then not found in the token ids.
    """
    placeholder_ids = tokenizer.encode(image_placeholder, add_special_tokens=False)
    token_ids: list[int] = []
    for i, segment in enumerate(text.split(image_placeholder)):
        if i > 0:
            token_ids += placeholder_ids
        if segment:
            token_ids += tokenizer.encode(
                segment, add_special_tokens=add_special_tokens
            )
    return token_ids


class KimiK3Processor(ProcessorMixin):
    """HF-style processor wrapper for Kimi-K3 images and optional videos.

    The image path is unchanged: ``images=[PIL, ...]`` is adapted into
    ``{"type": "image", "image": PIL}`` media dicts for the checkpoint image
    processor and returns ``pixel_values`` / ``grid_thws``.

    Video is an additive side path. Callers pass already-split MoonViT3d
    ``video_chunk`` media dicts via ``videos=``. Those are preprocessed with the
    fused/local video-capable processor and returned under separate keys
    (``video_pixel_values`` / ``video_grid_thws``) so the image tensors stay
    untouched.
    """

    attributes = ["image_processor", "tokenizer"]

    def __init__(
        self,
        image_processor: BaseImageProcessor,
        tokenizer: HfTokenizer,
        video_processor: BaseImageProcessor | None = None,
    ) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        # Optional video-capable processor (typically fused MoonViT preprocess).
        # Falls back to image_processor when it already understands video_chunk.
        self.video_processor = video_processor or image_processor

    def __call__(
        self,
        text: str | list[str] | None = None,
        images: object | list[object] | None = None,
        videos: list[dict] | None = None,
        return_tensors: str | TensorType | None = None,
        do_rescale: bool = True,
        do_normalize: bool = True,
        **kwargs,
    ) -> BatchFeature:
        mm_inputs: dict = {}

        if images is not None:
            if not isinstance(images, list):
                images = [images]
            medias: list[dict[str, Any]] = [
                {"type": "image", "image": image} for image in images
            ]
            mm_inputs = self.image_processor.preprocess(
                medias,
                return_tensors=return_tensors,
                do_rescale=do_rescale,
                do_normalize=do_normalize,
            )
            mm_inputs["image_sizes"] = [list(media["image"].size) for media in medias]

        if videos is not None:
            video_inputs = self.video_processor.preprocess(
                videos,
                return_tensors=return_tensors,
                do_rescale=do_rescale,
                do_normalize=do_normalize,
            )
            # Keep video tensors on a separate key namespace so image fields
            # (pixel_values / grid_thws) are never overwritten or reshaped.
            if "pixel_values" in video_inputs:
                mm_inputs["video_pixel_values"] = video_inputs["pixel_values"]
            if "grid_thws" in video_inputs:
                mm_inputs["video_grid_thws"] = video_inputs["grid_thws"]

        if text is not None:
            if not isinstance(text, list):
                text = [text]
            text_inputs = self.tokenizer(text)
        else:
            text_inputs = {}

        return BatchFeature(
            data={**text_inputs, **mm_inputs},
            tensor_type=return_tensors,
        )
