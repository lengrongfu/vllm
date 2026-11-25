# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from collections.abc import Mapping
from typing import Any, cast

from transformers import PreTrainedTokenizerBase

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TextPrompt, TokensPrompt
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.chat_utils.chat_message import (
    TEXT_PART_TYPES,
    parse_chat_message_content_mm_part,
)
from vllm.tokenizers.hf import HfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.transformers_utils.processors.kimi_k3 import encode_k3_text_prompt
from vllm.utils.async_utils import make_async

from .base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from .hf import BaseHfRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams, TokenizeParams

# Keep the original image mode (including the alpha channel) for K3 instead of
# flattening images onto a background color. Server-level (--media-io-kwargs)
# and request-level media_io_kwargs still take precedence over this default.
#
# Video sampling defaults (fps / num_frames) are derived from
# ``media_proc_cfg.sample_fps`` so bare requests match the official
# "sample N frames per second" contract instead of VideoMediaIO's
# global ``num_frames=32``.
_K3_IMAGE_MEDIA_IO_DEFAULTS: dict[str, Any] = {"image_mode": None}
_K3_THINKING_EFFORTS = ("low", "high", "max")
_K31_THINKING_EFFORTS = ("low", "medium", "high", "max")


def _get_k3_media_proc_cfg(model_config: Any) -> dict[str, Any] | None:
    """Read ``media_proc_cfg`` from the HF image-processor config if present."""
    hf_ipc = getattr(model_config, "hf_image_processor_config", None)
    if not isinstance(hf_ipc, dict):
        return None
    media_proc_cfg = hf_ipc.get("media_proc_cfg")
    return media_proc_cfg if isinstance(media_proc_cfg, dict) else None


def _k3_media_io_defaults(
    media_proc_cfg: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build K3 media_io defaults, including official sample_fps when known."""
    defaults: dict[str, dict[str, Any]] = {
        "image": dict(_K3_IMAGE_MEDIA_IO_DEFAULTS),
    }
    if not media_proc_cfg:
        return defaults

    sample_fps = media_proc_cfg.get("sample_fps")
    if sample_fps is None:
        return defaults

    video: dict[str, Any] = {"fps": float(sample_fps)}
    max_frames = media_proc_cfg.get("max_num_frames_each_video")
    # ``-1`` = no absolute frame cap (fps-driven), matching a null
    # ``max_num_frames_each_video`` in the official processor config.
    video["num_frames"] = -1 if max_frames is None else int(max_frames)
    defaults["video"] = video
    return defaults


def _merge_k3_media_io_kwargs(
    media_io_kwargs: dict[str, dict[str, Any]] | None,
    media_proc_cfg: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]] | None:
    """Merge K3 defaults under engine/request media_io_kwargs.

    When the override sets ``fps`` but omits ``num_frames``,
    ``VideoMediaIO.merge_kwargs`` drops ``num_frames`` and the constructor
    falls back to ``32``. Re-apply the K3 default (``-1`` / max) so
    fps-only overrides stay fps-driven.
    """
    defaults = _k3_media_io_defaults(media_proc_cfg)
    merged = merge_media_io_kwargs(defaults, media_io_kwargs)
    if not merged:
        return merged

    default_video = defaults.get("video")
    video = merged.get("video")
    if default_video is None or video is None:
        return merged

    overrides = (media_io_kwargs or {}).get("video") or {}
    if "num_frames" not in overrides and "num_frames" in default_video:
        video["num_frames"] = default_video["num_frames"]
    return merged


def _dump_k3_template_value(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json", exclude_none=True)

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()

    return value


def _apply_k3_thinking_kwargs(
    kwargs: dict[str, Any], thinking_efforts: tuple[str, ...]
) -> None:
    if (enable_thinking := kwargs.pop("enable_thinking", None)) is not None:
        kwargs.setdefault("thinking", enable_thinking)

    reasoning_effort = kwargs.pop("reasoning_effort", None)
    if reasoning_effort == "none":
        kwargs.setdefault("thinking", False)
    elif reasoning_effort is not None:
        kwargs.setdefault("thinking_effort", reasoning_effort)

    thinking_effort = kwargs.get("thinking_effort")
    if thinking_effort is not None and thinking_effort not in thinking_efforts:
        supported = ", ".join(thinking_efforts)
        raise VLLMValidationError(
            f"This model supports thinking_effort values: {supported}",
            parameter="thinking_effort",
            value=thinking_effort,
        )


def _k3_text_parts(content: list[Any]) -> list[dict[str, str]] | None:
    """Text parts as parsing reads them, or None if `content` has others."""
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        part_type, text = parse_chat_message_content_mm_part(part)
        if part_type not in TEXT_PART_TYPES:
            return None
        if text is not None:
            parts.append({"type": "text", "text": cast(str, text)})
    return parts


def _keep_k3_content_parts(
    messages: list[ChatCompletionMessageParam],
    conversation: list[ConversationMessage],
) -> None:
    """Pass message content to K3's encoder as part lists.

    The encoder renders and tokenizes each part in order with no separator.
    Parsing joins the text parts of a tool message with newlines, so those are
    taken from the request instead.
    """
    for request_message, message in zip(messages, conversation, strict=True):
        content = message.get("content")
        request_content = request_message.get("content")
        if (
            message["role"] == "tool"
            and isinstance(content, str)
            and isinstance(request_content, list)
        ):
            message["content"] = _k3_text_parts(request_content) or content
        elif isinstance(content, list):
            message["content"] = [  # type: ignore[typeddict-item]
                {"type": "text", "text": part["name"]}
                if part["type"] == "tool_reference"
                else part
                for part in content
            ]


def _normalize_k3_tool_messages(
    conversation: list[ConversationMessage],
) -> list[dict[str, Any]]:
    """Reorder tool-result messages to match assistant tool_call order.

    Supports matching by `tool_call_id` or by the synthetic
    `"{tool}:{zero_based_index}"` alias. When any tool message in a
    block cannot be resolved, the whole block is left in its original
    order (graceful fallback).

    Returns a new list; caller-owned message dicts are not mutated.
    """
    normalized: list[dict[str, Any]] = []
    i = 0

    while i < len(conversation):
        message = conversation[i]
        normalized.append(dict(message))
        i += 1

        if message.get("role") != "assistant":
            continue

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            continue

        # Build the lookup table from the assistant's tool_calls.
        targets_by_id: dict[str, tuple[int, str]] = {}
        for position, tool_call in enumerate(tool_calls):
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue

            call_target = (position, name)
            aliases = [f"{name}:{position}"]
            if tool_call_id := tool_call.get("id"):
                aliases.insert(0, str(tool_call_id))
            for alias in aliases:
                targets_by_id.setdefault(alias, call_target)

        # Collect consecutive tool messages.
        block_start = i
        while i < len(conversation) and conversation[i].get("role") == "tool":
            i += 1
        if i == block_start:
            continue

        # Try to resolve every tool message in the block.
        resolved: list[tuple[int, int, dict[str, Any]]] = []
        for order, tool_message in enumerate(conversation[block_start:i]):
            tool_call_id = tool_message.get("tool_call_id")
            resolved_target = (
                targets_by_id.get(str(tool_call_id))
                if tool_call_id is not None
                else None
            )
            if resolved_target is None:
                normalized.extend(dict(item) for item in conversation[block_start:i])
                break

            position, name = resolved_target
            enriched = dict(tool_message)
            enriched["tool"] = name
            enriched["index"] = position + 1
            resolved.append((position, order, enriched))
        else:
            resolved.sort(key=lambda item: (item[0], item[1]))
            normalized.extend(item for _, _, item in resolved)

    return normalized


class KimiK3Renderer(BaseHfRenderer[HfTokenizer]):
    """Render chat prompts with Kimi K3's Python XTML encoding.

    K3 ships no Jinja chat template; its tokenizer renders messages through
    `encoding_k3` instead. We tokenize eagerly so the structural markers keep
    their special-token ids while user- and tool-supplied text stays ordinary.
    """

    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS | {
        "image_prompts"
    }

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)

        self._thinking_efforts = (
            _K31_THINKING_EFFORTS
            if self.model_config.hf_config.model_type == "kimi_k31"
            else _K3_THINKING_EFFORTS
        )
        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def _split_videos(self, mm_data, mm_uuids):
        if not mm_data or not mm_data.get("video"):
            return mm_data, mm_uuids, None

        videos = mm_data["video"]
        processor = self.get_mm_processor()
        raw_uuids = (mm_uuids or {}).get("video") or [None] * len(videos)
        split_chunks = []
        split_uuids = []
        video_prompts = []
        for video_idx, (video, uuid) in enumerate(zip(videos, raw_uuids, strict=True)):
            if video is None:
                raise VLLMValidationError(
                    "Kimi-K3 video requires frames to reconstruct the chunk prompts.",
                    parameter="video",
                )
            chunks = processor.split_video_chunks(video)
            video_prompts.append("".join(chunk["prompt"] for chunk in chunks))
            for i, chunk in enumerate(chunks):
                split_chunks.append({**chunk, "video_idx": video_idx})
                split_uuids.append(f"{uuid}-{i}" if uuid is not None else None)

        return (
            {**mm_data, "video": split_chunks},
            {**(mm_uuids or {}), "video": split_uuids},
            video_prompts,
        )

    def _prepare_video_template(
        self,
        conversation: list[dict[str, Any]],
        video_prompts: list[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        # The native encoder emits image_prompts as structural media segments.
        # Reuse those slots for server-generated video blocks and preserve the
        # ordinary-text handling of user and tool content.
        next_video = iter(video_prompts)
        media_prompts: list[str] = []
        messages = []
        for message in conversation:
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part["type"] == "video":
                        prompt = next(next_video, None)
                        if prompt is None:
                            raise VLLMValidationError(
                                "Kimi-K3 video content is missing decoded frames.",
                                parameter="video",
                            )
                        media_prompts.append(prompt)
                        part = {"type": "image"}
                    elif part["type"] == "image":
                        media_prompts.append(
                            self.model_config.hf_config.image_placeholder
                        )
                    parts.append(part)
                message = {**message, "content": parts}
            messages.append(message)
        if next(next_video, None) is not None:
            raise VLLMValidationError(
                "Kimi-K3 video requires a corresponding chat content part.",
                parameter="video",
            )
        return messages, media_prompts

    def _apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        params: ChatParams,
        video_prompts: list[str] | None = None,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        tokenizer_cls: type[PreTrainedTokenizerBase] = type(tokenizer)
        if issubclass(tokenizer_cls, ThreadSafeHFTokenizerMixin):
            # The pool overrides apply_chat_template to route calls to its
            # copies; check the class it wraps.
            tokenizer_cls = cast(
                type[PreTrainedTokenizerBase], tokenizer_cls.__bases__[0]
            )
        if (
            tokenizer_cls.apply_chat_template
            is PreTrainedTokenizerBase.apply_chat_template
        ):
            raise VLLMValidationError(
                "The kimi_k3 tokenizer mode requires native chat encoding.",
                parameter="tokenizer_mode",
            )

        # Tokenize eagerly: K3 encodes structural markers as special tokens and
        # user/tool text as ordinary tokens, so we cannot defer to a plain
        # re-tokenization of the rendered string downstream.
        kwargs = params.get_apply_chat_template_kwargs()
        _apply_k3_thinking_kwargs(kwargs, self._thinking_efforts)
        if params.tool_choice not in (None, "auto"):
            kwargs["tool_choice"] = _dump_k3_template_value(params.tool_choice)
        if params.response_format is not None:
            kwargs["response_format"] = _dump_k3_template_value(params.response_format)
        if video_prompts is not None:
            conversation, kwargs["image_prompts"] = self._prepare_video_template(
                conversation, video_prompts
            )
        kwargs["tokenize"] = True
        return tokenizer.apply_chat_template(conversation, **kwargs)

    def _tokenize_prompt(
        self,
        prompt: TextPrompt,
        params: TokenizeParams,
    ) -> TokensPrompt:
        if not (prompt.get("multi_modal_data") or prompt.get("multi_modal_uuids")):
            return super()._tokenize_prompt(prompt, params)

        # Truncation is applied to the token ids after tokenization.
        token_ids = encode_k3_text_prompt(
            self.get_tokenizer(),
            prompt["prompt"],
            self.model_config.hf_config.image_placeholder,
            add_special_tokens=params.add_special_tokens,
        )
        return self._build_tokens_prompt(token_ids, prompt)

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        media_proc_cfg = _get_k3_media_proc_cfg(self.model_config)
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=_merge_k3_media_io_kwargs(
                params.media_io_kwargs, media_proc_cfg
            ),
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        _keep_k3_content_parts(messages, conversation)
        rendered_conversation = _normalize_k3_tool_messages(conversation)
        mm_data, mm_uuids, video_prompts = self._split_videos(mm_data, mm_uuids)
        prompt = parse_dec_only_prompt(
            self._apply_chat_template(rendered_conversation, params, video_prompts)
        )
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return cast(list[ConversationMessage], rendered_conversation), prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        media_proc_cfg = _get_k3_media_proc_cfg(self.model_config)
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=_merge_k3_media_io_kwargs(
                params.media_io_kwargs, media_proc_cfg
            ),
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        _keep_k3_content_parts(messages, conversation)
        rendered_conversation = _normalize_k3_tool_messages(conversation)
        video_prompts = None
        if mm_data and mm_data.get("video"):
            loop = asyncio.get_running_loop()
            mm_data, mm_uuids, video_prompts = await loop.run_in_executor(
                self._mm_executor, self._split_videos, mm_data, mm_uuids
            )
        token_ids = await self._apply_chat_template_async(
            rendered_conversation, params, video_prompts
        )
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return cast(list[ConversationMessage], rendered_conversation), prompt
