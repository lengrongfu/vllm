# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit cache retention options shared by the Kimi HTTP endpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


class _Retention(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ttl: Literal["5m", "1h"] | None = None

    @field_validator("ttl", mode="before")
    @classmethod
    def validate_ttl(cls, value: object) -> object:
        if value is None:
            raise ValueError("omit ttl or specify 5m or 1h")
        return value

    @property
    def milliseconds(self) -> int | None:
        if self.ttl is None:
            return None
        return {"5m": 300_000, "1h": 3_600_000}[self.ttl]


class KimiChatCacheOptions(_Retention):
    mode: Literal["implicit"] = "implicit"


class KimiMessageCacheControl(_Retention):
    type: Literal["ephemeral"] = "ephemeral"
