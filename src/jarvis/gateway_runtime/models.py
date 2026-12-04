from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from jarvis.models.base import JarvisBaseModel


class GatewayPlatform(StrEnum):
    TELEGRAM = "telegram"
    DISCORD = "discord"
    WEBHOOK = "webhook"


class InboundMessage(JarvisBaseModel):
    platform: GatewayPlatform
    chat_id: str
    user_id: str
    username: str = ""
    text: str
    received_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class OutboundMessage(JarvisBaseModel):
    platform: GatewayPlatform
    chat_id: str
    text: str
    confirmation_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PairingRecord(JarvisBaseModel):
    platform: GatewayPlatform
    chat_id: str
    user_id: str
    paired_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
