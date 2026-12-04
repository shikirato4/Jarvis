"""Omnichannel messaging gateway with one-time pairing, remote approvals, and Telegram adapter."""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx

from jarvis.agent_runtime.models import AgentRunRequest, AgentRunResult, AgentRunStatus

from .models import GatewayPlatform, InboundMessage, OutboundMessage, PairingRecord


class GatewayService:
    """Routes paired remote messages (Telegram/Discord/Webhook) into Jarvis AgentController."""

    def __init__(
        self,
        agent_runner: Callable[[AgentRunRequest], AgentRunResult],
        *,
        approve_callback: Callable[[str], bool] | None = None,
        pairing_ttl_seconds: float = 300.0,
    ) -> None:
        self._agent_runner = agent_runner
        self._approve_callback = approve_callback
        self._pairing_ttl_seconds = pairing_ttl_seconds
        self._lock = threading.Lock()
        self._pending_codes: dict[str, float] = {}
        self._paired: dict[tuple[GatewayPlatform, str], PairingRecord] = {}
        self._messages_handled = 0

    def create_pairing_code(self) -> str:
        code = secrets.token_hex(3).upper()
        with self._lock:
            self._prune_codes_locked()
            self._pending_codes[code] = time.monotonic() + self._pairing_ttl_seconds
        return code

    def _prune_codes_locked(self) -> None:
        now = time.monotonic()
        expired = [code for code, exp in self._pending_codes.items() if exp <= now]
        for code in expired:
            self._pending_codes.pop(code, None)

    def pair_chat(
        self,
        *,
        platform: GatewayPlatform,
        chat_id: str,
        user_id: str,
        code: str,
    ) -> bool:
        normalized = code.strip().upper()
        with self._lock:
            self._prune_codes_locked()
            if normalized not in self._pending_codes:
                return False
            self._pending_codes.pop(normalized, None)
            self._paired[(platform, chat_id)] = PairingRecord(
                platform=platform,
                chat_id=chat_id,
                user_id=user_id,
            )
            return True

    def is_paired(self, platform: GatewayPlatform, chat_id: str) -> bool:
        with self._lock:
            return (platform, chat_id) in self._paired

    def handle_inbound(self, message: InboundMessage) -> OutboundMessage:
        text = message.text.strip()
        if text.lower().startswith("/pair "):
            code = text.split(None, 1)[1].strip()
            ok = self.pair_chat(
                platform=message.platform,
                chat_id=message.chat_id,
                user_id=message.user_id,
                code=code,
            )
            reply = (
                "Chat emparejado correctamente con JARVIS."
                if ok
                else "Codigo de emparejamiento invalido o expirado."
            )
            return OutboundMessage(
                platform=message.platform,
                chat_id=message.chat_id,
                text=reply,
            )

        if not self.is_paired(message.platform, message.chat_id):
            return OutboundMessage(
                platform=message.platform,
                chat_id=message.chat_id,
                text="Chat no autorizado. Genera un codigo en JARVIS y envia: /pair <CODIGO>",
            )

        if text.lower().startswith("/approve ") and self._approve_callback is not None:
            confirmation_id = text.split(None, 1)[1].strip()
            approved = self._approve_callback(confirmation_id)
            return OutboundMessage(
                platform=message.platform,
                chat_id=message.chat_id,
                text=(
                    f"Confirmacion {confirmation_id} aprobada."
                    if approved
                    else f"No se encontro confirmacion pendiente '{confirmation_id}'."
                ),
            )

        result = self._agent_runner(
            AgentRunRequest(
                user_message=text,
                source_surface=f"gateway:{message.platform.value}:{message.chat_id}",
            )
        )
        with self._lock:
            self._messages_handled += 1

        if (
            result.status is AgentRunStatus.WAITING_CONFIRMATION
            and result.pending_confirmation is not None
        ):
            cid = result.pending_confirmation.confirmation_id or ""
            return OutboundMessage(
                platform=message.platform,
                chat_id=message.chat_id,
                confirmation_id=cid or None,
                text=(
                    f"Accion sensible requiere aprobacion ({result.pending_confirmation.action}). "
                    f"Responde: /approve {cid}"
                ),
            )

        return OutboundMessage(
            platform=message.platform,
            chat_id=message.chat_id,
            text=result.final_answer or f"Estado: {result.status}",
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._prune_codes_locked()
            return {
                "paired_chats": [
                    {
                        "platform": rec.platform.value,
                        "chat_id": rec.chat_id,
                        "user_id": rec.user_id,
                    }
                    for rec in self._paired.values()
                ],
                "pending_pairing_codes": len(self._pending_codes),
                "messages_handled": self._messages_handled,
            }


class TelegramGatewayAdapter:
    """Minimal Telegram Bot API adapter over httpx (no extra dependencies)."""

    def __init__(
        self,
        bot_token: str,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._bot_token = bot_token.strip()
        self._client = client

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=15.0)
        return self._client

    @staticmethod
    def parse_webhook_update(update: dict[str, Any]) -> InboundMessage | None:
        msg = update.get("message") or update.get("edited_message")
        if not isinstance(msg, dict):
            return None
        text = str(msg.get("text") or "").strip()
        chat = msg.get("chat") or {}
        sender = msg.get("from") or {}
        if not text or "id" not in chat:
            return None
        return InboundMessage(
            platform=GatewayPlatform.TELEGRAM,
            chat_id=str(chat["id"]),
            user_id=str(sender.get("id") or chat["id"]),
            username=str(sender.get("username") or ""),
            text=text,
        )

    def send_message(self, outbound: OutboundMessage) -> dict[str, Any]:
        if not self._bot_token:
            return {"ok": False, "error": "Telegram bot token not configured"}
        url = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"
        payload: dict[str, Any] = {
            "chat_id": outbound.chat_id,
            "text": outbound.text,
        }
        response = self._http().post(url, json=payload, timeout=15.0)
        response.raise_for_status()
        return response.json()
