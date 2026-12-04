"""FastAPI routes for the omnichannel Gateway (pairing, status, Telegram webhook)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from jarvis.gateway_runtime import GatewayPlatform, InboundMessage, TelegramGatewayAdapter


class PairConfirmRequest(BaseModel):
    platform: GatewayPlatform = GatewayPlatform.TELEGRAM
    chat_id: str
    user_id: str
    code: str


class WebhookMessageRequest(BaseModel):
    platform: GatewayPlatform = GatewayPlatform.WEBHOOK
    chat_id: str
    user_id: str
    text: str


def install_gateway_routes(api: FastAPI, get_jarvis: Callable[[Request], Any]) -> None:
    @api.get("/gateway/status")
    def gateway_status(request: Request) -> dict[str, Any]:
        return get_jarvis(request).gateway_service.status()

    @api.post("/gateway/pair/code")
    def gateway_create_code(request: Request) -> dict[str, Any]:
        code = get_jarvis(request).gateway_service.create_pairing_code()
        return {"code": code, "instruction": f"Envia '/pair {code}' desde tu chat."}

    @api.post("/gateway/pair/confirm")
    def gateway_confirm_pair(body: PairConfirmRequest, request: Request) -> dict[str, Any]:
        ok = get_jarvis(request).gateway_service.pair_chat(
            platform=body.platform,
            chat_id=body.chat_id,
            user_id=body.user_id,
            code=body.code,
        )
        if not ok:
            raise HTTPException(status_code=400, detail="Invalid or expired pairing code")
        return {"paired": True, "platform": body.platform.value, "chat_id": body.chat_id}

    @api.post("/gateway/webhook")
    def gateway_generic_webhook(body: WebhookMessageRequest, request: Request) -> dict[str, Any]:
        outbound = get_jarvis(request).gateway_service.handle_inbound(
            InboundMessage(
                platform=body.platform,
                chat_id=body.chat_id,
                user_id=body.user_id,
                text=body.text,
            )
        )
        return outbound.model_dump(mode="json")

    @api.post("/gateway/telegram/webhook")
    async def gateway_telegram_webhook(request: Request) -> dict[str, Any]:
        update = await request.json()
        inbound = TelegramGatewayAdapter.parse_webhook_update(update)
        if inbound is None:
            return {"ignored": True}
        outbound = get_jarvis(request).gateway_service.handle_inbound(inbound)
        return outbound.model_dump(mode="json")
