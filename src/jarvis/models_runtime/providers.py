"""Multi-provider LLM factory (OpenAI, Gemini, Anthropic, OpenRouter, Ollama, LM Studio)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from jarvis.models.base import JarvisBaseModel

from .base import (
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    ModelUsage,
    ProviderHealth,
    ProviderKind,
)
from .catalog import ModelProfile
from .hybrid import ProviderCapabilities
from .openai_compatible import OpenAICompatibleError, OpenAICompatibleProvider

BUILTIN_PROVIDER_ENDPOINTS: dict[str, tuple[str, ProviderKind]] = {
    "openai": ("https://api.openai.com/v1", ProviderKind.REMOTE),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        ProviderKind.REMOTE,
    ),
    "openrouter": ("https://openrouter.ai/api/v1", ProviderKind.REMOTE),
    "deepseek": ("https://api.deepseek.com/v1", ProviderKind.REMOTE),
    "groq": ("https://api.groq.com/openai/v1", ProviderKind.REMOTE),
    "ollama": ("http://127.0.0.1:11434/v1", ProviderKind.LOCAL),
    "lmstudio": ("http://127.0.0.1:1234/v1", ProviderKind.LOCAL),
    "anthropic": ("https://api.anthropic.com/v1", ProviderKind.REMOTE),
}


class ProviderSpec(JarvisBaseModel):
    """Declarative specification for constructing any supported LLM provider."""

    name: str
    vendor: str
    model: str
    base_url: str | None = None
    provider_kind: ProviderKind | None = None
    timeout_seconds: float = 90.0
    healthcheck_timeout_seconds: float = 5.0
    extra_headers: dict[str, str] = {}


class AnthropicProvider:
    """Native Anthropic Messages API adapter with ephemeral system prompt prefix caching."""

    provider_name: str
    provider_kind: ProviderKind = ProviderKind.REMOTE

    def __init__(
        self,
        *,
        provider_name: str = "anthropic",
        configured_model: str,
        api_key_getter: Callable[[], str | None],
        base_url: str = "https://api.anthropic.com/v1",
        timeout_seconds: float = 90.0,
        anthropic_version: str = "2023-06-01",
        client: httpx.Client | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._configured_model = configured_model
        self._api_key_getter = api_key_getter
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._anthropic_version = anthropic_version
        self._client = client
        self.capabilities = ProviderCapabilities(
            streaming=False,
            tool_calling=True,
            structured_output=False,
            images=True,
            audio=False,
            video=False,
            documents=True,
        )

    @property
    def configured_model(self) -> str:
        return self._configured_model

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self._base_url,
                timeout=self._timeout_seconds,
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        api_key = (self._api_key_getter() or "").strip()
        if not api_key:
            raise OpenAICompatibleError(
                f"API key missing for provider '{self.provider_name}'",
                provider_name=self.provider_name,
                status_code=401,
            )
        return {
            "x-api-key": api_key,
            "anthropic-version": self._anthropic_version,
            "content-type": "application/json",
        }

    def health_check(self) -> ProviderHealth:
        has_key = bool((self._api_key_getter() or "").strip())
        return ProviderHealth(
            provider_name=self.provider_name,
            healthy=has_key,
            details={"model": self._configured_model, "configured": has_key},
        )

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for tool in tools:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            converted.append(
                {
                    "name": str(fn["name"]),
                    "description": str(fn.get("description") or ""),
                    "input_schema": dict(
                        fn.get("parameters") or {"type": "object", "properties": {}}
                    ),
                }
            )
        return converted

    def infer(self, request: ModelRequest, profile: ModelProfile) -> ModelResponse:
        started_at = time.perf_counter()
        system_parts: list[str] = []
        messages: list[dict[str, Any]] = []

        for msg in request.messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == "tool":
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id or "tool",
                                "content": msg.content,
                            }
                        ],
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                blocks: list[dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    args = (
                        json.loads(tc.arguments)
                        if isinstance(tc.arguments, str)
                        else dict(tc.arguments or {})
                    )
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": args,
                        }
                    )
                messages.append({"role": "assistant", "content": blocks})
            else:
                role = "assistant" if msg.role == "assistant" else "user"
                messages.append({"role": role, "content": msg.content})

        if not messages and request.prompt:
            messages.append({"role": "user", "content": request.prompt})

        model_name = profile.model_name or self._configured_model
        payload: dict[str, Any] = {
            "model": model_name,
            "max_tokens": request.max_tokens or 4096,
            "messages": messages,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if system_parts:
            payload["system"] = [
                {
                    "type": "text",
                    "text": "\n\n".join(system_parts),
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        converted_tools = self._convert_tools(request.tools)
        if converted_tools:
            payload["tools"] = converted_tools

        try:
            response = self._http().post(
                "/messages",
                json=payload,
                headers=self._headers(),
                timeout=request.timeout_seconds or self._timeout_seconds,
            )
            if response.status_code >= 400:
                raise OpenAICompatibleError(
                    f"Anthropic API error ({response.status_code}): {response.text[:300]}",
                    provider_name=self.provider_name,
                    status_code=response.status_code,
                )
            data = response.json()
        except OpenAICompatibleError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            raise OpenAICompatibleError(
                f"Anthropic transport error: {exc}",
                provider_name=self.provider_name,
            ) from exc

        text_chunks: list[str] = []
        tool_calls: list[ModelToolCall] = []
        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and block.get("text"):
                text_chunks.append(str(block["text"]))
            elif btype == "tool_use":
                tool_calls.append(
                    ModelToolCall(
                        id=str(block.get("id") or ""),
                        name=str(block.get("name") or ""),
                        arguments=dict(block.get("input") or {}),
                    )
                )

        usage_raw = data.get("usage") or {}
        in_tok = usage_raw.get("input_tokens")
        out_tok = usage_raw.get("output_tokens")
        total_tok = (
            (int(in_tok) + int(out_tok))
            if in_tok is not None and out_tok is not None
            else None
        )
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
        return ModelResponse(
            provider_name=self.provider_name,
            provider_kind=self.provider_kind,
            logical_model=profile.logical_name,
            model_name=str(data.get("model") or model_name),
            content="".join(text_chunks),
            tool_calls=tool_calls,
            raw=data,
            latency_ms=latency_ms,
            usage=ModelUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=total_tok,
            ),
        )


def build_provider_from_spec(
    spec: ProviderSpec,
    *,
    api_key_getter: Callable[[], str | None] | None = None,
    client: httpx.Client | None = None,
) -> OpenAICompatibleProvider | AnthropicProvider:
    """Build a ModelProvider for any supported vendor (Anthropic, OpenAI, Gemini, OpenRouter, Ollama, etc.)."""
    vendor = spec.vendor.strip().casefold()
    default_url, default_kind = BUILTIN_PROVIDER_ENDPOINTS.get(
        vendor, ("", ProviderKind.REMOTE)
    )
    resolved_url = (spec.base_url or default_url).strip()
    resolved_kind = spec.provider_kind or default_kind
    key_fn = api_key_getter or (lambda: None)

    if vendor == "anthropic":
        return AnthropicProvider(
            provider_name=spec.name,
            configured_model=spec.model,
            api_key_getter=key_fn,
            base_url=resolved_url or "https://api.anthropic.com/v1",
            timeout_seconds=spec.timeout_seconds,
            client=client,
        )

    if not resolved_url:
        raise ValueError(
            f"Provider '{spec.name}' (vendor={spec.vendor!r}) requires a base_url"
        )

    def _headers() -> dict[str, str]:
        headers = dict(spec.extra_headers)
        key = (key_fn() or "").strip()
        if key:
            headers.setdefault("Authorization", f"Bearer {key}")
        return headers

    return OpenAICompatibleProvider(
        provider_name=spec.name,
        provider_kind=resolved_kind,
        base_url=resolved_url,
        configured_model=spec.model,
        timeout_seconds=spec.timeout_seconds,
        healthcheck_timeout_seconds=spec.healthcheck_timeout_seconds,
        capabilities=ProviderCapabilities(
            streaming=True,
            tool_calling=True,
            structured_output=True,
            images=True,
            audio=False,
            video=False,
            documents=True,
        ),
        client=client,
        headers_factory=_headers,
    )


__all__ = [
    "AnthropicProvider",
    "BUILTIN_PROVIDER_ENDPOINTS",
    "ProviderSpec",
    "build_provider_from_spec",
]
