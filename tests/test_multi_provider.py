from __future__ import annotations

import json

import httpx

from jarvis.models_runtime import (
    AnthropicProvider,
    ProviderSpec,
    build_provider_from_spec,
)
from jarvis.models_runtime.base import ModelMessage, ModelRequest, ProviderKind
from jarvis.models_runtime.catalog import ModelProfile


def _profile(provider: str, model: str) -> ModelProfile:
    return ModelProfile(
        logical_name="general_assistant",
        provider=provider,
        provider_kind="remote",
        model_name=model,
        purpose="test",
    )


def test_build_provider_from_spec_supports_openai_gemini_ollama_openrouter() -> None:
    gemini = build_provider_from_spec(
        ProviderSpec(name="gemini_main", vendor="gemini", model="gemini-2.5-flash"),
        api_key_getter=lambda: "test-key",
    )
    ollama = build_provider_from_spec(
        ProviderSpec(name="ollama_local", vendor="ollama", model="qwen3:8b"),
    )
    openrouter = build_provider_from_spec(
        ProviderSpec(name="or_main", vendor="openrouter", model="anthropic/claude-sonnet-4"),
        api_key_getter=lambda: "or-key",
    )

    assert gemini.provider_kind == ProviderKind.REMOTE
    assert "generativelanguage.googleapis.com" in gemini.base_url
    assert ollama.provider_kind == ProviderKind.LOCAL
    assert "11434" in ollama.base_url
    assert "openrouter.ai" in openrouter.base_url


def test_anthropic_provider_sends_ephemeral_system_cache_and_parses_tool_use() -> None:
    captured: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "model": "claude-sonnet-4-20250514",
                "content": [
                    {"type": "text", "text": "Voy a consultar la skill."},
                    {
                        "type": "tool_use",
                        "id": "toolu_123",
                        "name": "skills.view",
                        "input": {"name": "research-web"},
                    },
                ],
                "usage": {"input_tokens": 120, "output_tokens": 45},
            },
        )

    client = httpx.Client(
        base_url="https://api.anthropic.com/v1",
        transport=httpx.MockTransport(_handler),
    )
    provider = build_provider_from_spec(
        ProviderSpec(
            name="claude_main",
            vendor="anthropic",
            model="claude-sonnet-4-20250514",
        ),
        api_key_getter=lambda: "sk-ant-test",
        client=client,
    )
    assert isinstance(provider, AnthropicProvider)
    assert provider.health_check().healthy is True

    req = ModelRequest(
        task_type="assistant",
        messages=[
            ModelMessage(role="system", content="Eres JARVIS."),
            ModelMessage(role="user", content="Investiga sobre fusion nuclear."),
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "skills.view",
                    "description": "Load skill body",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                },
            }
        ],
    )
    response = provider.infer(req, _profile("claude_main", "claude-sonnet-4-20250514"))

    assert response.content == "Voy a consultar la skill."
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "skills.view"
    assert response.tool_calls[0].arguments == {"name": "research-web"}
    assert response.usage.total_tokens == 165

    body = captured["body"]
    assert isinstance(body, dict)
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["tools"][0]["input_schema"]["required"] == ["name"]
