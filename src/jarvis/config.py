from __future__ import annotations

from pathlib import Path
import logging
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from jarvis.core.modes import ExecutionMode
from jarvis.reasoning import ReasoningPreference
from jarvis.runtime_paths import resolve_user_data_path, user_logs_dir

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_ENV_FILE = _REPO_ROOT / ".env"


class LLMModelTarget(BaseModel):
    """One explicitly configured model role; unspecified capabilities stay unknown."""

    provider: Literal["qwen", "ollama", "llama_cpp", "vllm", "openai_compatible"]
    model: str = Field(min_length=1)
    base_url: str | None = None
    context_window_tokens: int | None = Field(default=None, gt=0)
    capabilities: dict[str, Literal["supported", "unsupported", "unknown"]] = Field(
        default_factory=dict
    )
    fallbacks: tuple[str, ...] = ()

    @field_validator("capabilities")
    @classmethod
    def validate_capabilities(cls, value: dict[str, str]) -> dict[str, str]:
        valid = {
            "text_generation", "streaming", "tool_calling", "structured_output",
            "reasoning", "vision", "embeddings",
        }
        unknown = set(value) - valid
        if unknown:
            raise ValueError(f"unknown LLM capabilities: {', '.join(sorted(unknown))}")
        return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_DEFAULT_ENV_FILE),
        env_prefix="JARVIS_",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Jarvis"
    environment: str = "local"
    log_level: str = "INFO"
    json_logs: bool = True
    data_dir: Path = Path("runtime")
    logs_dir: Path | None = None
    log_file_name: str = "jarvis.log"
    log_file_max_bytes: int = 5_000_000
    log_file_backup_count: int = 5
    workspace_root: Path = Field(default_factory=Path.cwd)
    database_url: str | None = None
    command_allowlist: tuple[str, ...] = ()
    research_allowed_roots: tuple[Path, ...] = ()
    research_default_extensions: tuple[str, ...] = (
        ".md",
        ".py",
        ".txt",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
    )
    research_max_file_size_bytes: int = 1_000_000
    automation_timezone: str = "UTC"
    state_history_limit: int = 50
    ops_event_history_limit: int = 200
    ops_snapshot_history_limit: int = 50
    ops_receipt_retention_limit: int = 100
    ops_default_timeout_ms: int = 5_000
    ops_health_timeout_ms: int = 1_500
    ops_recovery_timeout_ms: int = 10_000
    ops_shutdown_timeout_ms: int = 5_000
    ops_retry_budget_window_seconds: float = 60.0
    ops_retry_budget_max_retries: int = 10
    ops_retry_max_attempts: int = 2
    ops_retry_base_backoff_seconds: float = 0.1
    ops_retry_max_backoff_seconds: float = 1.5
    ops_breaker_failure_threshold: int = 3
    ops_breaker_recovery_timeout_seconds: float = 30.0
    ops_slow_operation_threshold_ms: float = 1_000.0
    ops_watchdog_poll_interval_seconds: float = 1.0
    ops_resource_poll_interval_seconds: float = 5.0
    ops_operation_history_limit: int = 200
    ops_default_max_concurrent_operations: int = 8
    ops_default_queue_limit: int = 16
    ops_retention_max_age_seconds: float = 86_400.0
    ops_snapshot_retention_max_age_seconds: float = 604_800.0
    ops_log_retention_max_age_seconds: float = 1_209_600.0
    ops_auto_recover_models: bool = True
    ops_auto_recover_voice: bool = True
    ops_auto_recover_vision: bool = True
    ops_auto_recover_system: bool = False
    ops_auto_recover_unity: bool = False
    ops_auto_recover_cooldown_seconds: float = 60.0
    ops_auto_recover_max_attempts_per_window: int = 2
    ops_auto_recover_window_seconds: float = 300.0
    default_mode: ExecutionMode = ExecutionMode.ASSIST
    sqlite_busy_timeout_ms: int = 5_000
    sqlite_pool_pre_ping: bool = True
    sqlite_check_same_thread: bool = False
    llm_mode: Literal["auto", "nvidia_api", "local"] = Field(
        default="auto",
        validation_alias=AliasChoices("JARVIS_LLM_MODE", "llm_mode"),
    )
    nvidia_api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
        validation_alias=AliasChoices("NVIDIA_API_KEY", "JARVIS_NVIDIA_API_KEY", "nvidia_api_key"),
    )
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        validation_alias=AliasChoices("NVIDIA_BASE_URL", "JARVIS_NVIDIA_BASE_URL", "nvidia_base_url"),
    )
    nvidia_model: str = Field(
        default="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        validation_alias=AliasChoices("NVIDIA_MODEL", "JARVIS_NVIDIA_MODEL", "nvidia_model"),
    )
    nvidia_timeout_seconds: float = 90.0
    nvidia_healthcheck_timeout_seconds: float = 5.0
    # None = auto-detect by model family (reasoning, glm-5, deepseek, r1).
    nvidia_reasoning_budget: bool | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "NVIDIA_REASONING_BUDGET", "JARVIS_NVIDIA_REASONING_BUDGET"
        ),
    )
    nvidia_reasoning_min_completion_tokens: int = Field(
        default=512,
        gt=0,
        validation_alias=AliasChoices(
            "NVIDIA_REASONING_MIN_COMPLETION_TOKENS",
            "JARVIS_NVIDIA_REASONING_MIN_COMPLETION_TOKENS",
            "nvidia_reasoning_min_completion_tokens",
        ),
    )
    brave_search_api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
        validation_alias=AliasChoices(
            "BRAVE_SEARCH_API_KEY",
            "JARVIS_BRAVE_SEARCH_API_KEY",
            "BRAVE_API_KEY",
            "brave_search_api_key",
        ),
    )
    you_search_api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
        validation_alias=AliasChoices("YDC_API_KEY", "JARVIS_YDC_API_KEY", "you_search_api_key"),
    )
    exa_search_api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
        validation_alias=AliasChoices("EXA_API_KEY", "JARVIS_EXA_API_KEY", "exa_search_api_key"),
    )
    searxng_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("SEARXNG_BASE_URL", "JARVIS_SEARXNG_BASE_URL", "searxng_base_url"),
    )
    web_search_provider: str = "brave"
    web_search_enabled: bool | None = None
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_search_timeout_seconds: float = Field(default=8.0, ge=1.0, le=20.0)
    web_search_health_ttl_seconds: float = Field(default=300.0, ge=0.0, le=3600.0)
    search_quick_max_queries: int = Field(default=1, ge=1, le=4)
    search_normal_max_queries: int = Field(default=3, ge=1, le=8)
    search_deep_max_queries: int = Field(default=10, ge=2, le=30)
    search_max_results_per_query: int = Field(default=8, ge=1, le=10)
    search_max_total_results: int = Field(default=80, ge=5, le=300)
    search_quick_max_pages: int = Field(default=3, ge=1, le=10)
    search_normal_max_pages: int = Field(default=6, ge=1, le=20)
    search_deep_max_pages: int = Field(default=12, ge=2, le=40)
    search_max_bytes_per_page: int = Field(default=2_000_000, ge=50_000, le=10_000_000)
    search_max_evidence_chunks: int = Field(default=36, ge=1, le=200)
    search_max_context_tokens: int = Field(default=12_000, ge=512, le=64_000)
    search_max_research_rounds: int = Field(default=3, ge=1, le=8)
    search_request_timeout_seconds: float = Field(default=12.0, ge=1.0, le=60.0)
    search_query_cache_ttl_seconds: float = Field(default=120.0, ge=0.0, le=3600.0)
    search_fetch_cache_ttl_seconds: float = Field(default=600.0, ge=0.0, le=86_400.0)
    search_max_concurrent_queries: int = Field(default=3, ge=1, le=8)
    search_max_concurrent_fetches: int = Field(default=4, ge=1, le=12)
    search_max_rate_limit_backoff_seconds: float = Field(default=2.0, ge=0.0, le=10.0)
    search_min_information_gain: float = Field(default=0.08, ge=0.0, le=1.0)
    search_max_stagnant_rounds: int = Field(default=1, ge=1, le=3)
    search_file_max_results: int = Field(default=30, ge=1, le=100)
    search_file_max_bytes: int = Field(default=300_000, ge=10_000, le=2_000_000)
    reasoning_preference: ReasoningPreference = Field(
        default=ReasoningPreference.AUTO,
        validation_alias=AliasChoices(
            "REASONING_PREFERENCE", "JARVIS_REASONING_PREFERENCE", "reasoning_preference"
        ),
    )
    nvidia_circuit_failure_threshold: int = 3
    nvidia_circuit_cooldown_seconds: float = 30.0
    local_llm_base_url: str = Field(
        default="http://127.0.0.1:8081/v1",
        validation_alias=AliasChoices("LOCAL_LLM_BASE_URL", "JARVIS_LOCAL_LLM_BASE_URL", "local_llm_base_url"),
    )
    local_llm_model: str = Field(
        default="Qwen3.5-9B-IQ4_XS",
        validation_alias=AliasChoices("LOCAL_LLM_MODEL", "JARVIS_LOCAL_LLM_MODEL", "local_llm_model"),
    )
    local_llm_model_aliases: tuple[str, ...] = Field(
        default=(),
        validation_alias=AliasChoices(
            "LOCAL_LLM_MODEL_ALIASES",
            "JARVIS_LOCAL_LLM_MODEL_ALIASES",
            "local_llm_model_aliases",
        ),
    )
    local_llm_timeout_seconds: float = 120.0
    local_llm_healthcheck_timeout_seconds: float = 5.0
    local_runtime_autostart: bool = True
    # May point to a GGUF file for an explicit override, or to the shared
    # models/llm directory for filename-independent model discovery.
    local_runtime_model_path: Path = Path("models/llm")
    local_runtime_mmproj_path: Path | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "LOCAL_RUNTIME_MMPROJ_PATH",
            "JARVIS_LOCAL_RUNTIME_MMPROJ_PATH",
            "local_runtime_mmproj_path",
        ),
    )
    local_llm_backend: Literal[
        "qwen", "ollama", "llama_cpp", "vllm", "openai_compatible"
    ] = Field(
        default="qwen",
        validation_alias=AliasChoices(
            "LOCAL_LLM_BACKEND", "JARVIS_LOCAL_LLM_BACKEND", "local_llm_backend"
        ),
    )
    local_llm_capabilities: tuple[str, ...] = Field(
        default=(),
        validation_alias=AliasChoices(
            "LOCAL_LLM_CAPABILITIES",
            "JARVIS_LOCAL_LLM_CAPABILITIES",
            "local_llm_capabilities",
        ),
    )
    llm_models: dict[str, LLMModelTarget] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("LLM_MODELS", "JARVIS_LLM_MODELS", "llm_models"),
    )
    local_runtime_cuda_binary: Path = Path(
        "runtimes/llama-cpp-cuda/llama-server.exe"
    )
    local_runtime_vulkan_binary: Path = Path(
        "runtimes/llama-cpp-vulkan/llama-server.exe"
    )
    local_runtime_cuda_base_url: str = "http://127.0.0.1:8081/v1"
    local_runtime_vulkan_base_url: str = "http://127.0.0.1:8080/v1"
    local_runtime_context_size: int = Field(default=8192, gt=0)
    local_runtime_parallel: int = Field(default=1, gt=0)
    local_runtime_profile_id: str = Field(
        default="configured-local-gguf",
        validation_alias=AliasChoices(
            "LOCAL_RUNTIME_PROFILE_ID",
            "JARVIS_LOCAL_RUNTIME_PROFILE_ID",
            "local_runtime_profile_id",
        ),
    )
    local_runtime_context_override: int | None = Field(
        default=None,
        gt=0,
        validation_alias=AliasChoices(
            "LOCAL_RUNTIME_CONTEXT_OVERRIDE",
            "JARVIS_LOCAL_RUNTIME_CONTEXT_OVERRIDE",
            "local_runtime_context_override",
        ),
    )

    @property
    def local_runtime_effective_context_size(self) -> int:
        """Ventana real del runtime local (el override manda sobre el default).

        El servidor arranca con este valor, asi que el presupuesto del cliente
        debe medir lo mismo: si el cliente cree que solo hay 8192 cuando el
        servidor sirve 12288, recorta contexto antes de acercarse al limite.
        """
        return self.local_runtime_context_override or self.local_runtime_context_size

    # Adapter LoRA (GGUF) del fine-tune: vacio = JARVIS corre con el base.
    local_runtime_lora_path: Path | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "LOCAL_RUNTIME_LORA_PATH",
            "JARVIS_LOCAL_RUNTIME_LORA_PATH",
            "local_runtime_lora_path",
        ),
    )
    # KV cache cuantizado: el KV de Qwen3.5 cuesta 128KB/token, asi que en
    # q8_0 la misma VRAM alcanza para el doble de ventana (llama.cpp exige
    # flash-attn para KV cuantizado; se enciende solo cuando aplica).
    local_runtime_kv_cache_type: Literal["f16", "q8_0", "q4_0"] = Field(
        default="f16",
        validation_alias=AliasChoices(
            "LOCAL_RUNTIME_KV_CACHE_TYPE",
            "JARVIS_LOCAL_RUNTIME_KV_CACHE_TYPE",
            "local_runtime_kv_cache_type",
        ),
    )
    local_runtime_ready_timeout_seconds: float = Field(default=120.0, gt=0)
    local_runtime_poll_interval_seconds: float = Field(default=0.5, gt=0)
    local_runtime_health_interval_seconds: float = Field(default=5.0, ge=0)
    local_runtime_stop_timeout_seconds: float = Field(default=10.0, gt=0)
    local_runtime_recovery_attempts: int = Field(default=2, gt=0)
    local_runtime_stop_on_shutdown: bool = True
    local_cpu_offload_gb: str = Field(
        default="auto",
        validation_alias=AliasChoices("LOCAL_CPU_OFFLOAD_GB", "JARVIS_LOCAL_CPU_OFFLOAD_GB", "local_cpu_offload_gb"),
    )
    local_gpu_memory_utilization: str = Field(
        default="auto",
        validation_alias=AliasChoices(
            "LOCAL_GPU_MEMORY_UTILIZATION",
            "JARVIS_LOCAL_GPU_MEMORY_UTILIZATION",
            "local_gpu_memory_utilization",
        ),
    )
    local_max_model_len: str = Field(
        default="auto",
        validation_alias=AliasChoices("LOCAL_MAX_MODEL_LEN", "JARVIS_LOCAL_MAX_MODEL_LEN", "local_max_model_len"),
    )
    local_tensor_parallel_size: str = Field(
        default="auto",
        validation_alias=AliasChoices(
            "LOCAL_TENSOR_PARALLEL_SIZE",
            "JARVIS_LOCAL_TENSOR_PARALLEL_SIZE",
            "local_tensor_parallel_size",
        ),
    )
    local_load_timeout_seconds: float = 900.0
    local_performance_profile: Literal["stable", "balanced", "performance", "custom"] = "stable"
    attachment_max_file_bytes: int = 50 * 1024 * 1024
    attachment_max_request_bytes: int = 200 * 1024 * 1024
    attachment_max_files_per_request: int = 16
    attachment_processing_timeout_seconds: float = 120.0
    attachment_video_max_frames: int = 12
    embedding_provider_default: str = "local_hash_embeddings"
    embedding_provider_fallback_order: tuple[str, ...] = ("local_hash_embeddings",)
    embedding_model_default: str = "jarvis-hash-embedding-v1"
    embeddings_enabled: bool = True
    semantic_chunk_size: int = 900
    semantic_chunk_overlap: int = 120
    semantic_top_k: int = 5
    semantic_min_score: float = 0.2
    semantic_reranking_type: str = "basic"
    semantic_context_char_budget: int = 4_000
    semantic_max_chunks_per_document: int = 200
    semantic_context_max_chunks: int = 8
    semantic_degradation_policy: str = "embedding_fallback_to_lexical_then_operational"
    ui_backend_kind: str = "windows"
    ui_blocked_window_titles: tuple[str, ...] = ("jarvis",)
    ui_allowed_window_titles: tuple[str, ...] = (
        "word",
        "excel",
        "powerpoint",
        "outlook",
        "notepad",
        "vscode",
        "visual studio code",
        "chrome",
        "google chrome",
        "opera",
        "opera gx",
        "calculadora",
        "calculator",
        "explorador de archivos",
        "explorer",
        "file explorer",
    )
    ui_require_confirmation_for_unknown_windows: bool = True
    ui_allow_discovered_applications: bool = True
    ui_hotkey_blocklist: tuple[str, ...] = ("alt+f4", "win+l")
    ui_default_block_size: int = 280
    ui_default_typing_interval_ms: int = 8
    ui_default_pause_between_blocks_ms: int = 120
    ui_max_text_length: int = 20_000
    ui_max_blocks_per_operation: int = 80
    ui_max_actions_per_minute: int = 120
    ui_watchdog_timeout_ms: int = 15_000
    ui_focus_timeout_seconds: float = 3.0
    ui_mouse_move_default_duration_seconds: float = 0.15
    ui_direct_write_requires_operator_mode: bool = True
    ui_direct_write_max_block_size: int = 500
    ui_copilot_pause_between_blocks_ms: int = 200
    writing_operation_timeout_ms: int = 180_000
    writing_context_timeout_ms: int = 15_000
    writing_generation_timeout_ms: int = 90_000
    writing_ui_write_timeout_ms: int = 90_000
    writing_ui_block_size: int = 500
    writing_ui_typing_interval_ms: int = 2
    writing_ui_pause_between_blocks_ms: int = 40
    voice_audio_input_backend_default: str = "sounddevice"
    voice_audio_output_backend_default: str = "winsound"
    voice_stt_provider_default: str = "in_memory"
    voice_stt_provider_fallback_order: tuple[str, ...] = ("in_memory",)
    voice_tts_provider_default: str = "coqui_xtts"
    voice_tts_provider_fallback_order: tuple[str, ...] = ("pyttsx3", "in_memory")
    voice_default_language: str = "es"
    voice_coqui_model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    voice_coqui_device_preference: str = "auto"
    voice_coqui_speaker_wav: Path | None = None
    voice_coqui_speaker_name: str | None = None
    voice_coqui_tos_agreed: bool = False
    # Optional cloud TTS; the provider registers only when both are set.
    elevenlabs_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ELEVENLABS_API_KEY", "JARVIS_ELEVENLABS_API_KEY", "elevenlabs_api_key"
        ),
    )
    elevenlabs_voice_id: str = Field(
        default="",
        validation_alias=AliasChoices(
            "ELEVENLABS_VOICE_ID", "JARVIS_ELEVENLABS_VOICE_ID", "elevenlabs_voice_id"
        ),
    )
    elevenlabs_model: str = Field(
        default="eleven_multilingual_v2",
        validation_alias=AliasChoices(
            "ELEVENLABS_MODEL", "JARVIS_ELEVENLABS_MODEL", "elevenlabs_model"
        ),
    )
    # Free neural cloud TTS via Microsoft Edge's Read-Aloud endpoint.
    voice_edge_tts_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "VOICE_EDGE_TTS_ENABLED", "JARVIS_VOICE_EDGE_TTS_ENABLED"
        ),
    )
    voice_edge_tts_voice: str = Field(
        default="es-MX-JorgeNeural",
        validation_alias=AliasChoices(
            "VOICE_EDGE_TTS_VOICE", "JARVIS_VOICE_EDGE_TTS_VOICE"
        ),
    )
    # Real embedded browser (Playwright/Chromium). Headed by default so
    # the user SEES JARVIS operate; disable to remove all browser actions.
    browser_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("BROWSER_ENABLED", "JARVIS_BROWSER_ENABLED"),
    )
    browser_headless: bool = Field(
        default=False,
        validation_alias=AliasChoices("BROWSER_HEADLESS", "JARVIS_BROWSER_HEADLESS"),
    )
    browser_read_max_chars: int = Field(
        default=6000,
        validation_alias=AliasChoices(
            "BROWSER_READ_MAX_CHARS", "JARVIS_BROWSER_READ_MAX_CHARS"
        ),
    )
    browser_timeout_seconds: float = Field(
        default=20.0,
        validation_alias=AliasChoices(
            "BROWSER_TIMEOUT_SECONDS", "JARVIS_BROWSER_TIMEOUT_SECONDS"
        ),
    )
    # Persistent profile: logins/cookies/localStorage survive restarts so
    # the user logs into Google/YouTube ONCE.
    browser_profile_persist: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "BROWSER_PROFILE_PERSIST", "JARVIS_BROWSER_PROFILE_PERSIST"
        ),
    )
    # VRAM dance: unload the local LLM while the local image model
    # generates, then unload the image model and restore the LLM.
    vram_swap_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("VRAM_SWAP_ENABLED", "JARVIS_VRAM_SWAP_ENABLED"),
    )
    # Local image model selector: "qwen_turbo" (Qwen-Image-2.1-Turbo, EL
    # motor de imagenes) or "sdxl" (legado). Sin modelos de Qwen en disco
    # la generacion falla con instrucciones de descarga (sin fallback).
    image_model_kind: str = Field(
        default="qwen_turbo",
        validation_alias=AliasChoices("IMAGE_MODEL_KIND", "JARVIS_IMAGE_MODEL_KIND"),
    )
    qwen_image_dir: Path = Field(
        default=Path("models/qwen_image_turbo"),
        validation_alias=AliasChoices("QWEN_IMAGE_DIR", "JARVIS_QWEN_IMAGE_DIR"),
    )
    # Guardian de caras prohibidas: banea la cara frente a la webcam y
    # bloquea la sesion cuando esa cara reaparece.
    face_guard_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "FACE_GUARD_ENABLED", "JARVIS_FACE_GUARD_ENABLED"
        ),
    )
    face_guard_models_dir: Path = Field(
        default=Path("models/face"),
        validation_alias=AliasChoices(
            "FACE_GUARD_MODELS_DIR", "JARVIS_FACE_GUARD_MODELS_DIR"
        ),
    )
    face_guard_match_threshold: float = Field(
        default=0.363,
        validation_alias=AliasChoices(
            "FACE_GUARD_MATCH_THRESHOLD", "JARVIS_FACE_GUARD_MATCH_THRESHOLD"
        ),
    )
    face_guard_consecutive_hits: int = Field(
        default=3,
        validation_alias=AliasChoices(
            "FACE_GUARD_CONSECUTIVE_HITS", "JARVIS_FACE_GUARD_CONSECUTIVE_HITS"
        ),
    )
    face_guard_interval_seconds: float = Field(
        default=4.0,
        validation_alias=AliasChoices(
            "FACE_GUARD_INTERVAL_SECONDS", "JARVIS_FACE_GUARD_INTERVAL_SECONDS"
        ),
    )
    # Gemini (AI Studio, free tier, no card): image generation in the
    # cloud — zero VRAM — and later the Live API for realtime voice.
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "GEMINI_API_KEY", "JARVIS_GEMINI_API_KEY", "gemini_api_key"
        ),
    )
    gemini_image_model: str = Field(
        default="gemini-2.5-flash-image",
        validation_alias=AliasChoices(
            "GEMINI_IMAGE_MODEL", "JARVIS_GEMINI_IMAGE_MODEL"
        ),
    )
    # Gemini Live: conversacion de voz en tiempo real (WebSocket).
    gemini_live_model: str = Field(
        default="gemini-3.8-live",
        validation_alias=AliasChoices(
            "GEMINI_LIVE_MODEL", "JARVIS_GEMINI_LIVE_MODEL"
        ),
    )
    gemini_live_voice: str = Field(
        default="Charon",
        validation_alias=AliasChoices(
            "GEMINI_LIVE_VOICE", "JARVIS_GEMINI_LIVE_VOICE"
        ),
    )
    gemini_live_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "GEMINI_LIVE_ENABLED", "JARVIS_GEMINI_LIVE_ENABLED"
        ),
    )
    skills_enabled: bool = True
    skills_dir: Path = Path("skills")
    mcp_enabled: bool = True
    mcp_config_path: Path = Path("mcp.json")
    plugins_enabled: bool = True
    plugins_dir: Path = Path("plugins")
    voice_clone_enabled: bool = True
    voice_clone_backend_default: str = ""
    voice_clone_profile_default: str = "jarvis_premium"
    voice_clone_sample_path: Path | None = None
    voice_clone_preprocess_enabled: bool = True
    voice_clone_quality_check_enabled: bool = True
    voice_clone_quality_threshold: float = 0.35
    voice_clone_openvoice_enabled: bool = False
    voice_clone_rvc_enabled: bool = False
    voice_profile_default: str = "jarvis_premium"
    voice_style_preset: str = "cinematic"
    voice_pause_style: str = "balanced"
    voice_speaking_rate: float = 0.90
    # Spoken once while a voice-originated request is being processed; it is
    # fixed courtesy text and never carries model reasoning. Empty disables.
    voice_thinking_phrase: str = Field(
        default="Un momento, señor.",
        validation_alias=AliasChoices(
            "VOICE_THINKING_PHRASE", "JARVIS_VOICE_THINKING_PHRASE"
        ),
    )
    voice_formality_level: int = 5
    voice_tts_rate: int = 168
    voice_cleanup_enabled: bool = True
    voice_style_enabled: bool = True
    voice_enabled: bool = True
    voice_start_muted: bool = False
    voice_input_enabled: bool = True
    voice_input_provider_default: str = "faster_whisper"
    voice_input_language: str = "es"
    voice_input_timeout_seconds: float = 4.0
    # Active listening: transcripts must open with the wake word (tolerant
    # to transcription noise); within the conversation window after a
    # dispatch the wake word is not required.
    voice_wake_word_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "VOICE_WAKE_WORD_ENABLED", "JARVIS_VOICE_WAKE_WORD_ENABLED"
        ),
    )
    voice_wake_word: str = Field(
        default="jarvis",
        validation_alias=AliasChoices("VOICE_WAKE_WORD", "JARVIS_VOICE_WAKE_WORD"),
    )
    # When the wake gate ignores substantive speech, say the protocol out
    # loud instead of going silent ("a veces no responde" reports).
    voice_wake_hint_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "VOICE_WAKE_HINT_ENABLED", "JARVIS_VOICE_WAKE_HINT_ENABLED"
        ),
    )
    voice_wake_hint_cooldown_seconds: float = Field(
        default=30.0,
        validation_alias=AliasChoices(
            "VOICE_WAKE_HINT_COOLDOWN_SECONDS",
            "JARVIS_VOICE_WAKE_HINT_COOLDOWN_SECONDS",
        ),
    )
    voice_input_continuous: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "VOICE_INPUT_CONTINUOUS", "JARVIS_VOICE_INPUT_CONTINUOUS"
        ),
    )
    voice_conversation_window_seconds: float = Field(
        default=25.0,
        validation_alias=AliasChoices(
            "VOICE_CONVERSATION_WINDOW_SECONDS",
            "JARVIS_VOICE_CONVERSATION_WINDOW_SECONDS",
        ),
    )
    voice_input_silence_threshold: float = 0.02
    voice_push_to_talk_default: bool = False
    voice_wakeword_enabled: bool = False
    voice_input_start_muted: bool = False
    voice_clap_sensitivity: float = 0.7
    voice_clap_cooldown_seconds: float = 0.15
    voice_clap_window_seconds: float = 0.8
    voice_silence_threshold: float = 0.02
    voice_speech_threshold: float = 0.05
    voice_buffer_chunk_seconds: float = 1.0
    voice_default_listen_seconds: float = 3.0
    voice_default_session_mode: str = "listen"
    voice_degradation_policy: str = "fallback_stt_tts_then_text"
    voice_max_session_seconds: float = 30.0
    voice_watchdog_timeout_ms: int = 45_000
    voice_default_rate: int = 180
    voice_default_voice_name: str | None = None
    voice_cancel_phrases: tuple[str, ...] = ("alto", "detente", "cancela", "stop", "cancel")
    voice_command_auto_route: bool = False
    voice_listen_playback_response: bool = False
    vision_enabled: bool = True
    vision_capture_backend_default: str = "windows_mss"
    vision_ocr_provider_default: str = "in_memory_ocr"
    vision_ocr_provider_fallback_order: tuple[str, ...] = ("in_memory_ocr",)
    vision_awareness_backend_default: str = "heuristic_vision"
    vision_max_image_width: int = 3840
    vision_max_image_height: int = 2160
    vision_max_capture_area: int = 8_294_400
    vision_max_image_bytes: int = 12_000_000
    vision_ocr_max_blocks: int = 500
    vision_watchdog_timeout_ms: int = 20_000
    vision_default_ocr_language: str = "spa"
    vision_store_captures: bool = False
    vision_capture_dir: Path | None = None
    vision_redact_sensitive_regions: bool = False
    vision_degradation_policy: str = "awareness_fallback_to_ocr_then_ui_tree_then_metadata"
    autonomy_enabled: bool = True
    autonomy_default_level: str = "assisted"
    autonomy_max_steps: int = 12
    autonomy_max_duration_seconds: float = 180.0
    autonomy_max_concurrent_missions: int = 4
    autonomy_watchdog_timeout_ms: int = 60_000
    autonomy_max_replans: int = 3
    autonomy_max_retries_per_step: int = 2
    autonomy_default_verification_policy: str = "receipt_plus_observation"
    autonomy_high_risk_requires_confirmation: bool = True
    autonomy_default_strategy: str = "balanced"
    autonomy_stop_on_low_confidence: bool = True
    autonomy_reflection_enabled: bool = True
    agent_max_steps: int = Field(default=8, gt=0)
    agent_timeout_seconds: float = Field(default=120.0, gt=0)
    agent_max_repeated_action_signature: int = Field(default=2, gt=0)
    pre_lora_agentic_scaffold_enabled: bool = True
    pre_lora_agentic_profile: Literal["off", "compact", "full"] = "full"
    pre_lora_max_relevant_tools: int = Field(default=24, ge=1, le=64)
    pre_lora_max_schema_tokens: int = Field(default=2_400, ge=256, le=8_192)
    neural_router_shadow_enabled: bool = True
    neural_router_routing_enabled: bool = True
    neural_router_min_confidence: float = Field(default=0.10, ge=0.0, le=1.0)
    neural_router_min_score_margin: float = Field(default=0.03, ge=0.0, le=1.0)
    neural_router_feature_dimension: int = Field(default=256, gt=0)
    neural_router_hidden_dimension: int = Field(default=32, gt=0)
    neural_router_epochs: int = Field(default=180, gt=0)
    neural_router_learning_rate: float = Field(default=0.08, gt=0)
    system_runtime_enabled: bool = True
    system_backend_kind: str = "native"
    system_search_roots: tuple[Path, ...] = ()
    system_known_locations: dict[str, str] = Field(default_factory=dict)
    system_search_max_depth: int = 5
    system_search_max_results: int = 20
    system_search_max_nodes: int = 5_000
    system_operation_timeout_ms: int = 10_000
    system_max_path_length: int = 4096
    system_search_excluded_dirnames: tuple[str, ...] = (
        "$recycle.bin",
        "system volume information",
        "__pycache__",
        ".git",
        "node_modules",
    )
    system_blocked_extensions: tuple[str, ...] = (".bat", ".cmd", ".ps1", ".vbs", ".js", ".jse", ".wsf", ".wsh", ".reg")
    system_allowed_uri_schemes: tuple[str, ...] = ("http", "https", "mailto", "file")
    system_blocked_uri_schemes: tuple[str, ...] = ("javascript", "data", "vbscript", "ms-settings")
    system_require_confirmation_for_launch: bool = True
    system_require_confirmation_for_system_roots: bool = True
    system_require_confirmation_for_executable_open: bool = True
    system_require_confirmation_for_network_or_removable: bool = True
    system_sensitive_roots: tuple[Path, ...] = ()
    system_allowed_application_ids: tuple[str, ...] = ()
    system_allowed_executables: tuple[str, ...] = ()
    system_blocked_paths: tuple[Path, ...] = ()
    unity_runtime_enabled: bool = True
    unity_discovery_roots: tuple[Path, ...] = ()
    unity_known_locations: dict[str, str] = Field(default_factory=dict)
    unity_search_max_depth: int = 6
    unity_search_max_results: int = 50
    unity_project_allowed_roots: tuple[Path, ...] = ()
    unity_project_blocked_roots: tuple[Path, ...] = ()
    unity_allowed_installation_paths: tuple[Path, ...] = ()
    unity_require_confirmation_for_project_creation: bool = True
    unity_require_confirmation_for_script_overwrite: bool = True
    unity_require_confirmation_for_editor_open: bool = True
    unity_require_confirmation_for_bridge_commands: bool = True
    unity_blocked_asset_paths: tuple[Path, ...] = ()
    unity_blocked_extensions: tuple[str, ...] = (".dll", ".exe", ".bat", ".cmd", ".ps1")
    unity_default_scripts_folder: str = "Assets/Scripts"
    unity_default_namespace: str | None = None
    unity_bridge_enabled: bool = True
    unity_bridge_backend_default: str = "noop"
    unity_bridge_transport_default: str = "stub"
    unity_bridge_host: str = "127.0.0.1"
    unity_bridge_port: int = 57991
    unity_bridge_timeout_ms: int = 2_500
    unity_bridge_retry_count: int = 1
    unity_bridge_watchdog_timeout_ms: int = 10_000
    unity_max_sessions: int = 8
    unity_launch_strategy_default: str = "direct_editor"
    unity_hub_path: str | None = None
    unity_editor_fallback_paths: tuple[str, ...] = ()
    unity_auto_connect_bridge: bool = True
    unity_require_confirmation_for_launch: bool = True
    semantic_limits_by_source_type: dict[str, int] = Field(
        default_factory=lambda: {
            "book": 500,
            "pdf": 400,
            "markdown": 200,
            "research_note": 150,
            "draft": 150,
            "note": 100,
            "text": 150,
            "json": 150,
        }
    )
    chat_default_max_tokens: int = 500
    chat_fast_max_tokens: int = 160
    chat_detailed_max_tokens: int = 1200
    conversation_context_max_tokens: int = Field(default=16_384, gt=0)
    conversation_context_safety_margin_tokens: int = Field(default=512, ge=0)
    conversation_context_recent_turns: int = Field(default=8, gt=0)
    conversation_context_memory_top_k: int = Field(default=5, ge=0)
    conversation_context_attachment_char_budget: int = Field(default=12_000, ge=0)
    chat_temperature: float = 0.4
    llm_timeout_seconds: float = 60.0
    llm_fast_timeout_seconds: float = 20.0
    llm_detailed_timeout_seconds: float = 120.0
    web_synthesis_timeout_seconds: float = 600.0
    web_synthesis_max_sources: int = 3
    web_synthesis_snippet_chars: int = 500
    research_visible_sources: int = 5
    research_synthesis_max_tokens: int = 900
    research_short_max_tokens: int = 220
    research_final_answer_max_tokens: int = Field(default=1_200, ge=256, le=8_192)
    research_deep_final_max_tokens: int = Field(default=3_200, ge=512, le=12_000)
    research_final_output_reserve_tokens: int = Field(default=3_200, ge=256, le=12_000)
    research_max_synthesis_attempts: int = Field(default=3, ge=1, le=3)
    research_max_section_repairs: int = Field(default=2, ge=0, le=2)
    research_max_gap_searches: int = Field(default=2, ge=0, le=2)
    research_max_output_continuations: int = Field(default=2, ge=0, le=2)
    unity_allowed_bridge_commands: tuple[str, ...] = ()
    unity_blocked_bridge_commands: tuple[str, ...] = ()
    unity_require_confirmation_for_editor_commands: bool = True
    unity_require_confirmation_for_custom_commands: bool = True
    unity_allow_stub_when_bridge_unavailable: bool = True
    unity_launch_arguments: tuple[str, ...] = ()
    research_runtime_enabled: bool = True
    research_default_collection: str = "deep_research"
    research_default_max_steps: int = 12
    research_default_max_duration_seconds: float = 90.0
    research_default_max_sources: int = 6
    research_default_max_findings: int = 20
    research_max_concurrent_tasks: int = 3
    # Synthesis may legitimately exceed the generic UI watchdog when using a
    # remote model; keep it bounded but avoid cancelling healthy live research.
    research_watchdog_timeout_ms: int = 600_000
    research_require_citations: bool = True
    indexing_runtime_enabled: bool = True
    indexing_auto_sync_on_start: bool = False
    indexing_auto_index_research: bool = True
    indexing_auto_index_writing: bool = True
    indexing_default_batch_size: int = 32
    indexing_max_concurrent_runs: int = 2
    indexing_default_chunk_size: int = 900
    indexing_default_chunk_overlap: int = 120
    indexing_max_chunks_per_document: int = 200
    indexing_max_file_size_bytes: int = 2_000_000
    indexing_snapshot_retention: int = 20
    indexing_degradation_policy: str = "incremental_sync_with_semantic_projection"
    indexing_allowed_extensions: tuple[str, ...] = (
        ".txt",
        ".md",
        ".markdown",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
        ".py",
        ".cs",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".cpp",
        ".h",
        ".hpp",
        ".unity",
        ".prefab",
        ".asset",
        ".asmdef",
        ".pdf",
    )
    indexing_sensitive_name_patterns: tuple[str, ...] = (
        ".env",
        ".env.*",
        "*.pem",
        "*.key",
        "*.pfx",
        "*.kdbx",
        "*secret*",
        "*credential*",
        "*token*",
    )
    indexing_excluded_dirnames: tuple[str, ...] = (
        ".git",
        ".venv",
        ".venv312",
        ".venv_legacy_src_backup",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        "Library",
        "Temp",
        "Logs",
        "obj",
        "bin",
    )
    hud_enabled: bool = True
    hud_poll_interval_ms: int = 5000
    image_enabled: bool = True
    image_backend: str = "diffusers"
    image_model_path: Path = Path("models/image/checkpoints/juggernautXL_v8Rundiffusion.safetensors")
    image_output_dir: Path | None = None
    image_keep_model_loaded: bool = True
    image_idle_unload_minutes: int = 20
    image_default_width: int = 768
    image_default_height: int = 768
    image_default_steps: int = 25
    image_default_cfg: float = 7.0
    image_timeout_seconds: int = 1800

    @field_validator(
        "data_dir",
        "logs_dir",
        "workspace_root",
        "vision_capture_dir",
        "voice_coqui_speaker_wav",
        "voice_clone_sample_path",
        "image_model_path",
        "image_output_dir",
        mode="before",
    )
    @classmethod
    def _coerce_path(cls, value: str | Path | None) -> Path | None:
        if value is None:
            return value
        return Path(value).expanduser()

    @field_validator(
        "research_allowed_roots",
        "system_search_roots",
        "system_sensitive_roots",
        "system_blocked_paths",
        "unity_discovery_roots",
        "unity_project_allowed_roots",
        "unity_project_blocked_roots",
        "unity_allowed_installation_paths",
        "unity_blocked_asset_paths",
        mode="before",
    )
    @classmethod
    def _coerce_roots(cls, value: object) -> tuple[Path, ...]:
        if value in (None, "", ()):
            return ()
        if isinstance(value, str):
            parts = [item.strip() for item in value.split(",") if item.strip()]
            return tuple(Path(item).expanduser() for item in parts)
        if isinstance(value, (list, tuple)):
            return tuple(Path(item).expanduser() for item in value)
        raise TypeError("research_allowed_roots must be a string or a sequence of paths")

    @field_validator("command_allowlist", mode="before")
    @classmethod
    def _coerce_allowlist(cls, value: object) -> tuple[str, ...]:
        if value in (None, "", ()):
            return ()
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        if isinstance(value, (list, tuple)):
            return tuple(str(item).strip() for item in value if str(item).strip())
        raise TypeError("command_allowlist must be a string or a sequence of strings")

    @field_validator("ui_blocked_window_titles", "ui_allowed_window_titles", "ui_hotkey_blocklist", mode="before")
    @classmethod
    def _coerce_string_tuple(cls, value: object) -> tuple[str, ...]:
        if value in (None, "", ()):
            return ()
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        if isinstance(value, (list, tuple)):
            return tuple(str(item).strip() for item in value if str(item).strip())
        raise TypeError("value must be a string or a sequence of strings")

    @field_validator(
        "voice_stt_provider_fallback_order",
        "voice_tts_provider_fallback_order",
        "voice_cancel_phrases",
        "vision_ocr_provider_fallback_order",
        "system_search_excluded_dirnames",
        "system_blocked_extensions",
        "system_allowed_uri_schemes",
        "system_blocked_uri_schemes",
        "system_allowed_application_ids",
        "system_allowed_executables",
        "unity_blocked_extensions",
        "unity_allowed_bridge_commands",
        "unity_blocked_bridge_commands",
        "unity_editor_fallback_paths",
        "unity_launch_arguments",
        "indexing_allowed_extensions",
        "indexing_sensitive_name_patterns",
        "indexing_excluded_dirnames",
        mode="before",
    )
    @classmethod
    def _coerce_voice_string_tuple(cls, value: object) -> tuple[str, ...]:
        if value in (None, "", ()):
            return ()
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        if isinstance(value, (list, tuple)):
            return tuple(str(item).strip() for item in value if str(item).strip())
        raise TypeError("value must be a string or a sequence of strings")

    @field_validator("system_known_locations", mode="before")
    @classmethod
    def _coerce_system_known_locations(cls, value: object) -> dict[str, str]:
        if value in (None, "", ()):
            return {}
        if isinstance(value, dict):
            return {str(key): str(item) for key, item in value.items()}
        raise TypeError("system_known_locations must be a dictionary of location ids to paths")

    @field_validator("unity_known_locations", mode="before")
    @classmethod
    def _coerce_unity_known_locations(cls, value: object) -> dict[str, str]:
        if value in (None, "", ()):
            return {}
        if isinstance(value, dict):
            return {str(key): str(item) for key, item in value.items()}
        raise TypeError("unity_known_locations must be a dictionary of location ids to paths")

    @field_validator("embedding_provider_fallback_order", mode="before")
    @classmethod
    def _coerce_embedding_provider_order(cls, value: object) -> tuple[str, ...]:
        if value in (None, "", ()):
            return ()
        if isinstance(value, str):
            return tuple(item.strip() for item in value.split(",") if item.strip())
        if isinstance(value, (list, tuple)):
            return tuple(str(item).strip() for item in value if str(item).strip())
        raise TypeError("embedding_provider_fallback_order must be a string or a sequence of strings")

    @property
    def resolved_data_dir(self) -> Path:
        return resolve_user_data_path(self.data_dir)

    @property
    def resolved_workspace_root(self) -> Path:
        configured = self.workspace_root.expanduser().resolve()
        candidates = [configured]
        # Launchers commonly run from the parent directory (jarvis/), while
        # the checkout lives in jarvis/Jarvis/. Prefer a directory that is
        # demonstrably a project root instead of relying on cwd shape.
        if not (configured / "pyproject.toml").exists() and (configured / "Jarvis").is_dir():
            candidates.insert(0, (configured / "Jarvis").resolve())
        if (configured == Path.cwd().resolve()) and _REPO_ROOT not in candidates:
            candidates.append(_REPO_ROOT)
        selected = next((path for path in candidates if (path / "pyproject.toml").exists()), candidates[0])
        logging.getLogger("jarvis.config").info(
            "workspace_root_resolved",
            extra={"configured": str(configured), "candidates": [str(path) for path in candidates], "selected": str(selected)},
        )
        return selected

    @property
    def resolved_skills_dir(self) -> Path:
        configured = self.skills_dir
        if configured.is_absolute():
            return configured
        return self.resolved_workspace_root / configured

    @property
    def resolved_mcp_config_path(self) -> Path:
        configured = self.mcp_config_path
        if configured.is_absolute():
            return configured
        return self.resolved_workspace_root / configured

    @property
    def resolved_plugins_dir(self) -> Path:
        configured = self.plugins_dir
        if configured.is_absolute():
            return configured
        return self.resolved_workspace_root / configured

    @property
    def resolved_logs_dir(self) -> Path:
        if self.logs_dir is not None:
            return (
                self.logs_dir.resolve(strict=False)
                if self.logs_dir.is_absolute()
                else (user_logs_dir() / self.logs_dir).resolve(strict=False)
            )
        return user_logs_dir().resolve(strict=False)

    @property
    def resolved_vision_capture_dir(self) -> Path:
        if self.vision_capture_dir is not None:
            return self.vision_capture_dir.resolve()
        return (self.resolved_data_dir / "captures").resolve()

    @property
    def resolved_voice_coqui_speaker_wav(self) -> Path | None:
        return self._resolve_voice_resource(self.voice_coqui_speaker_wav, "coqui_speaker_wav")

    @property
    def resolved_voice_clone_sample_path(self) -> Path | None:
        return self._resolve_voice_resource(self.voice_clone_sample_path, "clone_sample")

    def _resolve_voice_resource(self, configured: Path | None, kind: str) -> Path | None:
        if configured is None:
            return None
        configured = configured.expanduser()
        candidates: list[Path] = []
        if configured.is_absolute():
            candidates.append(configured.resolve())
            folded_parts = [part.casefold() for part in configured.parts]
            if "voice_samples" in folded_parts:
                index = folded_parts.index("voice_samples")
                suffix = Path(*configured.parts[index:])
                candidates.append((self.resolved_workspace_root / suffix).resolve())
        else:
            candidates.append((self.resolved_workspace_root / configured).resolve())
            candidates.append((_REPO_ROOT / configured).resolve())
        candidates = list(dict.fromkeys(candidates))
        selected = next((path for path in candidates if path.exists()), candidates[0])
        logging.getLogger("jarvis.config").info(
            "voice_resource_path_resolved",
            extra={"kind": kind, "configured": str(configured), "candidates": [str(path) for path in candidates], "selected": str(selected), "exists": selected.exists()},
        )
        return selected

    @property
    def resolved_image_model_path(self) -> Path:
        candidates = self.image_model_path_candidates
        selected = next((path for path in candidates if path.exists()), candidates[0])
        logging.getLogger("jarvis.config").info(
            "image_model_path_resolved",
            extra={"configured": str(self.image_model_path), "cwd": str(Path.cwd()), "repo_root": str(_REPO_ROOT), "candidates": [str(path) for path in candidates], "selected": str(selected), "exists": selected.exists()},
        )
        return selected

    @property
    def image_model_path_candidates(self) -> tuple[Path, ...]:
        """Return deterministic checkpoint candidates independent of cwd."""
        if self.image_model_path.is_absolute():
            return (self.image_model_path.resolve(),)
        configured_root = self.workspace_root.expanduser().resolve()
        candidates = [
            (self.resolved_workspace_root / self.image_model_path).resolve(),
            (configured_root / "Jarvis" / self.image_model_path).resolve(),
        ]
        if configured_root == Path.cwd().resolve():
            candidates.append((_REPO_ROOT / self.image_model_path).resolve())
        return tuple(dict.fromkeys(candidates))

    @property
    def resolved_image_output_dir(self) -> Path:
        if self.image_output_dir is not None:
            return resolve_user_data_path(self.image_output_dir)
        return (self.resolved_data_dir / "outputs" / "images").resolve()

    @property
    def resolved_log_file(self) -> Path:
        return self.resolved_logs_dir / self.log_file_name

    @property
    def resolved_research_roots(self) -> tuple[Path, ...]:
        if self.research_allowed_roots:
            return tuple(path.resolve() for path in self.research_allowed_roots)
        return (self.resolved_workspace_root,)

    @property
    def resolved_system_search_roots(self) -> tuple[Path, ...]:
        roots = [self.resolved_workspace_root]
        roots.extend(path.resolve() for path in self.system_search_roots)
        return tuple(dict.fromkeys(roots))

    @property
    def resolved_system_sensitive_roots(self) -> tuple[Path, ...]:
        roots = [path.resolve() for path in self.system_sensitive_roots]
        return tuple(dict.fromkeys(roots))

    @property
    def resolved_system_blocked_paths(self) -> tuple[Path, ...]:
        roots = [path.resolve() for path in self.system_blocked_paths]
        return tuple(dict.fromkeys(roots))

    @property
    def resolved_unity_discovery_roots(self) -> tuple[Path, ...]:
        roots = [self.resolved_workspace_root]
        roots.extend(path.resolve() for path in self.unity_discovery_roots)
        return tuple(dict.fromkeys(roots))

    @property
    def resolved_unity_project_allowed_roots(self) -> tuple[Path, ...]:
        roots = [path.resolve() for path in self.unity_project_allowed_roots]
        if not roots:
            roots = list(self.resolved_unity_discovery_roots)
        return tuple(dict.fromkeys(roots))

    @property
    def resolved_unity_project_blocked_roots(self) -> tuple[Path, ...]:
        return tuple(dict.fromkeys(path.resolve() for path in self.unity_project_blocked_roots))

    @property
    def resolved_unity_allowed_installation_paths(self) -> tuple[Path, ...]:
        return tuple(dict.fromkeys(path.resolve() for path in self.unity_allowed_installation_paths))

    @property
    def resolved_unity_blocked_asset_paths(self) -> tuple[Path, ...]:
        return tuple(dict.fromkeys(path.resolve() for path in self.unity_blocked_asset_paths))

    @property
    def sqlalchemy_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        database_path = (self.resolved_data_dir / "jarvis.db").resolve()
        return f"sqlite+pysqlite:///{database_path.as_posix()}"

    def sqlalchemy_engine_options(self) -> dict[str, Any]:
        database_url = self.sqlalchemy_database_url
        if database_url.startswith("sqlite"):
            return {
                "pool_pre_ping": self.sqlite_pool_pre_ping,
                "connect_args": {
                    "check_same_thread": self.sqlite_check_same_thread,
                    "timeout": max(self.sqlite_busy_timeout_ms / 1000, 0.1),
                },
            }
        return {"pool_pre_ping": True}

    def prepare_environment(self) -> None:
        self.resolved_data_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_logs_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_image_output_dir.mkdir(parents=True, exist_ok=True)
