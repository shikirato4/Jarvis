from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from jarvis.actions.registry import ActionDefinition, ActionRegistry
from jarvis.actions.models import ActionRisk
from jarvis.actions.discovery import register_discovery_action
from jarvis.actions.router import ActionRouter
from jarvis.action_executor import ActionExecutor, TypedActionSecurityGate
from jarvis.agent_runtime import AgentController
from jarvis.agent_runtime.prompt_policy import AgenticPromptPolicy
from jarvis.attachments import (
    AttachmentService,
    AttachmentTypeRegistry,
    AudioProcessor,
    ImageProcessor,
    LocalMediaAdapters,
    MultimodalPipeline,
    ProcessorRegistry,
    RequestScopedAttachmentStorage,
    TextDocumentProcessor,
    VideoProcessor,
)
from jarvis.autonomy import (
    AutonomyService,
    MissionControlService,
    MissionExecutor,
    MissionPersistenceService,
    MissionPlanner,
    MissionReflector,
    MissionRepository,
    MissionStateManager,
    MissionVerifier,
)
from jarvis.automation.service import AutomationService
from jarvis.cognition.capabilities import install_cognitive_capabilities
from jarvis.cognition.context import RetrievedContextFormatter
from jarvis.core.metacommands import MetaCommandParser
from jarvis.core.capabilities import CapabilityRegistry
from jarvis.desktop_agent_runtime import DesktopAgentRuntimeService
from jarvis.core.models import AutoRecoveryPolicy, HealthStatus
from jarvis.core.modes import ModeManager
from jarvis.core.operations import (
    AdmissionController,
    OperationRegistry,
    OperationWatchdog,
)
from jarvis.core.process import SyncProcessRunner
from jarvis.core.resilience import (
    CircuitBreakerPolicy,
    ResilienceController,
    ResiliencePolicy,
    RetryBudgetPolicy,
    TimeoutPolicy,
)
from jarvis.core.lifecycle import RuntimeLifecycleSupervisor
from jarvis.core.resources import ResourceMonitor
from jarvis.core.retention import (
    EventRetentionPolicy,
    LogRetentionPolicy,
    ReceiptRetentionPolicy,
    RetentionManager,
    SnapshotRetentionPolicy,
)
from jarvis.core.state import RuntimeStateManager
from jarvis.core.telemetry import TelemetryRecorder
from jarvis.cognition.orchestrator import CognitiveOrchestrator
from jarvis.config import Settings
from jarvis.core.events import EventBus
from jarvis.runtime_activity import RuntimeActivityStore
from jarvis.core.modules import ModuleRegistry
from jarvis.jarvis_logging import configure_logging, shutdown_logging
from jarvis.legacy_model_config import detect_legacy_model_configuration
from jarvis.local_runtime import (
    LocalBackendRegistry,
    LocalHardwareDiagnostics,
    LocalRuntimeService,
    VllmBackendAdapter,
)
from jarvis.memory.repository import Database, MemoryRepository
from jarvis.memory.service import MemoryService
from jarvis.indexing_runtime import IndexingRepository, IndexingRuntimeService
from jarvis.integrations import WordCOMBackend
from jarvis.hud_runtime.service import HudRuntimeService
from jarvis.image_runtime import ImageGenerationService
from jarvis.file_runtime import FileNavigator
from jarvis.memory_semantic.embeddings import (
    EmbeddingProviderRegistry,
    EmbeddingRouter,
    EmbeddingService,
    LocalHashEmbeddingProvider,
    build_default_embedding_profiles,
)
from jarvis.memory_semantic.index import RepositoryVectorIndex
from jarvis.memory_semantic.ranking import BasicHeuristicReranker, NoOpReranker
from jarvis.memory_semantic.repository import SemanticMemoryRepository
from jarvis.memory_semantic.retrieval import RetrievalPipeline
from jarvis.memory_semantic.service import SemanticMemoryService
from jarvis.models_runtime import (
    LLMMode,
    ModelCatalog,
    ModelRouter,
    ModelService,
    LocalModelRuntimeManager,
    QwenLocalProvider,
    NvidiaNimProvider,
    PersistentModeStore,
    ProviderCoordinator,
    ProviderRegistry,
    build_default_model_catalog,
    build_model_role_registry,
)
from jarvis.models_runtime.adapters import configured_local_adapter
from jarvis.models_runtime.local_profiles import resolve_local_model_profile
from jarvis.neural_router import (
    HashedTextFeatureExtractor,
    LazyTrainingShadowRouter,
    NeuralRouterTrainingPipeline,
    NumpyMLPBackend,
    build_controlled_dataset,
)
from jarvis.security_runtime.secrets import NvidiaSecretManager
from jarvis.modules.voice_interface_module import VoiceInterfaceModule
from jarvis.modules.memory_module import MemoryModule
from jarvis.modules.operations_module import OperationsModule
from jarvis.modules.terminal_module import TerminalModule
from jarvis.modules.files_module import FilesModule
from jarvis.modules.research_module import ResearchModule
from jarvis.modules.interface_module import InterfaceModule
from jarvis.modules.indexing_module import IndexingModule
from jarvis.modules.science_module import ScienceModule
from jarvis.modules.calculator_module import CalculatorModule
from jarvis.modules.data_module import DataModule
from jarvis.modules.web_module import WebModule
from jarvis.modules.security_module import SecurityModule
from jarvis.modules.system_module import SystemModule
from jarvis.modules.unity_module import UnityModule
from jarvis.modules.autonomy_module import AutonomyModule
from jarvis.modules.vision_module import VisionModule
from jarvis.modules.voice_module import VoiceModule
from jarvis.modules.writing_module import WritingModule
from jarvis.modules.writer_module import WriterModule
from jarvis.modules.desktop_agent_module import DesktopAgentModule
from jarvis.modules.browser_module import BrowserModule
from jarvis.browser_runtime.service import BrowserRuntimeService
from jarvis.modules.windows_module import WindowsModule
from jarvis.terminal_runtime import TerminalRuntime
from jarvis.writing_runtime import (
    WritingAnalyzer,
    WritingContextResolver,
    WritingContinuationEngine,
    WritingEditor,
    WritingGenerator,
    WritingRepository,
    WritingRuntimeService,
    WritingStyleAnalyzer,
)
from jarvis.writing_runtime.base import WritingModelAdapter
from jarvis.web_search import WebResearchOrchestrator, build_web_search_router
from jarvis.data_analyzer import DataAnalyzer
from jarvis.routing.task_router import TaskRouter
from jarvis.services.runtime import JarvisRuntimeService
from jarvis.services.ops_runtime import OpsRuntimeService
from jarvis.research_runtime import (
    ResearchAnalyzer,
    ResearchPipeline,
    ResearchRepository,
    ResearchRetriever,
    ResearchRuntimeService,
    ResearchSynthesizer,
)
from jarvis.research_runtime.base import ModelServiceResearchAdapter
from jarvis.science_runtime import ScienceRuntimeService
from jarvis.security_runtime import SecurityRuntimeService
from jarvis.self_improvement_runtime import (
    SelfImprovementAnalyzer,
    SelfImprovementExecutor,
    SelfImprovementPatchGenerator,
    SelfImprovementSandbox,
    SelfImprovementRuntimeService,
    SelfImprovementValidator,
)
from jarvis.system_runtime import (
    ApplicationCatalogRegistry,
    ApplicationResolver,
    AssociationProviderRegistry,
    AssociationResolver,
    InMemoryApplicationCatalogProvider,
    InMemoryAssociationProvider,
    InMemoryLauncherBackend,
    InMemoryVolumeProvider,
    LauncherBackendRegistry,
    NativeApplicationCatalogProvider,
    NativeAssociationProvider,
    NativeLauncherBackend,
    NativeVolumeProvider,
    PathResolver,
    ResourceSearchService,
    SystemLauncher,
    SystemRuntimeService,
    SystemTargetResolver,
    VolumeProviderRegistry,
    VolumeTopologyService,
)
from jarvis.tools.builtin import install_builtin_tools
from jarvis.tools.web_tools import install_web_tools
from jarvis.tools.browser_tools import install_browser_tools
from jarvis.web_search.fetcher import SourceFetcher
from jarvis.unity_runtime import (
    HttpUnityBridgeBackend,
    NativeUnityInstallationProvider,
    NoOpUnityBridgeBackend,
    UnityAssetService,
    UnityBridgeRegistry,
    UnityBridgeService,
    UnityEditorSessionRegistry,
    UnityEditorOperationService,
    UnityInstallationDiscoveryService,
    UnityInstallationRegistry,
    UnityLaunchIntegrationService,
    UnityProjectDiscoveryService,
    UnityProjectResolver,
    UnityProjectService,
    UnityRuntimeService,
    UnityScriptService,
)
from jarvis.tools.registry import ToolRegistry
from jarvis.ui_automation import (
    InMemoryDesktopAutomationBackend,
    UIAutomationService,
    WindowsDesktopAutomationBackend,
)
from jarvis.ui_automation.base import CancellationRequest, WriteTextRequest
from jarvis.windows_runtime import (
    InMemoryWindowsControlBackend,
    NativeWindowsControlBackend,
    WindowsRuntimeService,
)
from jarvis.vision_runtime import (
    HeuristicVisionAnalyzer,
    InMemoryOCRProvider,
    InMemoryScreenCaptureBackend,
    MssScreenCaptureBackend,
    OCRProviderRegistry,
    ScreenCaptureBackendRegistry,
    TesseractOCRProvider,
    VisionAnalyzerRegistry,
    VisionRuntimeService,
    WindowsScreenCaptureBackend,
    WindowsUIAwarenessBackend,
)
from jarvis.voice_runtime import VoiceRuntimeService
from jarvis.voice_runtime.backends import (
    AudioInputRegistry,
    AudioOutputRegistry,
    FasterWhisperSTTProvider,
    InMemoryAudioInputBackend,
    InMemoryAudioOutputBackend,
    InMemorySTTProvider,
    InMemoryTTSProvider,
    Pyttsx3AudioOutputBackend,
    Pyttsx3TTSProvider,
    SoundDeviceAudioInputBackend,
    STTProviderRegistry,
    TTSProviderRegistry,
    WavFileAudioInputBackend,
    WinsoundAudioOutputBackend,
)
from jarvis.voice_runtime.backend_edge_tts import EdgeTTSProvider
from jarvis.voice_runtime.backend_elevenlabs import ElevenLabsTTSProvider
from jarvis.voice_runtime.gemini_live import (
    GeminiLiveConversationService,
    build_live_agent_delegation_bridge,
)
from jarvis.face_guard.service import FaceGuardService
from jarvis.face_guard.opencv_backend import OpenCVCamera, OpenCVFaceEngine
from jarvis.voice_runtime.backend_openvoice import OpenVoiceProvider
from jarvis.voice_runtime.backend_rvc import RVCProvider
from jarvis.voice_runtime.coqui_tts import CoquiXTTSProvider
from jarvis.voice_runtime.stt import STTService
from jarvis.voice_runtime.tts import TTSService
from jarvis.voice_runtime.voice_clone_manager import VoiceCloneManager
from jarvis.skills_runtime import SkillRegistry, SkillService, register_skill_actions
from jarvis.mcp_runtime import McpClientManager, load_mcp_config_file
from jarvis.plugins_runtime import PluginHookBus, PluginManager
from jarvis.agent_runtime.delegation import SubagentDelegator, register_delegation_actions
from jarvis.hud_runtime.overlay import OverlayHub, register_overlay_actions
from jarvis.gateway_runtime import GatewayService
from jarvis.memory.second_brain import SecondBrainService
from jarvis.ops.traces import TraceRecorder
from jarvis.security_runtime.sandbox import SandboxPolicy, SandboxRunner


@dataclass
class JarvisApplication:
    settings: Settings
    database: Database
    event_bus: EventBus
    runtime_activity_store: RuntimeActivityStore
    mode_manager: ModeManager
    state_manager: RuntimeStateManager
    capability_registry: CapabilityRegistry
    skills_service: SkillService
    mcp_manager: McpClientManager
    plugin_manager: PluginManager
    subagent_delegator: SubagentDelegator
    overlay_hub: OverlayHub
    gateway_service: GatewayService
    second_brain_service: SecondBrainService
    trace_recorder: TraceRecorder
    sandbox_runner: SandboxRunner
    gemini_live_service: GeminiLiveConversationService | None
    action_registry: ActionRegistry
    action_router: ActionRouter
    action_executor: ActionExecutor
    agent_controller: AgentController
    neural_router_shadow: LazyTrainingShadowRouter | None
    tool_registry: ToolRegistry
    terminal_runtime: TerminalRuntime
    file_navigator: FileNavigator
    provider_registry: ProviderRegistry
    model_catalog: ModelCatalog
    model_router: ModelRouter
    model_service: ModelService
    nvidia_secret_manager: NvidiaSecretManager
    attachment_service: AttachmentService
    multimodal_pipeline: MultimodalPipeline
    local_hardware_diagnostics: LocalHardwareDiagnostics
    local_runtime_service: LocalRuntimeService
    local_model_runtime_manager: LocalModelRuntimeManager
    embedding_provider_registry: EmbeddingProviderRegistry
    embedding_router: EmbeddingRouter
    embedding_service: EmbeddingService
    ui_automation_service: UIAutomationService
    windows_runtime_service: WindowsRuntimeService
    vision_runtime_service: VisionRuntimeService
    voice_runtime_service: VoiceRuntimeService
    system_runtime_service: SystemRuntimeService
    unity_runtime_service: UnityRuntimeService
    autonomy_service_runtime: AutonomyService
    research_runtime_service: ResearchRuntimeService
    web_research_orchestrator: WebResearchOrchestrator
    science_runtime_service: ScienceRuntimeService
    security_runtime_service: SecurityRuntimeService
    self_improvement_runtime_service: SelfImprovementRuntimeService
    writing_runtime_service: WritingRuntimeService
    desktop_agent_runtime_service: DesktopAgentRuntimeService
    image_runtime_service: ImageGenerationService
    meta_command_parser: MetaCommandParser
    task_router: TaskRouter
    memory_service: MemoryService
    semantic_memory_service: SemanticMemoryService
    indexing_runtime_service: IndexingRuntimeService
    hud_runtime_service: HudRuntimeService
    mission_persistence_service: MissionPersistenceService
    module_registry: ModuleRegistry
    automation_service: AutomationService
    orchestrator: CognitiveOrchestrator
    runtime_service: JarvisRuntimeService
    ops_runtime_service: OpsRuntimeService
    lifecycle_supervisor: RuntimeLifecycleSupervisor
    logger: logging.Logger
    browser_runtime_service: BrowserRuntimeService | None = None
    started: bool = False

    def _startup_service_details(
        self, name: str, details: dict[str, object] | None = None
    ) -> dict[str, object]:
        payload = {"startup_ready": True}
        if details:
            payload.update(details)
        return payload

    def start(self) -> None:
        if self.started:
            return
        stage_started = time.perf_counter()
        startup_timings: dict[str, float] = {}
        self.settings.prepare_environment()
        self.state_manager.update_service("jarvis.app", HealthStatus.STARTING)
        startup_timings["prepare_environment_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.memory_service.create_schema()
        self.state_manager.update_service("memory", HealthStatus.READY)
        startup_timings["memory_schema_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.semantic_memory_service.create_schema()
        self.state_manager.update_service("semantic_memory", HealthStatus.READY)
        startup_timings["semantic_memory_schema_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.indexing_runtime_service.create_schema()
        self.state_manager.update_service(
            "indexing_runtime",
            HealthStatus.READY,
            self._startup_service_details("indexing_runtime"),
        )
        startup_timings["indexing_schema_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.mission_persistence_service.create_schema()
        self.mission_persistence_service.hydrate_state(
            self.autonomy_service_runtime._state
        )  # noqa: SLF001
        startup_timings["mission_persistence_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.lifecycle_supervisor.start_service("system_runtime")
        self.state_manager.update_service(
            "ui_automation",
            HealthStatus.READY,
            self._startup_service_details("ui_automation"),
        )
        self.state_manager.update_service(
            "vision_runtime",
            HealthStatus.READY,
            self._startup_service_details("vision_runtime"),
        )
        self.state_manager.update_service(
            "voice_runtime",
            HealthStatus.READY,
            self._startup_service_details("voice_runtime"),
        )
        self.state_manager.update_service(
            "system_runtime",
            HealthStatus.READY,
            self._startup_service_details("system_runtime"),
        )
        startup_timings["system_runtime_start_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.lifecycle_supervisor.start_service("unity_runtime")
        self.state_manager.update_service(
            "unity_runtime",
            HealthStatus.READY,
            self._startup_service_details("unity_runtime"),
        )
        self.state_manager.update_service(
            "autonomy", HealthStatus.READY, self._startup_service_details("autonomy")
        )
        startup_timings["unity_autonomy_start_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.research_runtime_service.start()
        self.state_manager.update_service(
            "research_runtime",
            HealthStatus.READY,
            self._startup_service_details("research_runtime"),
        )
        self.science_runtime_service.start()
        self.state_manager.update_service(
            "science_runtime",
            HealthStatus.READY,
            self._startup_service_details("science_runtime"),
        )
        self.security_runtime_service.start()
        self.state_manager.update_service(
            "security_runtime",
            HealthStatus.READY,
            self._startup_service_details("security_runtime"),
        )
        self.self_improvement_runtime_service.start()
        self.state_manager.update_service(
            "self_improvement_runtime",
            HealthStatus.READY,
            self._startup_service_details("self_improvement_runtime"),
        )
        self.writing_runtime_service.start()
        self.state_manager.update_service(
            "writing_runtime",
            HealthStatus.READY,
            self._startup_service_details("writing_runtime"),
        )
        self.image_runtime_service.start()
        self.state_manager.update_service(
            "image_runtime",
            HealthStatus.READY,
            self._startup_service_details(
                "image_runtime", self.image_runtime_service.status()
            ),
        )
        self.desktop_agent_runtime_service.start()
        self.state_manager.update_service(
            "desktop_agent_runtime",
            HealthStatus.READY,
            self._startup_service_details("desktop_agent_runtime"),
        )
        self.indexing_runtime_service.start()
        self.state_manager.update_service(
            "indexing_runtime",
            HealthStatus.READY,
            self._startup_service_details("indexing_runtime"),
        )
        self.hud_runtime_service.start()
        self.state_manager.update_service(
            "hud_runtime",
            HealthStatus.READY,
            self._startup_service_details("hud_runtime"),
        )
        startup_timings["secondary_runtime_start_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.module_registry.start_all()
        self.state_manager.update_service(
            "modules",
            HealthStatus.READY,
            {"count": len(self.module_registry.descriptors)},
        )
        startup_timings["module_start_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        stage_started = time.perf_counter()
        self.state_manager.update_service(
            "providers",
            HealthStatus.READY,
            {
                "providers": [
                    provider.provider_name
                    for provider in self.provider_registry.list_providers()
                ]
            },
        )
        self.state_manager.update_service(
            "models",
            HealthStatus.READY,
            {
                "profiles": [
                    profile["logical_name"]
                    for profile in self.model_service.list_models()
                ]
            },
        )
        self.state_manager.update_service(
            "embedding_providers",
            HealthStatus.READY,
            {
                "providers": [
                    provider.provider_name
                    for provider in self.embedding_provider_registry.list_providers()
                ]
            },
        )
        self.state_manager.update_service(
            "semantic_embeddings",
            HealthStatus.READY,
            {
                "profiles": [
                    profile["logical_name"]
                    for profile in self.embedding_service.list_models()
                ]
            },
        )
        self.lifecycle_supervisor.start_service("automation")
        self.state_manager.update_service("automation", HealthStatus.READY)
        self.state_manager.update_service("task_router", HealthStatus.READY)
        self.lifecycle_supervisor.start_service("runtime")
        self.lifecycle_supervisor.start_service("ops_runtime")
        self.state_manager.update_service(
            "runtime", HealthStatus.READY, self.runtime_service.health().details
        )
        self.state_manager.update_service(
            "ops_runtime",
            HealthStatus.READY,
            self._startup_service_details("ops_runtime"),
        )
        startup_timings["runtime_ops_start_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        self.started = True
        startup_timings["total_startup_ms"] = sum(startup_timings.values())
        self.state_manager.update_service(
            "jarvis.app", HealthStatus.READY, {"startup_timings_ms": startup_timings}
        )
        self.logger.info(
            "jarvis_started",
            extra={
                "modules": [item.name for item in self.module_registry.descriptors],
                "startup_timings_ms": startup_timings,
            },
        )

    def stop(self) -> None:
        if not self.started:
            self.terminal_runtime.shutdown()
            if self.settings.local_runtime_stop_on_shutdown:
                self.local_model_runtime_manager.stop()
            self.database.close()
            return
        self.state_manager.update_service("jarvis.app", HealthStatus.STOPPED)
        self.lifecycle_supervisor.stop_service("ops_runtime")
        self.lifecycle_supervisor.stop_service("runtime")
        self.lifecycle_supervisor.stop_service("automation")
        self.lifecycle_supervisor.stop_service("system_runtime")
        self.lifecycle_supervisor.stop_service("unity_runtime")
        self.state_manager.update_service("automation", HealthStatus.STOPPED)
        self.module_registry.stop_all()
        self.state_manager.update_service(
            "modules",
            HealthStatus.STOPPED,
            {"count": len(self.module_registry.descriptors)},
        )
        self.state_manager.update_service("providers", HealthStatus.STOPPED)
        self.state_manager.update_service("models", HealthStatus.STOPPED)
        self.state_manager.update_service("embedding_providers", HealthStatus.STOPPED)
        self.state_manager.update_service("semantic_embeddings", HealthStatus.STOPPED)
        self.state_manager.update_service("task_router", HealthStatus.STOPPED)
        self.state_manager.update_service("runtime", HealthStatus.STOPPED)
        self.state_manager.update_service("ops_runtime", HealthStatus.STOPPED)
        self.state_manager.update_service("semantic_memory", HealthStatus.STOPPED)
        self.state_manager.update_service("ui_automation", HealthStatus.STOPPED)
        self.state_manager.update_service("vision_runtime", HealthStatus.STOPPED)
        self.voice_runtime_service.stop()
        self.state_manager.update_service("voice_runtime", HealthStatus.STOPPED)
        self.state_manager.update_service("system_runtime", HealthStatus.STOPPED)
        self.state_manager.update_service("unity_runtime", HealthStatus.STOPPED)
        self.state_manager.update_service("autonomy", HealthStatus.STOPPED)
        self.research_runtime_service.stop()
        self.state_manager.update_service("research_runtime", HealthStatus.STOPPED)
        self.science_runtime_service.stop()
        self.state_manager.update_service("science_runtime", HealthStatus.STOPPED)
        self.security_runtime_service.stop()
        self.state_manager.update_service("security_runtime", HealthStatus.STOPPED)
        self.self_improvement_runtime_service.stop()
        self.state_manager.update_service(
            "self_improvement_runtime", HealthStatus.STOPPED
        )
        self.writing_runtime_service.stop()
        self.state_manager.update_service("writing_runtime", HealthStatus.STOPPED)
        self.image_runtime_service.stop()
        self.state_manager.update_service("image_runtime", HealthStatus.STOPPED)
        if self.settings.local_runtime_stop_on_shutdown:
            self.local_model_runtime_manager.stop()
        self.desktop_agent_runtime_service.stop()
        self.state_manager.update_service("desktop_agent_runtime", HealthStatus.STOPPED)
        self.indexing_runtime_service.stop()
        self.state_manager.update_service("indexing_runtime", HealthStatus.STOPPED)
        self.hud_runtime_service.stop()
        self.state_manager.update_service("hud_runtime", HealthStatus.STOPPED)
        self.state_manager.update_service("memory", HealthStatus.STOPPED)
        self.started = False
        self.logger.info("jarvis_stopped")
        self.database.close()
        shutdown_logging()

    def describe(self) -> dict[str, object]:
        runtime_description = self.runtime_service.describe()
        return {
            "app_name": self.settings.app_name,
            "environment": self.settings.environment,
            "mode": runtime_description["mode"],
            "services": runtime_description["services"],
            "modules": [
                {"name": item.name, "description": item.description}
                for item in self.module_registry.descriptors
            ],
            "actions": [
                {
                    "name": definition.name,
                    "description": definition.description,
                    "tags": list(definition.tags),
                }
                for definition in self.action_registry.list_actions()
            ],
            "tools": [
                {
                    "name": definition.name,
                    "description": definition.description,
                    "tags": list(definition.tags),
                }
                for definition in self.tool_registry.list_tools()
            ],
            "capabilities": [
                capability.descriptor.model_dump(mode="json")
                for capability in self.capability_registry.list_capabilities()
            ],
            "providers": [
                health.model_dump(mode="json") for health in self.model_service.health()
            ],
            "models": self.model_service.list_models(),
            "embedding_providers": [
                health.model_dump(mode="json")
                for health in self.embedding_service.health()
            ],
            "embedding_models": self.embedding_service.list_models(),
            "semantic_memory": self.semantic_memory_service.status(),
            "indexing_runtime": self.indexing_runtime_service.status(),
            "hud_runtime": self.hud_runtime_service.status(),
            "ui_automation": self.ui_automation_service.health(),
            "vision_runtime": self.vision_runtime_service.status(),
            "voice_runtime": self.voice_runtime_service.status(),
            "system_runtime": self.system_runtime_service.status(),
            "unity_runtime": self.unity_runtime_service.status(),
            "autonomy": self.autonomy_service_runtime.status(),
            "research_runtime": self.research_runtime_service.status(),
            "self_improvement_runtime": self.self_improvement_runtime_service.status(),
            "writing_runtime": self.writing_runtime_service.status(),
            "desktop_agent_runtime": self.desktop_agent_runtime_service.status(),
            "ops_runtime": self.ops_runtime_service.status(),
            "activity_count": self.memory_service.count_activity(),
        }


def _build_vision_stack(
    settings,
    mode_manager,
    ui_backend,
    event_bus,
    logger,
    operation_registry,
    resilience,
    application_registry,
) -> tuple[UIAutomationService, VisionRuntimeService]:
    """Wire UI automation and the vision pipeline (capture, OCR, analyzers)."""
    ui_automation_service = UIAutomationService(
        settings,
        mode_manager,
        ui_backend,
        event_bus,
        logger=logger,
        operation_registry=operation_registry,
        application_registry=application_registry,
    )
    capture_registry = ScreenCaptureBackendRegistry()
    capture_registry.register(InMemoryScreenCaptureBackend(ui_backend))
    if settings.ui_backend_kind != "in_memory":
        capture_registry.register(MssScreenCaptureBackend(ui_backend))
        capture_registry.register(WindowsScreenCaptureBackend(ui_backend))
    ocr_registry = OCRProviderRegistry()
    ocr_registry.register(InMemoryOCRProvider())
    ocr_registry.register(TesseractOCRProvider())
    analyzer_registry = VisionAnalyzerRegistry()
    analyzer_registry.register(HeuristicVisionAnalyzer())
    analyzer_registry.register(WindowsUIAwarenessBackend(ui_backend))
    vision_runtime_service = VisionRuntimeService(
        settings,
        mode_manager,
        event_bus,
        capture_registry,
        ocr_registry,
        analyzer_registry,
        ui_metadata_adapter=ui_backend,
        logger=logger,
        resilience_controller=resilience,
        operation_registry=operation_registry,
    )
    return ui_automation_service, vision_runtime_service


def _build_voice_runtime(
    settings,
    mode_manager,
    event_bus,
    operation_registry,
    resilience,
    logger,
    ui_automation_service,
) -> VoiceRuntimeService:
    """Wire the voice stack: audio I/O, STT, TTS, cloning and dictation."""
    audio_input_registry = AudioInputRegistry()
    audio_input_registry.register(WavFileAudioInputBackend())
    audio_input_registry.register(InMemoryAudioInputBackend())
    if (
        settings.voice_audio_input_backend_default == "sounddevice"
        or settings.voice_input_enabled
    ):
        audio_input_registry.register(SoundDeviceAudioInputBackend())
    audio_output_registry = AudioOutputRegistry()
    audio_output_registry.register(InMemoryAudioOutputBackend())
    audio_output_registry.register(WinsoundAudioOutputBackend())
    if (
        settings.voice_audio_output_backend_default == "pyttsx3"
        or settings.voice_tts_provider_default == "pyttsx3"
        or "pyttsx3" in settings.voice_tts_provider_fallback_order
    ):
        audio_output_registry.register(Pyttsx3AudioOutputBackend())
    stt_registry = STTProviderRegistry()
    stt_registry.register(InMemorySTTProvider())
    if (
        settings.voice_stt_provider_default == "faster_whisper"
        or "faster_whisper" in settings.voice_stt_provider_fallback_order
        or settings.voice_input_provider_default == "faster_whisper"
    ):
        stt_registry.register(FasterWhisperSTTProvider())
    tts_registry = TTSProviderRegistry()
    tts_registry.register(InMemoryTTSProvider())
    tts_registry.register(
        CoquiXTTSProvider(
            model_name=settings.voice_coqui_model_name,
            language=settings.voice_default_language,
            speaker_wav=settings.resolved_voice_clone_sample_path
            or settings.resolved_voice_coqui_speaker_wav,
            speaker=settings.voice_coqui_speaker_name,
            device_preference=settings.voice_coqui_device_preference,
            tos_agreed=settings.voice_coqui_tos_agreed,
            logger=logger,
        )
    )
    if settings.voice_clone_openvoice_enabled:
        tts_registry.register(OpenVoiceProvider())
    if settings.voice_clone_rvc_enabled:
        tts_registry.register(RVCProvider())
    if (
        settings.voice_tts_provider_default == "pyttsx3"
        or "pyttsx3" in settings.voice_tts_provider_fallback_order
    ):
        tts_registry.register(Pyttsx3TTSProvider())
    if settings.elevenlabs_api_key is not None and settings.elevenlabs_voice_id.strip():
        tts_registry.register(ElevenLabsTTSProvider(settings))
    if settings.voice_edge_tts_enabled:
        tts_registry.register(EdgeTTSProvider(settings))
    stt_service = STTService(
        settings,
        mode_manager,
        stt_registry,
        event_bus,
        logger=logger,
        resilience_controller=resilience,
    )
    tts_service = TTSService(
        settings,
        mode_manager,
        tts_registry,
        event_bus,
        logger=logger,
        resilience_controller=resilience,
    )
    voice_clone_manager = VoiceCloneManager(settings, logger=logger)
    voice_runtime_service = VoiceRuntimeService(
        settings,
        mode_manager,
        event_bus,
        audio_input_registry,
        audio_output_registry,
        stt_service,
        tts_service,
        logger=logger,
        operation_registry=operation_registry,
        voice_clone_manager=voice_clone_manager,
        dictate_callback=lambda text, correlation_id, options: (
            ui_automation_service.write_text(
                WriteTextRequest.model_validate(
                    {
                        "text": text,
                        "mode": options.get("ui_mode") or "copilot",
                        "target_window": options.get("target_window"),
                        "typing_interval_ms": 0,
                        "pause_between_blocks_ms": 0,
                        "approved": True,
                    }
                ),
                correlation_id=correlation_id,
            )
        ),
        cancel_callback=lambda correlation_id: ui_automation_service.cancel(
            CancellationRequest(correlation_id=correlation_id)
        ),
    )
    voice_runtime_service.set_voice_enabled(settings.voice_enabled)
    voice_runtime_service.set_voice_muted(settings.voice_start_muted)
    return voice_runtime_service


def _build_system_runtime(
    settings,
    event_bus,
    logger,
    operation_registry,
    application_registry,
) -> SystemRuntimeService:
    """Wire the Windows/system runtime: volume, resources, launch and targets."""
    volume_registry = VolumeProviderRegistry()
    association_registry = AssociationProviderRegistry()
    launcher_registry = LauncherBackendRegistry()
    if settings.system_backend_kind == "in_memory":
        volume_registry.register(InMemoryVolumeProvider())
        association_registry.register(InMemoryAssociationProvider())
        launcher_registry.register(InMemoryLauncherBackend())
        launcher_backend_name = "in_memory_launcher"
    else:
        volume_registry.register(
            NativeVolumeProvider(
                settings.resolved_workspace_root, settings.system_known_locations
            )
        )
        association_registry.register(NativeAssociationProvider())
        launcher_registry.register(NativeLauncherBackend())
        launcher_backend_name = "native_launcher"
    volume_topology = VolumeTopologyService(volume_registry, settings, logger=logger)
    resource_search = ResourceSearchService(
        settings, volume_topology, application_registry, logger=logger
    )
    application_resolver = ApplicationResolver(application_registry, logger=logger)
    path_resolver = PathResolver()
    association_resolver = AssociationResolver(association_registry, logger=logger)
    system_launcher = SystemLauncher(
        launcher_registry, backend_name=launcher_backend_name, logger=logger
    )
    system_target_resolver = SystemTargetResolver(
        application_resolver,
        path_resolver,
        resource_search,
        association_resolver,
        logger=logger,
    )
    return SystemRuntimeService(
        settings,
        event_bus,
        volume_topology,
        resource_search,
        system_target_resolver,
        system_launcher,
        logger=logger,
        operation_registry=operation_registry,
    )


def _build_unity_runtime(
    settings,
    event_bus,
    logger,
    operation_registry,
    resilience,
    system_runtime_service,
) -> UnityRuntimeService:
    """Wire the Unity editor integration: discovery, projects, bridge, launch."""
    unity_installation_registry = UnityInstallationRegistry()
    unity_installation_registry.register(
        NativeUnityInstallationProvider(
            known_locations=settings.unity_known_locations,
            fallback_paths=settings.unity_editor_fallback_paths,
        )
    )
    unity_installation_discovery = UnityInstallationDiscoveryService(
        unity_installation_registry, settings, logger=logger
    )
    unity_bridge_registry = UnityBridgeRegistry()
    unity_bridge_registry.register(NoOpUnityBridgeBackend())
    unity_bridge_registry.register(
        HttpUnityBridgeBackend(
            settings, logger=logger, resilience_controller=resilience
        )
    )
    unity_session_registry = UnityEditorSessionRegistry()
    unity_project_discovery = UnityProjectDiscoveryService(settings, logger=logger)
    unity_project_service = UnityProjectService(logger=logger)
    unity_project_resolver = UnityProjectResolver(
        unity_project_discovery, unity_project_service, logger=logger
    )
    unity_asset_service = UnityAssetService(logger=logger)
    unity_script_service = UnityScriptService(settings, logger=logger)
    unity_editor_ops = UnityEditorOperationService(logger=logger)
    unity_launch_service = UnityLaunchIntegrationService(
        settings, system_runtime_service, logger=logger
    )
    unity_bridge_service = UnityBridgeService(
        unity_bridge_registry,
        backend_name=settings.unity_bridge_backend_default,
        session_registry=unity_session_registry,
        logger=logger,
    )
    return UnityRuntimeService(
        settings,
        event_bus,
        unity_installation_discovery,
        unity_project_discovery,
        unity_project_resolver,
        unity_project_service,
        unity_asset_service,
        unity_script_service,
        unity_editor_ops,
        unity_bridge_service,
        unity_launch_service,
        unity_session_registry,
        logger=logger,
        operation_registry=operation_registry,
    )


def _register_state_services(state_manager) -> None:
    """Announce every long-lived service to the shared state registry."""
    for service_name in (
        "jarvis.app",
        "memory",
        "modules",
        "providers",
        "models",
        "embedding_providers",
        "semantic_embeddings",
        "automation",
        "task_router",
        "runtime",
        "ops_runtime",
        "semantic_memory",
        "indexing_runtime",
        "hud_runtime",
        "ui_automation",
        "vision_runtime",
        "voice_runtime",
        "system_runtime",
        "unity_runtime",
        "autonomy",
        "research_runtime",
        "science_runtime",
        "security_runtime",
        "self_improvement_runtime",
        "writing_runtime",
        "image_runtime",
        "desktop_agent_runtime",
        "skills",
    ):
        state_manager.register_service(service_name)


def _build_multimodal_pipeline(
    settings,
    vision_runtime_service,
    voice_runtime_service,
    attachment_service,
) -> MultimodalPipeline:
    """Wire attachment processing (text, image, audio, video) into one pipeline."""
    processor_registry = ProcessorRegistry()
    local_media_adapters = LocalMediaAdapters(
        vision_service=vision_runtime_service,
        voice_service=voice_runtime_service,
        temp_root=settings.resolved_data_dir / "multimodal_work",
        timeout_seconds=settings.attachment_processing_timeout_seconds,
        max_video_frames=settings.attachment_video_max_frames,
    )
    processor_registry.register(
        TextDocumentProcessor(context_char_budget=settings.semantic_context_char_budget)
    )
    processor_registry.register(ImageProcessor(ocr=local_media_adapters.ocr))
    processor_registry.register(
        AudioProcessor(transcriber=local_media_adapters.transcribe)
    )
    processor_registry.register(
        VideoProcessor(analyzer=local_media_adapters.analyze_video)
    )
    return MultimodalPipeline(attachment_service, processor_registry)


def _build_skills_service(settings, logger) -> SkillService:
    """Load domain skills from disk; an absent directory yields an empty catalog."""
    catalog = SkillRegistry().load_directory(settings.resolved_skills_dir)
    for warning in catalog.warnings:
        logger.warning("skill_load_warning", extra={"warning": warning})
    logger.info(
        "skills_loaded",
        extra={
            "directory": str(settings.resolved_skills_dir),
            "loaded": len(catalog.skills),
            "warnings": len(catalog.warnings),
        },
    )
    return SkillService(catalog)


def _build_autonomy_stack(
    settings,
    mode_manager,
    event_bus,
    logger,
    operation_registry,
    mission_repository,
    model_service,
    semantic_memory_service,
    ui_automation_service,
    voice_runtime_service,
    vision_runtime_service,
):
    """Wire the autonomy loop: planner, executor, verifier, reflector, control."""
    autonomy_state_manager = MissionStateManager()
    mission_persistence = MissionPersistenceService(mission_repository, logger=logger)
    autonomy_planner = MissionPlanner(model_service, settings, logger=logger)
    autonomy_executor = MissionExecutor(
        runtime_service=None,
        semantic_memory=semantic_memory_service,
        ui_automation=ui_automation_service,
        voice_runtime=voice_runtime_service,
        vision_runtime=vision_runtime_service,
        model_service=model_service,
        logger=logger,
        operation_registry=operation_registry,
    )
    autonomy_verifier = MissionVerifier(
        vision_runtime=vision_runtime_service,
        ui_automation=ui_automation_service,
        logger=logger,
    )
    autonomy_reflector = MissionReflector(logger=logger)
    autonomy_control = MissionControlService(
        mission_persistence, autonomy_state_manager, logger=logger
    )
    autonomy_service_runtime = AutonomyService(
        settings,
        mode_manager,
        event_bus,
        autonomy_planner,
        autonomy_executor,
        autonomy_verifier,
        autonomy_reflector,
        autonomy_state_manager,
        autonomy_control,
        mission_persistence,
        logger=logger,
        operation_registry=operation_registry,
    )
    return mission_persistence, autonomy_executor, autonomy_service_runtime


def _build_knowledge_stack(
    settings,
    event_bus,
    logger,
    operation_registry,
    model_service,
    semantic_memory_service,
    memory_service,
    vision_runtime_service,
    system_runtime_service,
    ui_automation_service,
    web_search_provider,
    web_research_orchestrator,
    research_repository,
    writing_repository,
    autonomy_service_runtime,
):
    """Wire research, science, security, self-improvement and writing runtimes."""
    research_repository.create_schema()
    research_model_adapter = ModelServiceResearchAdapter(model_service)
    research_retriever = ResearchRetriever(
        settings,
        semantic_memory_service,
        memory_service,
        vision_runtime_service,
        system_runtime_service,
        web_provider=web_search_provider,
        web_research=web_research_orchestrator,
        logger=logger,
    )
    research_analyzer = ResearchAnalyzer(research_model_adapter)
    research_synthesizer = ResearchSynthesizer(research_model_adapter)
    research_pipeline = ResearchPipeline(
        retriever=research_retriever,
        analyzer=research_analyzer,
        synthesizer=research_synthesizer,
        semantic_memory=semantic_memory_service,
        logger=logger,
    )
    research_runtime_service = ResearchRuntimeService(
        settings,
        event_bus,
        research_repository,
        research_pipeline,
        autonomy_service=autonomy_service_runtime,
        logger=logger,
        operation_registry=operation_registry,
    )
    science_runtime_service = ScienceRuntimeService(settings, logger=logger)
    security_runtime_service = SecurityRuntimeService(settings, logger=logger)
    writing_repository.create_schema()
    writing_model_adapter = WritingModelAdapter(model_service)
    self_improvement_analyzer = SelfImprovementAnalyzer(
        ops_runtime=None,
        research_runtime=research_runtime_service,
        log_file=settings.resolved_log_file,
        logger=logger,
    )
    self_improvement_patch_generator = SelfImprovementPatchGenerator(
        model_adapter=writing_model_adapter, logger=logger
    )
    self_improvement_sandbox = SelfImprovementSandbox(
        data_dir=settings.resolved_data_dir, logger=logger
    )
    self_improvement_validator = SelfImprovementValidator(logger=logger)
    self_improvement_executor = SelfImprovementExecutor(logger=logger)
    self_improvement_runtime_service = SelfImprovementRuntimeService(
        settings=settings,
        analyzer=self_improvement_analyzer,
        patch_generator=self_improvement_patch_generator,
        sandbox=self_improvement_sandbox,
        validator=self_improvement_validator,
        executor=self_improvement_executor,
        logger=logger,
        operation_registry=operation_registry,
    )
    word_backend = (
        None
        if settings.ui_backend_kind == "in_memory"
        else WordCOMBackend(logger=logger)
    )
    writing_context_resolver = WritingContextResolver(
        semantic_memory_service,
        vision_runtime_service,
        ui_automation_service,
        word_backend=word_backend,
        logger=logger,
    )
    writing_style_analyzer = WritingStyleAnalyzer(writing_model_adapter)
    writing_analyzer = WritingAnalyzer()
    writing_generator = WritingGenerator(writing_model_adapter, settings)
    writing_continuation = WritingContinuationEngine(writing_generator)
    writing_editor = WritingEditor(
        ui_automation_service, settings, word_backend=word_backend, logger=logger
    )
    writing_runtime_service = WritingRuntimeService(
        settings,
        event_bus,
        writing_repository,
        writing_context_resolver,
        writing_style_analyzer,
        writing_analyzer,
        writing_continuation,
        writing_editor,
        semantic_memory_service,
        ui_automation_service,
        autonomy_service=autonomy_service_runtime,
        logger=logger,
        operation_registry=operation_registry,
    )
    return (
        research_runtime_service,
        science_runtime_service,
        security_runtime_service,
        self_improvement_analyzer,
        self_improvement_runtime_service,
        writing_runtime_service,
    )


def build_application(settings: Settings | None = None) -> JarvisApplication:
    settings = settings or Settings()
    # Web search belongs to the shared action layer, not to a local or remote
    # model provider. Reuse one provider for research and the agent tool loop.
    web_search_provider = build_web_search_router(settings)
    settings.prepare_environment()
    configure_logging(
        settings.log_level,
        settings.json_logs,
        log_file=settings.resolved_log_file,
        max_bytes=settings.log_file_max_bytes,
        backup_count=settings.log_file_backup_count,
    )
    logger = logging.getLogger("jarvis.app")
    web_research_orchestrator = WebResearchOrchestrator(
        web_search_provider,
        settings,
        logger=logger,
    )
    detect_legacy_model_configuration()
    database = Database(
        settings.sqlalchemy_database_url, settings.sqlalchemy_engine_options()
    )
    repository = MemoryRepository(database)
    semantic_repository = SemanticMemoryRepository(database)
    indexing_repository = IndexingRepository(database)
    mission_repository = MissionRepository(database)
    research_repository = ResearchRepository(database)
    writing_repository = WritingRepository(database)
    memory_service = MemoryService(repository)
    event_bus = EventBus(history_limit=settings.ops_event_history_limit)
    runtime_activity_store = RuntimeActivityStore(event_bus)
    mode_manager = ModeManager(settings.default_mode)
    state_manager = RuntimeStateManager(
        settings.app_name,
        settings.environment,
        mode_manager,
        history_limit=settings.state_history_limit,
    )
    state_manager.bind(event_bus)
    telemetry = TelemetryRecorder(history_limit=settings.state_history_limit)
    admission = AdmissionController(
        default_limit=settings.ops_default_max_concurrent_operations,
        queue_limit=settings.ops_default_queue_limit,
        policies={
            "autonomy": {
                "max_concurrent": settings.autonomy_max_concurrent_missions,
                "queue_limit": settings.autonomy_max_concurrent_missions,
                "overflow_policy": "reject",
            },
            "research_runtime": {
                "max_concurrent": settings.research_max_concurrent_tasks,
                "queue_limit": settings.research_max_concurrent_tasks,
                "overflow_policy": "defer",
            },
            "indexing_runtime": {
                "max_concurrent": settings.indexing_max_concurrent_runs,
                "queue_limit": settings.indexing_max_concurrent_runs,
                "overflow_policy": "reject",
            },
            "ui_automation": {
                "max_concurrent": 1,
                "queue_limit": 1,
                "overflow_policy": "reject",
            },
            "voice_runtime": {
                "max_concurrent": 2,
                "queue_limit": 2,
                "overflow_policy": "reject",
            },
            "vision_runtime": {
                "max_concurrent": 3,
                "queue_limit": 4,
                "overflow_policy": "reject",
            },
            "system_runtime": {
                "max_concurrent": 4,
                "queue_limit": 6,
                "overflow_policy": "reject",
            },
            "unity_runtime": {
                "max_concurrent": 2,
                "queue_limit": 2,
                "overflow_policy": "reject",
            },
            "writing_runtime": {
                "max_concurrent": 3,
                "queue_limit": 4,
                "overflow_policy": "defer",
            },
        },
    )
    operation_registry = OperationRegistry(
        event_bus=event_bus,
        admission_controller=admission,
        history_limit=settings.ops_operation_history_limit,
    )
    resilience = ResilienceController(
        telemetry,
        default_policy=ResiliencePolicy(
            circuit_breaker=CircuitBreakerPolicy(
                failure_threshold=settings.ops_breaker_failure_threshold,
                recovery_timeout_seconds=settings.ops_breaker_recovery_timeout_seconds,
            ),
            retry_budget=RetryBudgetPolicy(
                max_attempts=settings.ops_retry_max_attempts,
                max_retries_per_window=settings.ops_retry_budget_max_retries,
                window_seconds=settings.ops_retry_budget_window_seconds,
                base_backoff_seconds=settings.ops_retry_base_backoff_seconds,
                max_backoff_seconds=settings.ops_retry_max_backoff_seconds,
            ),
            timeout=TimeoutPolicy(
                timeout_ms=settings.ops_default_timeout_ms,
                health_timeout_ms=settings.ops_health_timeout_ms,
                recovery_timeout_ms=settings.ops_recovery_timeout_ms,
                shutdown_timeout_ms=settings.ops_shutdown_timeout_ms,
            ),
            slow_operation_threshold_ms=settings.ops_slow_operation_threshold_ms,
        ),
        event_bus=event_bus,
    )
    lifecycle_supervisor = RuntimeLifecycleSupervisor(telemetry, event_bus=event_bus)
    resource_monitor = ResourceMonitor(
        workspace_root=settings.resolved_workspace_root,
        data_dir=settings.resolved_data_dir,
        history_limit=settings.ops_operation_history_limit,
        poll_interval_seconds=settings.ops_resource_poll_interval_seconds,
        event_bus=event_bus,
    )
    capability_registry = CapabilityRegistry()
    provider_registry = ProviderRegistry()
    fallback_secret = (
        settings.nvidia_api_key.get_secret_value()
        if settings.nvidia_api_key is not None
        else None
    )
    nvidia_secret_manager = NvidiaSecretManager.from_system(
        fallback_value=fallback_secret
    )
    nvidia_provider = NvidiaNimProvider(settings, secret_manager=nvidia_secret_manager)
    model_role_registry, configured_primary_provider = build_model_role_registry(settings)
    local_profile = resolve_local_model_profile(settings)
    local_model_runtime_manager = LocalModelRuntimeManager(
        settings, profile=local_profile, logger=logger
    )
    if configured_primary_provider is not None:
        local_qwen_provider = configured_primary_provider
    elif settings.local_llm_backend == "qwen":
        local_qwen_provider = QwenLocalProvider(
            settings, profile=local_profile, runtime_manager=local_model_runtime_manager
        )
    else:
        local_qwen_provider = configured_local_adapter(settings)
    provider_registry.register(nvidia_provider)
    provider_registry.register(local_qwen_provider)
    for role in model_role_registry.roles:
        role_provider = model_role_registry.get_provider(role)
        if role != "primary" and role_provider is not None:
            provider_registry.register(role_provider)
    attachment_service = AttachmentService(
        AttachmentTypeRegistry(),
        RequestScopedAttachmentStorage(
            settings.resolved_data_dir / "attachments",
            max_file_bytes=settings.attachment_max_file_bytes,
            max_request_bytes=settings.attachment_max_request_bytes,
            max_files_per_request=settings.attachment_max_files_per_request,
        ),
    )
    local_backend_registry = LocalBackendRegistry()
    local_backend_registry.register(VllmBackendAdapter())
    local_hardware_diagnostics = LocalHardwareDiagnostics()
    local_runtime_service = LocalRuntimeService(local_backend_registry)
    model_catalog = build_default_model_catalog(settings)
    model_router = ModelRouter(model_catalog, mode_manager)
    provider_coordinator = ProviderCoordinator(
        settings,
        nvidia_provider=nvidia_provider,
        local_provider=local_qwen_provider,
        mode_store=PersistentModeStore(
            settings.workspace_root,
            default_mode=LLMMode(settings.llm_mode),
        ),
    )
    model_service = ModelService(
        settings,
        mode_manager,
        provider_registry,
        model_catalog,
        model_router,
        event_bus,
        logger=logger,
        resilience_controller=resilience,
        coordinator=provider_coordinator,
        model_roles=model_role_registry,
    )
    embedding_provider_registry = EmbeddingProviderRegistry()
    if settings.embeddings_enabled:
        embedding_provider_registry.register(LocalHashEmbeddingProvider(settings))
    embedding_router = EmbeddingRouter(
        build_default_embedding_profiles(settings), mode_manager
    )
    embedding_service = EmbeddingService(
        settings,
        mode_manager,
        embedding_provider_registry,
        embedding_router,
        event_bus,
        logger=logger,
        resilience_controller=resilience,
    )
    vector_index = RepositoryVectorIndex(semantic_repository)
    reranker = (
        BasicHeuristicReranker()
        if settings.semantic_reranking_type == "basic"
        else NoOpReranker()
    )
    retrieval_pipeline = RetrievalPipeline(
        semantic_repository,
        vector_index,
        reranker,
        embedding_service,
        logger=logger,
    )
    semantic_memory_service = SemanticMemoryService(
        settings,
        semantic_repository,
        embedding_service,
        vector_index,
        retrieval_pipeline,
        memory_service,
        logger=logger,
    )
    indexing_runtime_service = IndexingRuntimeService(
        settings,
        event_bus,
        indexing_repository,
        semantic_memory_service,
        embedding_service,
        system_runtime_service=None,
        research_repository=research_repository,
        writing_repository=writing_repository,
        telemetry=telemetry,
        logger=logger,
    )
    action_registry = ActionRegistry()
    router = ActionRouter(
        action_registry,
        settings,
        memory_service,
        model_service,
        event_bus,
        logger=logger,
    )
    plugin_hook_bus = PluginHookBus()
    action_executor = ActionExecutor(
        router,
        security_gate=TypedActionSecurityGate(),
        event_sink=event_bus.publish,
        hook_bus=plugin_hook_bus,
    )
    neural_router_shadow = None
    if settings.neural_router_shadow_enabled:
        neural_features = HashedTextFeatureExtractor(
            dimension=settings.neural_router_feature_dimension
        )
        neural_router_shadow = LazyTrainingShadowRouter(
            pipeline=NeuralRouterTrainingPipeline(
                backend_factory=lambda labels, dimension: NumpyMLPBackend(
                    labels=labels,
                    input_dimension=dimension,
                    hidden_dimension=settings.neural_router_hidden_dimension,
                    epochs=settings.neural_router_epochs,
                    learning_rate=settings.neural_router_learning_rate,
                    seed=42,
                ),
                feature_extractor=neural_features,
            ),
            dataset_factory=build_controlled_dataset,
            seed=42,
        )
    skills_service = _build_skills_service(settings, logger)
    second_brain_service = SecondBrainService(settings.resolved_workspace_root)
    trace_recorder = TraceRecorder(
        jsonl_path=settings.resolved_logs_dir / "tool_traces.jsonl"
    )
    plugin_hook_bus.register(
        "second-brain-raw-guard",
        "pre_tool_call",
        second_brain_service.pre_tool_call_guard,
    )
    plugin_hook_bus.register(
        "ops-trace-recorder",
        "post_tool_call",
        trace_recorder.record_post_tool_call,
    )
    sandbox_runner = SandboxRunner(
        SandboxPolicy(workspace_root=settings.resolved_workspace_root)
    )
    agent_controller = AgentController(
        infer_model=model_service.infer,
        stream_model=model_service.stream,
        action_executor=action_executor,
        event_sink=event_bus.publish,
        shadow_observer=neural_router_shadow,
        max_repeated_signature=settings.agent_max_repeated_action_signature,
        prompt_policy=AgenticPromptPolicy(
            profile=(
                settings.pre_lora_agentic_profile
                if settings.pre_lora_agentic_scaffold_enabled
                else "off"
            ),
            max_relevant_tools=settings.pre_lora_max_relevant_tools,
            max_schema_tokens=settings.pre_lora_max_schema_tokens,
            skills_provider=skills_service.skills_context
            if settings.skills_enabled
            else None,
            skills_index_provider=skills_service.skills_index_prompt
            if settings.skills_enabled
            else None,
            second_brain_provider=second_brain_service.session_context,
        ),
    )
    terminal_runtime = TerminalRuntime(event_sink=event_bus.publish)
    file_navigator = FileNavigator(
        settings.resolved_workspace_root,
        event_sink=event_bus.publish,
    )
    web_research_orchestrator.file_navigator = file_navigator
    tool_registry = ToolRegistry(
        settings,
        memory_service,
        router,
        model_service,
        event_bus,
        logger=logger,
        action_executor=action_executor,
    )
    meta_command_parser = MetaCommandParser()
    process_runner = SyncProcessRunner()
    application_registry = ApplicationCatalogRegistry()
    if settings.ui_backend_kind == "in_memory":
        windows_backend = InMemoryWindowsControlBackend()
        ui_backend = InMemoryDesktopAutomationBackend()
    else:
        windows_backend = NativeWindowsControlBackend()
        ui_backend = WindowsDesktopAutomationBackend(windows_backend)
    windows_runtime_service = WindowsRuntimeService(windows_backend)
    if settings.system_backend_kind == "in_memory":
        application_registry.register(InMemoryApplicationCatalogProvider())
    else:
        application_registry.register(
            NativeApplicationCatalogProvider(
                settings.resolved_workspace_root, settings.system_known_locations
            )
        )
    ui_automation_service, vision_runtime_service = _build_vision_stack(
        settings,
        mode_manager,
        ui_backend,
        event_bus,
        logger,
        operation_registry,
        resilience,
        application_registry,
    )
    voice_runtime_service = _build_voice_runtime(
        settings,
        mode_manager,
        event_bus,
        operation_registry,
        resilience,
        logger,
        ui_automation_service,
    )
    system_runtime_service = _build_system_runtime(
        settings,
        event_bus,
        logger,
        operation_registry,
        application_registry,
    )
    indexing_runtime_service._system_runtime = system_runtime_service  # noqa: SLF001
    unity_runtime_service = _build_unity_runtime(
        settings,
        event_bus,
        logger,
        operation_registry,
        resilience,
        system_runtime_service,
    )
    mission_persistence, autonomy_executor, autonomy_service_runtime = _build_autonomy_stack(
        settings,
        mode_manager,
        event_bus,
        logger,
        operation_registry,
        mission_repository,
        model_service,
        semantic_memory_service,
        ui_automation_service,
        voice_runtime_service,
        vision_runtime_service,
    )
    (
        research_runtime_service,
        science_runtime_service,
        security_runtime_service,
        self_improvement_analyzer,
        self_improvement_runtime_service,
        writing_runtime_service,
    ) = _build_knowledge_stack(
        settings,
        event_bus,
        logger,
        operation_registry,
        model_service,
        semantic_memory_service,
        memory_service,
        vision_runtime_service,
        system_runtime_service,
        ui_automation_service,
        web_search_provider,
        web_research_orchestrator,
        research_repository,
        writing_repository,
        autonomy_service_runtime,
    )
    module_registry = ModuleRegistry()
    module_registry.register(MemoryModule(memory_service))
    module_registry.register(IndexingModule(indexing_runtime_service))
    module_registry.register(ResearchModule(research_runtime_service))
    module_registry.register(ScienceModule(science_runtime_service))
    module_registry.register(CalculatorModule())
    module_registry.register(
        DataModule(
            DataAnalyzer(output_dir=settings.resolved_data_dir / "artifacts" / "data")
        )
    )
    module_registry.register(WebModule(lambda: web_search_provider))
    module_registry.register(SecurityModule(security_runtime_service))
    module_registry.register(WriterModule())
    module_registry.register(WritingModule(writing_runtime_service))
    module_registry.register(DesktopAgentModule(lambda: desktop_agent_runtime_service))  # type: ignore[name-defined]
    module_registry.register(WindowsModule(windows_runtime_service))
    browser_runtime_service = (
        BrowserRuntimeService(settings) if settings.browser_enabled else None
    )
    if browser_runtime_service is not None:
        module_registry.register(BrowserModule(browser_runtime_service))
    gemini_live_service = (
        GeminiLiveConversationService(settings)
        if settings.gemini_api_key is not None and settings.gemini_live_enabled
        else None
    )

    def _live_action_result(outcome: dict):  # noqa: ANN001
        from jarvis.actions.models import ActionResult, ExecutionStatus

        return ActionResult(
            status=ExecutionStatus.SUCCESS,
            message=(
                "Conversacion Live activa: hable con JARVIS en tiempo real."
                if outcome.get("active")
                else "Conversacion Live terminada."
            ),
            data=outcome,
        )

    def _face_guard_result(outcome: dict):  # noqa: ANN001
        from jarvis.actions.models import ActionResult, ExecutionStatus

        return ActionResult(status=ExecutionStatus.SUCCESS, message="", data=outcome)

    def _face_guard_lock_workstation() -> None:
        """Win+L via ctypes - mismo primitivo seguro que windows.workstation.lock."""
        import ctypes

        logging.getLogger("jarvis.face_guard").info("face_guard_lock_executed")
        ctypes.windll.user32.LockWorkStation()  # type: ignore[attr-defined]

    from pydantic import BaseModel as _EmptyPayloadBase

    class _LivePayload(_EmptyPayloadBase):
        pass

    class _FaceGuardRemovePayload(_EmptyPayloadBase):
        ban_id: str

    if gemini_live_service is not None:
        action_registry.register(
            ActionDefinition(
                name="voice.live.start",
                description=(
                    "Start (iniciar) a realtime spoken conversation with Gemini Live: "
                    "the microphone streams directly to Gemini and it answers by "
                    "voice with natural interruptions. Use when the user asks for "
                    "'modo live', conversacion natural, or wants to talk with JARVIS "
                    "in real time. The normal wake-word chat stays available after "
                    "voice.live.stop."
                ),
                payload_model=_LivePayload,
                handler=lambda context, payload: _live_action_result(
                    gemini_live_service.start_conversation()
                ),
                tags=("voice", "live", "conversation"),
                risk=ActionRisk.SAFE,
                semantic_aliases=(
                    "modo live", "modo en vivo", "live", "conversacion natural",
                    "conversa en vivo", "habla conmigo en tiempo real",
                    "conversacion en tiempo real", "activa el modo live",
                ),
            )
        )
        action_registry.register(
            ActionDefinition(
                name="voice.live.stop",
                description="End (terminar) the Gemini Live realtime conversation and free the microphone.",
                payload_model=_LivePayload,
                handler=lambda context, payload: _live_action_result(
                    gemini_live_service.stop_conversation()
                ),
                tags=("voice", "live", "conversation"),
                risk=ActionRisk.SAFE,
                semantic_aliases=(
                    "termina modo live", "terminar modo live", "sal del modo live",
                    "apaga el modo live", "termina la conversacion en vivo",
                    "deja de hablar en tiempo real", "cierra live",
                ),
            )
        )
    module_registry.register(
        InterfaceModule(ui_automation_service, semantic_memory_service)
    )
    module_registry.register(VisionModule(vision_runtime_service))
    module_registry.register(VoiceModule())
    module_registry.register(VoiceInterfaceModule(voice_runtime_service))
    module_registry.register(SystemModule(system_runtime_service))
    module_registry.register(UnityModule(unity_runtime_service))
    module_registry.register(AutonomyModule(autonomy_service_runtime))
    module_registry.register(OperationsModule(process_runner))
    module_registry.register(TerminalModule(terminal_runtime))
    module_registry.register(FilesModule(file_navigator))
    module_registry.register_actions(action_registry)
    register_discovery_action(action_registry)
    if settings.skills_enabled:
        register_skill_actions(action_registry, skills_service)
    mcp_configs = (
        load_mcp_config_file(settings.resolved_mcp_config_path)
        if settings.mcp_enabled
        else []
    )
    mcp_manager = McpClientManager(mcp_configs)
    if mcp_configs:
        mcp_manager.register_discovered_actions(action_registry)
    plugin_manager = PluginManager(
        action_registry=action_registry,
        hook_bus=plugin_hook_bus,
        settings=settings,
    )
    if settings.plugins_enabled:
        plugin_manager.load_directory(settings.resolved_plugins_dir)
    subagent_delegator = SubagentDelegator(agent_controller.run)
    register_delegation_actions(action_registry, subagent_delegator)
    overlay_hub = OverlayHub()
    register_overlay_actions(action_registry, overlay_hub)
    gateway_service = GatewayService(
        agent_controller.run,
        approve_callback=action_executor.approve_confirmation,
    )
    if gemini_live_service is not None:
        live_decls, live_dispatch = build_live_agent_delegation_bridge(agent_controller.run)
        gemini_live_service._tool_declarations = live_decls  # noqa: SLF001
        gemini_live_service._on_tool_call = live_dispatch  # noqa: SLF001
    module_registry.register_tools(tool_registry)
    module_registry.register_capabilities(capability_registry)
    install_cognitive_capabilities(capability_registry)

    automation_service = AutomationService(
        memory_service,
        router,
        action_registry,
        timezone_name=settings.automation_timezone,
        logger=logger,
    )
    orchestrator = CognitiveOrchestrator(
        router,
        memory_service,
        capability_registry,
        model_service,
        semantic_memory_service,
        RetrievedContextFormatter(char_budget=settings.semantic_context_char_budget),
        settings.semantic_context_max_chunks,
        ui_automation_service,
        voice_runtime_service,
    )
    task_router = TaskRouter(
        mode_manager=mode_manager,
        state_manager=state_manager,
        meta_command_parser=meta_command_parser,
        capability_registry=capability_registry,
        action_router=router,
        tool_registry=tool_registry,
        orchestrator=orchestrator,
    )
    install_builtin_tools(
        tool_registry,
        state_provider=lambda include_history=True: state_manager.snapshot(
            action_names=[
                definition.name for definition in action_registry.list_actions()
            ],
            tool_names=[definition.name for definition in tool_registry.list_tools()],
            include_history=include_history,
        ),
    )
    install_web_tools(tool_registry, SourceFetcher())
    if browser_runtime_service is not None:
        install_browser_tools(tool_registry, browser_runtime_service)
    runtime_service = JarvisRuntimeService(
        settings=settings,
        mode_manager=mode_manager,
        state_manager=state_manager,
        task_router=task_router,
        action_router=router,
        action_executor=action_executor,
        agent_controller=agent_controller,
        tool_registry=tool_registry,
        provider_registry=provider_registry,
        model_catalog=model_catalog,
        model_router=model_router,
        model_service=model_service,
        embedding_provider_registry=embedding_provider_registry,
        embedding_router=embedding_router,
        embedding_service=embedding_service,
        ui_automation_service=ui_automation_service,
        vision_runtime_service=vision_runtime_service,
        voice_runtime_service=voice_runtime_service,
        system_runtime_service=system_runtime_service,
        unity_runtime_service=unity_runtime_service,
        autonomy_service=autonomy_service_runtime,
        research_runtime_service=research_runtime_service,
        science_runtime_service=science_runtime_service,
        security_runtime_service=security_runtime_service,
        self_improvement_runtime_service=self_improvement_runtime_service,
        writing_runtime_service=writing_runtime_service,
        memory_service=memory_service,
        semantic_memory_service=semantic_memory_service,
        indexing_runtime_service=indexing_runtime_service,
        automation_service=automation_service,
        ops_runtime_service=None,
        desktop_agent_runtime_service=None,
        image_runtime_service=None,
    )
    image_runtime_service = ImageGenerationService(
        settings=settings,
        logger=logger,
        event_bus=event_bus,
    )
    desktop_agent_runtime_service = DesktopAgentRuntimeService(
        settings=settings,
        runtime=runtime_service,
        ui_backend=ui_backend,
        logger=logger,
    )
    runtime_service._desktop_agent_runtime_service = desktop_agent_runtime_service  # noqa: SLF001
    runtime_service._image_runtime_service = image_runtime_service  # noqa: SLF001
    if image_runtime_service is not None:
        from jarvis.image_runtime.vram_swap import VramSwapGuard

        runtime_service._vram_guard = VramSwapGuard(  # noqa: SLF001
            settings,
            local_manager=local_model_runtime_manager,
            image_service=image_runtime_service,
        )
    if settings.gemini_api_key is not None:
        from jarvis.image_runtime.gemini_backend import GeminiImageProvider

        runtime_service._gemini_image_provider = GeminiImageProvider(settings)  # noqa: SLF001
    face_guard_service = (
        FaceGuardService(
            settings,
            camera_factory=OpenCVCamera,
            engine_factory=lambda: OpenCVFaceEngine(settings),
            lock_callable=_face_guard_lock_workstation,
        )
        if settings.face_guard_enabled
        else None
    )
    if face_guard_service is not None:
        action_registry.register(
            ActionDefinition(
                name="faceguard.ban",
                description=(
                    "Ban (banear/bloquear) the face currently in front of the "
                    "webcam: capture several photos, build its biometric "
                    "embedding and add it to the forbidden list. From then "
                    "on, when the monitor sees that face at the laptop it "
                    "locks the session. Use when the user says 'banea esa "
                    "cara' or 'bloquea esa cara'. The person must be in "
                    "front of the camera with good light."
                ),
                payload_model=_LivePayload,
                handler=lambda context, payload: _face_guard_result(
                    face_guard_service.ban_current_face(
                        reason="baneada por orden del usuario"
                    )
                ),
                tags=("face_guard", "security", "vision"),
                risk=ActionRisk.SENSITIVE,
                semantic_aliases=(
                    "banea esa cara", "banear esa cara", "bloquea esa cara",
                    "bloquear esa cara", "cara prohibida", "prohibida esa cara",
                    "no quiero que entre", "banea a esta persona",
                    "guardian de caras", "cara no grata",
                ),
            )
        )
        action_registry.register(
            ActionDefinition(
                name="faceguard.status",
                description="Report (reportar) the face guard state: monitoring, banned count, consecutive hits.",
                payload_model=_LivePayload,
                handler=lambda context, payload: _face_guard_result(
                    face_guard_service.status()
                ),
                tags=("face_guard", "security"),
                risk=ActionRisk.SAFE,
                semantic_aliases=("estado del guardian", "caras baneadas", "quien esta baneado"),
            )
        )
        action_registry.register(
            ActionDefinition(
                name="faceguard.remove",
                description="Remove (quitar) one face from the forbidden list by its ban id so it no longer triggers the lock.",
                payload_model=_FaceGuardRemovePayload,
                handler=lambda context, payload: _face_guard_result(
                    {"removed": face_guard_service.remove_banned(payload.ban_id)}
                ),
                tags=("face_guard", "security"),
                risk=ActionRisk.SENSITIVE,
                semantic_aliases=("desbanea", "desbanear", "quita la cara", "permite esa cara"),
            )
        )
        action_registry.register(
            ActionDefinition(
                name="faceguard.monitor.start",
                description=(
                    "Start (iniciar) the periodic face guard monitor: checks "
                    "the webcam every few seconds and, after N consecutive "
                    "banned-face sightings, locks the workstation. Use when "
                    "the user wants the protection active."
                ),
                payload_model=_LivePayload,
                handler=lambda context, payload: _face_guard_result(
                    face_guard_service.start_monitoring()
                ),
                tags=("face_guard", "security"),
                risk=ActionRisk.SAFE,
                semantic_aliases=(
                    "activa el guardian", "vigila las caras", "monitorea las caras",
                    "protege la laptop",
                ),
            )
        )
        action_registry.register(
            ActionDefinition(
                name="faceguard.monitor.stop",
                description="Stop (detener) the face guard monitor.",
                payload_model=_LivePayload,
                handler=lambda context, payload: _face_guard_result(
                    face_guard_service.stop_monitoring()
                ),
                tags=("face_guard", "security"),
                risk=ActionRisk.SAFE,
                semantic_aliases=("detiene el guardian", "apaga el guardian"),
            )
        )
    retention_manager = RetentionManager(
        state_manager=state_manager,
        event_bus=event_bus,
        telemetry=telemetry,
        log_directory=settings.resolved_logs_dir,
        receipt_policy=ReceiptRetentionPolicy(
            max_count=settings.ops_receipt_retention_limit,
            max_age_seconds=settings.ops_retention_max_age_seconds,
        ),
        event_policy=EventRetentionPolicy(
            max_count=settings.ops_event_history_limit,
            max_age_seconds=settings.ops_retention_max_age_seconds,
        ),
        snapshot_policy=SnapshotRetentionPolicy(
            max_count=settings.ops_snapshot_history_limit,
            max_age_seconds=settings.ops_snapshot_retention_max_age_seconds,
        ),
        log_policy=LogRetentionPolicy(
            max_files=settings.log_file_backup_count,
            max_total_bytes=settings.log_file_max_bytes
            * settings.log_file_backup_count,
            max_age_seconds=settings.ops_log_retention_max_age_seconds,
        ),
    )
    operation_watchdog = OperationWatchdog(
        operation_registry,
        event_bus=event_bus,
        poll_interval_seconds=settings.ops_watchdog_poll_interval_seconds,
        hard_timeout_callback=lambda record: (
            lifecycle_supervisor.attempt_auto_recover(
                record.service_name, reason=f"watchdog timeout: {record.operation_name}"
            )
            if record.service_name in {"system_runtime", "unity_runtime"}
            else None
        ),
    )
    ops_runtime_service = OpsRuntimeService(
        settings=settings,
        mode_manager=mode_manager,
        state_manager=state_manager,
        event_bus=event_bus,
        telemetry=telemetry,
        resilience_controller=resilience,
        lifecycle_supervisor=lifecycle_supervisor,
        retention_manager=retention_manager,
        operation_registry=operation_registry,
        operation_watchdog=operation_watchdog,
        resource_monitor=resource_monitor,
        admission_controller=admission,
    )
    hud_runtime_service = HudRuntimeService(
        settings=settings,
        event_bus=event_bus,
        state_manager=state_manager,
        runtime_service=runtime_service,
        ops_runtime=ops_runtime_service,
        autonomy_service=autonomy_service_runtime,
        research_runtime=research_runtime_service,
        writing_runtime=writing_runtime_service,
        indexing_runtime=indexing_runtime_service,
        unity_runtime=unity_runtime_service,
        system_runtime=system_runtime_service,
        vision_runtime=vision_runtime_service,
        voice_runtime=voice_runtime_service,
        logger=logger,
    )
    runtime_service._ops_runtime_service = ops_runtime_service  # noqa: SLF001
    self_improvement_analyzer._ops_runtime = ops_runtime_service  # noqa: SLF001
    lifecycle_supervisor.register(
        "system_runtime",
        start=system_runtime_service.start,
        stop=system_runtime_service.stop,
        health=system_runtime_service.health,
    )
    lifecycle_supervisor.register(
        "unity_runtime",
        start=unity_runtime_service.start,
        stop=unity_runtime_service.stop,
        health=unity_runtime_service.health,
    )
    lifecycle_supervisor.register(
        "automation", start=automation_service.start, stop=automation_service.stop
    )
    lifecycle_supervisor.register(
        "runtime",
        start=runtime_service.start,
        stop=runtime_service.stop,
        health=runtime_service.health,
    )
    lifecycle_supervisor.register(
        "ops_runtime", start=ops_runtime_service.start, stop=ops_runtime_service.stop
    )
    lifecycle_supervisor.register(
        "mcp_runtime", start=lambda: None, stop=mcp_manager.close
    )
    lifecycle_supervisor.configure_auto_recovery(
        "system_runtime",
        AutoRecoveryPolicy(
            enabled=settings.ops_auto_recover_system,
            cooldown_seconds=settings.ops_auto_recover_cooldown_seconds,
            max_attempts_per_window=settings.ops_auto_recover_max_attempts_per_window,
            window_seconds=settings.ops_auto_recover_window_seconds,
        ),
    )
    lifecycle_supervisor.configure_auto_recovery(
        "unity_runtime",
        AutoRecoveryPolicy(
            enabled=settings.ops_auto_recover_unity,
            cooldown_seconds=settings.ops_auto_recover_cooldown_seconds,
            max_attempts_per_window=settings.ops_auto_recover_max_attempts_per_window,
            window_seconds=settings.ops_auto_recover_window_seconds,
        ),
    )
    lifecycle_supervisor.configure_auto_recovery(
        "voice_runtime",
        AutoRecoveryPolicy(
            enabled=settings.ops_auto_recover_voice,
            cooldown_seconds=settings.ops_auto_recover_cooldown_seconds,
            max_attempts_per_window=settings.ops_auto_recover_max_attempts_per_window,
            window_seconds=settings.ops_auto_recover_window_seconds,
        ),
    )
    lifecycle_supervisor.configure_auto_recovery(
        "vision_runtime",
        AutoRecoveryPolicy(
            enabled=settings.ops_auto_recover_vision,
            cooldown_seconds=settings.ops_auto_recover_cooldown_seconds,
            max_attempts_per_window=settings.ops_auto_recover_max_attempts_per_window,
            window_seconds=settings.ops_auto_recover_window_seconds,
        ),
    )
    autonomy_executor._runtime = runtime_service  # noqa: SLF001
    _register_state_services(state_manager)
    multimodal_pipeline = _build_multimodal_pipeline(
        settings,
        vision_runtime_service,
        voice_runtime_service,
        attachment_service,
    )
    return JarvisApplication(
        settings=settings,
        database=database,
        event_bus=event_bus,
        runtime_activity_store=runtime_activity_store,
        mode_manager=mode_manager,
        state_manager=state_manager,
        capability_registry=capability_registry,
        skills_service=skills_service,
        mcp_manager=mcp_manager,
        plugin_manager=plugin_manager,
        subagent_delegator=subagent_delegator,
        overlay_hub=overlay_hub,
        gateway_service=gateway_service,
        second_brain_service=second_brain_service,
        trace_recorder=trace_recorder,
        sandbox_runner=sandbox_runner,
        gemini_live_service=gemini_live_service,
        action_registry=action_registry,
        action_router=router,
        action_executor=action_executor,
        agent_controller=agent_controller,
        neural_router_shadow=neural_router_shadow,
        tool_registry=tool_registry,
        terminal_runtime=terminal_runtime,
        file_navigator=file_navigator,
        provider_registry=provider_registry,
        model_catalog=model_catalog,
        model_router=model_router,
        model_service=model_service,
        nvidia_secret_manager=nvidia_secret_manager,
        attachment_service=attachment_service,
        multimodal_pipeline=multimodal_pipeline,
        local_hardware_diagnostics=local_hardware_diagnostics,
        local_runtime_service=local_runtime_service,
        local_model_runtime_manager=local_model_runtime_manager,
        embedding_provider_registry=embedding_provider_registry,
        embedding_router=embedding_router,
        embedding_service=embedding_service,
        ui_automation_service=ui_automation_service,
        windows_runtime_service=windows_runtime_service,
        browser_runtime_service=browser_runtime_service,
        vision_runtime_service=vision_runtime_service,
        voice_runtime_service=voice_runtime_service,
        system_runtime_service=system_runtime_service,
        unity_runtime_service=unity_runtime_service,
        autonomy_service_runtime=autonomy_service_runtime,
        research_runtime_service=research_runtime_service,
        web_research_orchestrator=web_research_orchestrator,
        science_runtime_service=science_runtime_service,
        security_runtime_service=security_runtime_service,
        self_improvement_runtime_service=self_improvement_runtime_service,
        writing_runtime_service=writing_runtime_service,
        desktop_agent_runtime_service=desktop_agent_runtime_service,
        image_runtime_service=image_runtime_service,
        meta_command_parser=meta_command_parser,
        task_router=task_router,
        memory_service=memory_service,
        semantic_memory_service=semantic_memory_service,
        indexing_runtime_service=indexing_runtime_service,
        hud_runtime_service=hud_runtime_service,
        mission_persistence_service=mission_persistence,
        module_registry=module_registry,
        automation_service=automation_service,
        orchestrator=orchestrator,
        runtime_service=runtime_service,
        ops_runtime_service=ops_runtime_service,
        lifecycle_supervisor=lifecycle_supervisor,
        logger=logger,
    )
