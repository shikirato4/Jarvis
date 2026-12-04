from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.agent_runtime.prompt_policy import SKILLS_MARKER, AgenticPromptPolicy
from jarvis.config import Settings
from jarvis.models_runtime.base import ModelMessage
from jarvis.skills_runtime.models import Skill
from jarvis.skills_runtime.registry import SkillRegistry
from jarvis.skills_runtime.service import SkillService


def _write_skill(directory: Path, filename: str, body: str, *, extra: str = "") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(
        "---\n"
        "name: research-web\n"
        "description: Investigacion web con validacion de citas\n"
        "triggers: investiga, research, fuentes, busca en la web\n"
        "version: 2\n"
        f"{extra}"
        "---\n"
        f"{body}",
        encoding="utf-8",
    )
    return path


def test_registry_parses_frontmatter_and_body(tmp_path: Path) -> None:
    _write_skill(tmp_path, "research.md", "## Procedimiento\nUsa research tools y valida citas.")

    catalog = SkillRegistry().load_directory(tmp_path)

    assert len(catalog.skills) == 1
    skill = catalog.skills[0]
    assert skill.name == "research-web"
    assert skill.description == "Investigacion web con validacion de citas"
    assert skill.triggers == ("investiga", "research", "fuentes", "busca en la web")
    assert skill.version == 2
    assert "valida citas" in skill.body
    assert catalog.warnings == ()


def test_registry_skips_invalid_skill_files_with_warning(tmp_path: Path) -> None:
    (tmp_path / "sin_frontmatter.md").write_text("Solo cuerpo, sin metadatos.", encoding="utf-8")
    (tmp_path / "clave_desconocida.md").write_text(
        "---\nname: x\ndescription: y\npirate_flag: arrr\n---\ncuerpo",
        encoding="utf-8",
    )
    (tmp_path / "incompleto.md").write_text(
        "---\nname: solo-nombre\n---\ncuerpo",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("no es markdown", encoding="utf-8")

    catalog = SkillRegistry().load_directory(tmp_path)

    assert catalog.skills == ()
    assert len(catalog.warnings) == 3
    assert all("skills" in warning.lower() or "skill" in warning.lower() for warning in catalog.warnings)


def test_registry_missing_directory_returns_empty_catalog_with_warning(tmp_path: Path) -> None:
    catalog = SkillRegistry().load_directory(tmp_path / "no-existe")

    assert catalog.skills == ()
    assert len(catalog.warnings) == 1
    assert "no-existe" in catalog.warnings[0]


def test_service_selects_skills_by_trigger_relevance(tmp_path: Path) -> None:
    _write_skill(tmp_path, "research.md", "Investiga con citas.")
    windows = (
        "---\n"
        "name: windows-desktop\n"
        "description: Operaciones de escritorio Windows\n"
        "triggers: abre notepad, lanza aplicacion\n"
        "---\n"
        "Confirma antes de lanzar."
    )
    (tmp_path / "windows.md").write_text(windows, encoding="utf-8")
    service = SkillService(SkillRegistry().load_directory(tmp_path))

    research = service.select_for_query("investiga el precio del oro, revisa fuentes")
    windows_selected = service.select_for_query("abre notepad y escribe algo")
    none_selected = service.select_for_query("hola, como estas?")

    assert [skill.name for skill in research] == ["research-web"]
    assert [skill.name for skill in windows_selected] == ["windows-desktop"]
    assert none_selected == []


def test_service_context_renders_only_matching_skills(tmp_path: Path) -> None:
    _write_skill(tmp_path, "research.md", "Usa research tools y valida cada cita.")
    service = SkillService(SkillRegistry().load_directory(tmp_path))

    context = service.skills_context("investiga sobre energia solar")
    empty = service.skills_context("buenos dias")

    assert "research-web" in context
    assert "Usa research tools" in context
    assert empty == ""


def test_service_context_truncates_long_bodies(tmp_path: Path) -> None:
    _write_skill(tmp_path, "research.md", "A" * 5000)
    service = SkillService(SkillRegistry().load_directory(tmp_path))

    context = service.skills_context("investiga algo")

    assert "research-web" in context
    assert len(context) < 3_000
    assert "truncated" in context.lower()


def test_prompt_policy_injects_matching_skills_layer(tmp_path: Path) -> None:
    _write_skill(tmp_path, "research.md", "Usa research tools y valida cada cita.")
    service = SkillService(SkillRegistry().load_directory(tmp_path))
    policy = AgenticPromptPolicy(skills_provider=service.skills_context)
    messages = [
        ModelMessage(role="system", content="Eres JARVIS."),
        ModelMessage(role="user", content="investiga el precio del oro"),
    ]

    composed = policy.compose(messages, [])
    system_content = composed[0].content

    assert SKILLS_MARKER in system_content
    assert "research-web" in system_content
    # Idempotency: recomposing does not duplicate the skills layer.
    recomposed = policy.compose(composed, [])
    assert recomposed[0].content.count(SKILLS_MARKER) == 1


def test_prompt_policy_omits_skills_layer_when_nothing_matches(tmp_path: Path) -> None:
    _write_skill(tmp_path, "research.md", "Usa research tools.")
    service = SkillService(SkillRegistry().load_directory(tmp_path))
    policy = AgenticPromptPolicy(skills_provider=service.skills_context)
    messages = [
        ModelMessage(role="system", content="Eres JARVIS."),
        ModelMessage(role="user", content="hola que tal"),
    ]

    composed = policy.compose(messages, [])

    assert SKILLS_MARKER not in composed[0].content


def test_prompt_policy_without_provider_keeps_working() -> None:
    policy = AgenticPromptPolicy()
    messages = [ModelMessage(role="user", content="investiga algo")]

    composed = policy.compose(messages, [])

    assert SKILLS_MARKER not in composed[0].content


def test_bootstrap_wires_skills_service(tmp_path: Path) -> None:
    from jarvis.bootstrap import build_application

    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "research.md", "Usa research tools.")
    (skills_dir / "windows.md").write_text(
        "---\nname: windows-desktop\ndescription: Escritorio\ntriggers: abre notepad\n---\nConfirma.",
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "runtime",
        workspace_root=tmp_path,
        skills_dir=skills_dir,
        embeddings_enabled=False,
        ui_backend_kind="in_memory",
        system_backend_kind="in_memory",
    )

    app = build_application(settings)
    try:
        status = app.skills_service.status()
        assert status["loaded"] == 2
        assert status["warnings_count"] == 0
    finally:
        app.stop()


def test_skill_model_is_immutable() -> None:
    from pydantic import ValidationError

    skill = Skill(name="x", description="y", triggers=("a",), version=1, body="z")

    with pytest.raises(ValidationError):
        skill.name = "otro"  # type: ignore[misc]


def test_registry_loads_skill_md_subdirectories_and_metadata(tmp_path: Path) -> None:
    subdir = tmp_path / "browser-pro"
    subdir.mkdir()
    (subdir / "SKILL.md").write_text(
        "---\n"
        "name: browser-pro\n"
        "description: Navegacion avanzada\n"
        "category: web\n"
        "requires: browser, web\n"
        "triggers: navegar, pagina\n"
        "---\n"
        "Abre primero browser.open y lee [ref].",
        encoding="utf-8",
    )
    # Duplicate name should be skipped with a warning.
    (tmp_path / "dup.md").write_text(
        "---\nname: browser-pro\ndescription: Duplicado\n---\nCuerpo duplicado.",
        encoding="utf-8",
    )

    catalog = SkillRegistry().load_directory(tmp_path)

    assert len(catalog.skills) == 1
    assert catalog.skills[0].name == "browser-pro"
    assert catalog.skills[0].category == "web"
    assert catalog.skills[0].required_families == ("browser", "web")
    assert any("duplicate" in warning.lower() for warning in catalog.warnings)


def test_skills_index_prompt_filters_by_available_families_and_caches(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "research.md",
        "Usa research tools.",
        extra="category: research\nrequires: web\n",
    )
    (tmp_path / "general.md").write_text(
        "---\nname: general-helper\ndescription: Ayuda general\n---\nResponde claro.",
        encoding="utf-8",
    )
    service = SkillService(SkillRegistry().load_directory(tmp_path))

    full_index = service.skills_index_prompt({"web", "files"})
    filtered_index = service.skills_index_prompt({"files"})

    assert "<available_skills>" in full_index
    assert "research-web: Investigacion web con validacion de citas" in full_index
    assert "general-helper: Ayuda general" in full_index
    # Filtered index hides skills whose required family is unavailable.
    assert "research-web" not in filtered_index
    assert "general-helper" in filtered_index
    # Prefix-cache stability: repeated calls return the exact cached string.
    assert service.skills_index_prompt({"files"}) is filtered_index


def test_skill_actions_list_and_view_progressive_disclosure(tmp_path: Path) -> None:
    from jarvis.actions.registry import ActionContext, ActionRegistry
    from jarvis.skills_runtime import (
        SKILLS_LIST_ACTION,
        SKILLS_VIEW_ACTION,
        register_skill_actions,
    )

    _write_skill(tmp_path, "research.md", "Paso 1: valida fuentes.\nPaso 2: cita.")
    service = SkillService(SkillRegistry().load_directory(tmp_path))
    registry = ActionRegistry()
    register_skill_actions(registry, service)

    ctx = ActionContext(
        settings=None,  # type: ignore[arg-type]
        memory=None,  # type: ignore[arg-type]
        models=None,  # type: ignore[arg-type]
        event_bus=None,  # type: ignore[arg-type]
        logger=None,  # type: ignore[arg-type]
        correlation_id="test-skills",
    )
    listed = registry.get(SKILLS_LIST_ACTION).handler(
        ctx, registry.get(SKILLS_LIST_ACTION).payload_model()
    )
    assert listed.data["count"] == 1
    assert listed.data["skills"][0]["name"] == "research-web"

    viewed = registry.get(SKILLS_VIEW_ACTION).handler(
        ctx, registry.get(SKILLS_VIEW_ACTION).payload_model(name="research-web")
    )
    assert viewed.data["found"] is True
    assert "valida fuentes" in viewed.data["body"]

    missing = registry.get(SKILLS_VIEW_ACTION).handler(
        ctx, registry.get(SKILLS_VIEW_ACTION).payload_model(name="no-existe")
    )
    assert missing.data["found"] is False
    assert "research-web" in missing.data["available"]


def test_prompt_policy_places_stable_skills_index_before_schemas(tmp_path: Path) -> None:
    from jarvis.agent_runtime.prompt_policy import SCHEMA_MARKER, SKILLS_INDEX_MARKER

    _write_skill(tmp_path, "research.md", "Usa research tools.")
    service = SkillService(SkillRegistry().load_directory(tmp_path))
    policy = AgenticPromptPolicy(
        skills_provider=service.skills_context,
        skills_index_provider=service.skills_index_prompt,
    )
    messages = [
        ModelMessage(role="system", content="Eres JARVIS."),
        ModelMessage(role="user", content="hola"),
    ]

    composed = policy.compose(messages, [])
    system_content = composed[0].content

    assert SKILLS_INDEX_MARKER in system_content
    assert "<available_skills>" in system_content
    assert "research-web" in system_content
    assert system_content.index(SKILLS_INDEX_MARKER) < system_content.index(SCHEMA_MARKER)
    # Idempotency on recompose.
    recomposed = policy.compose(composed, [])
    assert recomposed[0].content.count(SKILLS_INDEX_MARKER) == 1


def test_bootstrap_registers_skill_actions(tmp_path: Path) -> None:
    from jarvis.bootstrap import build_application
    from jarvis.skills_runtime import SKILLS_LIST_ACTION, SKILLS_VIEW_ACTION

    skills_dir = tmp_path / "skills"
    _write_skill(skills_dir, "research.md", "Usa research tools.")
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "runtime",
        workspace_root=tmp_path,
        skills_dir=skills_dir,
        embeddings_enabled=False,
        ui_backend_kind="in_memory",
        system_backend_kind="in_memory",
    )

    app = build_application(settings)
    try:
        names = {action.name for action in app.action_registry.list_actions()}
        assert SKILLS_LIST_ACTION in names
        assert SKILLS_VIEW_ACTION in names
    finally:
        app.stop()
