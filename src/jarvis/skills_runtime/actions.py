"""Progressive-disclosure skill actions (skills.list / skills.view)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from jarvis.actions.models import ActionResult, ActionRisk
from jarvis.actions.registry import ActionContext, ActionDefinition, ActionRegistry

from .service import SkillService

SKILLS_LIST_ACTION = "skills.list"
SKILLS_VIEW_ACTION = "skills.view"


class SkillListPayload(BaseModel):
    category: str | None = Field(default=None, max_length=64)


class SkillViewPayload(BaseModel):
    name: str = Field(min_length=1, max_length=128)


def register_skill_actions(
    registry: ActionRegistry,
    skills_service: SkillService,
) -> None:
    """Register read-only skill inspection actions on the canonical ActionRegistry."""

    def handle_list(_context: ActionContext, payload: SkillListPayload) -> ActionResult:
        items = skills_service.list_skills(category=payload.category)
        return ActionResult(
            message=f"Found {len(items)} installed skills.",
            data={"skills": items, "count": len(items), "category": payload.category},
        )

    def handle_view(_context: ActionContext, payload: SkillViewPayload) -> ActionResult:
        skill = skills_service.get_skill(payload.name)
        if skill is None:
            available = [s.name for s in skills_service.catalog.skills]
            return ActionResult(
                message=f"Skill '{payload.name}' not found.",
                data={"found": False, "name": payload.name, "available": available},
            )
        return ActionResult(
            message=f"Loaded skill '{skill.name}' (v{skill.version}).",
            data={
                "found": True,
                "name": skill.name,
                "category": skill.category,
                "version": skill.version,
                "description": skill.description,
                "triggers": list(skill.triggers),
                "body": skill.body,
            },
        )

    registry.register(
        ActionDefinition(
            name=SKILLS_LIST_ACTION,
            description=(
                "List installed JARVIS domain skills with their category and short description. "
                "Use skills.view(name) to load a skill's full procedure."
            ),
            payload_model=SkillListPayload,
            handler=handle_list,
            risk=ActionRisk.SAFE,
            idempotent=True,
            companion_names=(SKILLS_VIEW_ACTION,),
            semantic_aliases=(
                "list skills",
                "available skills",
                "listar skills",
                "que skills tienes",
                "ver habilidades",
            ),
        )
    )
    registry.register(
        ActionDefinition(
            name=SKILLS_VIEW_ACTION,
            description=(
                "Load the full procedural instructions for an installed JARVIS skill by name "
                "(from <available_skills> or skills.list)."
            ),
            payload_model=SkillViewPayload,
            handler=handle_view,
            risk=ActionRisk.SAFE,
            idempotent=True,
            companion_names=(SKILLS_LIST_ACTION,),
            semantic_aliases=(
                "view skill",
                "load skill",
                "read skill",
                "cargar skill",
                "leer procedimiento",
            ),
        )
    )


__all__ = [
    "SKILLS_LIST_ACTION",
    "SKILLS_VIEW_ACTION",
    "SkillListPayload",
    "SkillViewPayload",
    "register_skill_actions",
]
