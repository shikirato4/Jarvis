from __future__ import annotations

from collections.abc import Iterable

from .models import Skill, SkillCatalog
from .registry import SkillRegistry

_TRUNCATION_NOTE = "... [truncated]"


class SkillService:
    """Indexes loaded skills for progressive disclosure and trigger-based relevance.

    Follows a two-tier disclosure pattern (Hermes-style):
    1. ``skills_index_prompt(available_families)`` renders a compact,
       prefix-cache-stable ``<available_skills>`` index (names + descriptions
       grouped by category) so the model always knows what procedures exist
       without flooding the system prompt with full bodies.
    2. ``get_skill(name)`` / ``skills.view`` loads the complete procedure body
       on demand, while ``skills_context(query)`` preserves eager trigger-based
       injection for direct keyword matches.
    """

    def __init__(
        self,
        catalog: SkillCatalog,
        *,
        max_prompt_skills: int = 2,
        max_body_chars: int = 1_200,
    ) -> None:
        self._catalog = catalog
        self._max_prompt_skills = max(1, max_prompt_skills)
        self._max_body_chars = max(200, max_body_chars)
        self._by_name: dict[str, Skill] = {
            skill.name.casefold(): skill for skill in catalog.skills
        }
        self._index_cache: dict[frozenset[str] | None, str] = {}

    @property
    def catalog(self) -> SkillCatalog:
        return self._catalog

    def _is_available(
        self,
        skill: Skill,
        available_families: frozenset[str] | None,
    ) -> bool:
        if available_families is None or not skill.required_families:
            return True
        return all(family in available_families for family in skill.required_families)

    def get_skill(self, name: str) -> Skill | None:
        """Look up a skill by exact name (case-insensitive)."""
        key = (name or "").strip().casefold()
        if not key:
            return None
        return self._by_name.get(key)

    def list_skills(
        self,
        *,
        category: str | None = None,
        available_families: Iterable[str] | None = None,
    ) -> list[dict[str, object]]:
        """Return compact metadata summaries for loaded skills."""
        allowed = (
            frozenset(item.casefold() for item in available_families)
            if available_families is not None
            else None
        )
        cat_filter = category.strip().casefold() if category else None
        results: list[dict[str, object]] = []
        for skill in sorted(self._catalog.skills, key=lambda item: (item.category, item.name)):
            if not self._is_available(skill, allowed):
                continue
            if cat_filter and skill.category.casefold() != cat_filter:
                continue
            results.append(
                {
                    "name": skill.name,
                    "category": skill.category,
                    "description": skill.description,
                    "version": skill.version,
                    "triggers": list(skill.triggers),
                    "required_families": list(skill.required_families),
                }
            )
        return results

    def skills_index_prompt(
        self,
        available_families: Iterable[str] | None = None,
    ) -> str:
        """Render a compact, byte-stable ``<available_skills>`` index for the system prompt."""
        cache_key = (
            frozenset(item.casefold() for item in available_families)
            if available_families is not None
            else None
        )
        cached = self._index_cache.get(cache_key)
        if cached is not None:
            return cached

        by_category: dict[str, list[Skill]] = {}
        for skill in self._catalog.skills:
            if not self._is_available(skill, cache_key):
                continue
            by_category.setdefault(skill.category, []).append(skill)

        if not by_category:
            self._index_cache[cache_key] = ""
            return ""

        lines: list[str] = [
            "Compact catalog of installed JARVIS skills. Call skills.view(name) when a task matches one to load its full procedure:",
            "<available_skills>",
        ]
        for category in sorted(by_category):
            lines.append(f"  {category}:")
            for skill in sorted(by_category[category], key=lambda item: item.name):
                lines.append(f"    - {skill.name}: {skill.description}")
        lines.append("</available_skills>")
        rendered = "\n".join(lines)
        self._index_cache[cache_key] = rendered
        return rendered

    def select_for_query(self, text: str) -> list[Skill]:
        """Rank skills by how many of their triggers the query mentions."""
        lowered = (text or "").casefold()
        if not lowered.strip():
            return []
        matches: list[tuple[int, str, Skill]] = []
        for skill in self._catalog.skills:
            hits = sum(
                1
                for trigger in skill.triggers
                if trigger.casefold() and trigger.casefold() in lowered
            )
            if hits > 0:
                matches.append((-hits, skill.name, skill))
        matches.sort()
        return [skill for _, _, skill in matches[: self._max_prompt_skills]]

    def skills_context(self, text: str) -> str:
        """Render the matching skills as a guidance block, empty if none match."""
        selected = self.select_for_query(text)
        if not selected:
            return ""
        rendered: list[str] = [
            "Domain procedures for this request. Follow them where they apply.",
        ]
        for skill in selected:
            body = skill.body
            if len(body) > self._max_body_chars:
                body = body[: self._max_body_chars] + _TRUNCATION_NOTE
            rendered.append(
                f"[{skill.name}] (v{skill.version}) — {skill.description}\n{body}"
            )
        return "\n\n".join(rendered)

    def status(self) -> dict[str, object]:
        return {
            "loaded": len(self._catalog.skills),
            "warnings_count": len(self._catalog.warnings),
            "warnings": list(self._catalog.warnings),
            "names": [skill.name for skill in self._catalog.skills],
            "categories": sorted({skill.category for skill in self._catalog.skills}),
        }


__all__ = ["SkillService", "SkillRegistry", "Skill", "SkillCatalog"]
