from __future__ import annotations

from pathlib import Path

from .models import Skill, SkillCatalog

_REQUIRED_KEYS = ("name", "description")
_KNOWN_KEYS = frozenset({"name", "description", "category", "triggers", "requires", "version"})


class SkillRegistry:
    """Loads skills from ``*.md`` files or ``<dir>/SKILL.md`` folders with strict frontmatter.

    Format::

        ---
        name: research-web
        description: Investigacion web con validacion de citas
        category: research
        triggers: investiga, research, fuentes
        requires: web, research
        version: 2
        ---
        Body of the procedure...

    Files missing frontmatter, carrying unknown keys, or missing required
    keys are skipped with a warning instead of aborting the whole catalog.
    """

    def load_directory(self, directory: Path) -> SkillCatalog:
        directory = Path(directory)
        if not directory.exists() or not directory.is_dir():
            name = str(directory)
            return SkillCatalog(
                warnings=(f"skills directory not found: {name}",),
            )
        candidates: list[Path] = []
        for child in sorted(directory.iterdir()):
            if child.is_dir():
                skill_md = child / "SKILL.md"
                if skill_md.is_file():
                    candidates.append(skill_md)
        candidates.extend(sorted(directory.glob("*.md")))

        skills: list[Skill] = []
        seen_names: set[str] = set()
        warnings: list[str] = []
        for path in candidates:
            label = (
                f"{path.parent.name}/{path.name}"
                if path.parent != directory
                else path.name
            )
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as exc:
                warnings.append(f"skill unreadable '{label}': {exc}")
                continue
            skill = self._parse(label, text, warnings)
            if skill is not None:
                key = skill.name.casefold()
                if key in seen_names:
                    warnings.append(
                        f"skill '{label}' skipped: duplicate skill name '{skill.name}'"
                    )
                    continue
                seen_names.add(key)
                skills.append(skill)
        return SkillCatalog(skills=tuple(skills), warnings=tuple(warnings))

    def _parse(
        self, filename: str, text: str, warnings: list[str]
    ) -> Skill | None:
        lines = text.splitlines()
        if not lines or lines[0].strip() != "---":
            warnings.append(f"skill '{filename}' skipped: missing frontmatter block")
            return None
        metadata: dict[str, str] = {}
        end = None
        for index in range(1, len(lines)):
            line = lines[index].strip()
            if line == "---":
                end = index
                break
            if not line:
                continue
            if ":" not in line:
                warnings.append(
                    f"skill '{filename}' skipped: malformed frontmatter line '{line}'"
                )
                return None
            key, _, value = line.partition(":")
            metadata[key.strip().casefold()] = value.strip()
        if end is None:
            warnings.append(f"skill '{filename}' skipped: unterminated frontmatter")
            return None
        unknown = sorted(set(metadata) - _KNOWN_KEYS)
        if unknown:
            warnings.append(
                f"skill '{filename}' skipped: unknown frontmatter keys {unknown}"
            )
            return None
        for required in _REQUIRED_KEYS:
            if not metadata.get(required):
                warnings.append(
                    f"skill '{filename}' skipped: missing required key '{required}'"
                )
                return None
        body = "\n".join(lines[end + 1 :]).strip()
        if not body:
            warnings.append(f"skill '{filename}' skipped: empty body")
            return None
        triggers = tuple(
            trigger.strip()
            for trigger in metadata.get("triggers", "").split(",")
            if trigger.strip()
        )
        required_families = tuple(
            family.strip().casefold()
            for family in metadata.get("requires", "").split(",")
            if family.strip()
        )
        category = (metadata.get("category") or "general").strip() or "general"
        try:
            version = int(metadata.get("version") or 1)
        except ValueError:
            warnings.append(
                f"skill '{filename}' skipped: version must be an integer"
            )
            return None
        return Skill(
            name=metadata["name"],
            description=metadata["description"],
            category=category,
            triggers=triggers,
            required_families=required_families,
            version=version,
            body=body,
        )
