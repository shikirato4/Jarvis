"""Second Brain workspace convention (AGENTS.md, _context, _raw read-only, _research)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_WRITE_ACTION_KEYWORDS = (
    "write",
    "edit",
    "delete",
    "remove",
    "unlink",
    "rename",
    "move",
    "patch",
    "append",
    "overwrite",
    "create",
)

_PATH_ARG_KEYS = ("path", "file_path", "target", "target_path", "destination", "dst")


class SecondBrainService:
    """Grounds Jarvis in a structured notes workspace while enforcing `_raw/` as strictly read-only."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root).resolve(strict=False)
        self._cache_key: tuple[float, float] | None = None
        self._cached_context: str = ""

    @property
    def root(self) -> Path:
        return self._root

    @property
    def agents_md(self) -> Path:
        return self._root / "AGENTS.md"

    @property
    def context_index_md(self) -> Path:
        return self._root / "_context" / "index.md"

    @property
    def raw_dir(self) -> Path:
        return self._root / "_raw"

    @property
    def research_dir(self) -> Path:
        return self._root / "_research"

    def ensure_layout(self) -> None:
        """Create missing Second Brain folders and a starter AGENTS.md without overwriting files."""
        (self._root / "_context").mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.research_dir.mkdir(parents=True, exist_ok=True)
        if not self.agents_md.exists():
            self.agents_md.write_text(
                "# AGENTS.md\n\n"
                "- Lee `_context/index.md` primero.\n"
                "- Cita `_raw/`, nunca lo modifiques (solo lectura).\n"
                "- Guarda reportes y salidas en `_research/`.\n",
                encoding="utf-8",
            )
        if not self.context_index_md.exists():
            self.context_index_md.write_text(
                "# Context Index\n\nAgrega aqui enlaces y resumenes clave de tu conocimiento.\n",
                encoding="utf-8",
            )

    def is_raw_protected_path(self, candidate: Path | str) -> bool:
        """Return True if ``candidate`` points to ``_raw`` or any path inside ``_raw/``."""
        raw_str = str(candidate).strip()
        if not raw_str:
            return False
        path = Path(raw_str)
        if not path.is_absolute():
            path = self._root / path
        resolved = path.resolve(strict=False)
        raw_root = self.raw_dir.resolve(strict=False)
        return resolved == raw_root or raw_root in resolved.parents

    def assert_writable(self, candidate: Path | str) -> None:
        if self.is_raw_protected_path(candidate):
            raise PermissionError(
                f"Path '{candidate}' is inside read-only Second Brain '_raw/' directory."
            )

    def pre_tool_call_guard(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """PluginHookBus handler that blocks any write/edit/delete tool targeting `_raw/`."""
        action = str(event.get("action") or "").casefold()
        if not any(keyword in action for keyword in _WRITE_ACTION_KEYWORDS):
            return None
        arguments = event.get("arguments")
        if not isinstance(arguments, dict):
            return None
        for key in _PATH_ARG_KEYS:
            value = arguments.get(key)
            if isinstance(value, str) and self.is_raw_protected_path(value):
                return {
                    "block": True,
                    "reason": (
                        f"Second Brain guard: '{value}' is inside read-only '_raw/' "
                        f"and cannot be modified by '{action}'."
                    ),
                }
        return None

    def session_context(self, *, max_chars: int = 2_400) -> str:
        """Read AGENTS.md and _context/index.md with mtime caching for prefix-cache stability."""
        agents_mtime = self.agents_md.stat().st_mtime if self.agents_md.is_file() else -1.0
        ctx_mtime = (
            self.context_index_md.stat().st_mtime if self.context_index_md.is_file() else -1.0
        )
        key = (agents_mtime, ctx_mtime)
        if self._cache_key == key:
            return self._cached_context[:max_chars]

        parts: list[str] = []
        if self.agents_md.is_file():
            text = self.agents_md.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                parts.append(f"[SECOND BRAIN — AGENTS.md]\n{text}")
        if self.context_index_md.is_file():
            text = self.context_index_md.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                parts.append(f"[SECOND BRAIN — _context/index.md]\n{text}")
        combined = "\n\n".join(parts)
        self._cache_key = key
        self._cached_context = combined
        return combined[:max_chars]

    def status(self) -> dict[str, Any]:
        return {
            "root": str(self._root),
            "agents_md_present": self.agents_md.is_file(),
            "context_index_present": self.context_index_md.is_file(),
            "raw_dir_present": self.raw_dir.is_dir(),
            "research_dir_present": self.research_dir.is_dir(),
            "raw_read_only": True,
        }


__all__ = ["SecondBrainService"]
