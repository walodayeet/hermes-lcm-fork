"""Typed memory files (batch-2 feature E).

File-based (markdown, NOT db) durable memory: one directory per type
(user / feedback / project / reference), one ``<slug>.md`` entry per memory,
plus an ``INDEX.md`` with one line per entry. The boot seam injects a capped
index into assembly so typed memory survives compaction trivially — the
files are not part of the summary DAG.

Every entry gets YAML-ish frontmatter (type, title, created, updated,
slug); ``body`` is the free-form markdown. Writes are atomic (temp + rename)
so a crash never leaves a half-written entry. The index is regenerated from
the directory on every write and on render.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

VALID_TYPES = ("user", "feedback", "project", "reference")
_INDEX_NAME = "INDEX.md"


def memory_root(config, hermes_home: str = "") -> Path:
    """Resolve the typed-memory root like extraction_output_path does."""
    configured = getattr(config, "typed_memory_output_path", "") or ""
    if configured:
        return Path(configured).expanduser()
    base = Path(hermes_home).expanduser() if hermes_home else Path("~/.hermes").expanduser()
    return base / "lcm-typed-memory"


def _slugify(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(title or "").strip().lower())
    slug = slug.strip("-.")
    return (slug or "entry")[:80]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _entry_path(root: Path, mtype: str, slug: str) -> Path:
    return root / mtype / f"{slug}.md"


def _render_entry(*, mtype: str, title: str, body: str, slug: str, created: str) -> str:
    return (
        f"---\n"
        f"type: {mtype}\n"
        f"title: {title}\n"
        f"slug: {slug}\n"
        f"created: {created}\n"
        f"updated: {_now_iso()}\n"
        f"---\n"
        f"\n"
        f"{body.strip()}\n"
    )


def _parse_frontmatter(content: str) -> tuple[dict[str, str], str]:
    """Minimal frontmatter reader: ``---`` block then body."""
    meta: dict[str, str] = {}
    body = content
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            for line in parts[1].splitlines():
                if ":" in line:
                    key, _, value = line.partition(":")
                    meta[key.strip()] = value.strip()
            body = parts[2].strip()
    return meta, body


def _ensure_root(root: Path, mtype: str) -> Path:
    dir_path = root / mtype
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def _write_index(root: Path, limit: int) -> Path:
    """Regenerate INDEX.md: one line per entry (all types), newest first."""
    lines: list[str] = []
    for mtype in VALID_TYPES:
        type_dir = root / mtype
        if not type_dir.exists():
            continue
        for path in sorted(type_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                meta, _ = _parse_frontmatter(path.read_text(encoding="utf-8"))
            except OSError:
                continue
            title = meta.get("title") or path.stem
            lines.append(f"- [{mtype}] {title} ({path.name})")
    index_path = root / _INDEX_NAME
    index_path.write_text("\n".join(lines[:max(1, limit)]) + "\n", encoding="utf-8")
    return index_path


def add_entry(engine, *, mtype: str, title: str, body: str) -> dict[str, Any]:
    """Add (or overwrite) a typed memory entry. Returns entry + index info."""
    config = getattr(engine, "_config", None)
    mtype = str(mtype or "").strip().lower()
    if mtype not in VALID_TYPES:
        return {"ok": False, "error": f"type must be one of {', '.join(VALID_TYPES)}"}
    title = str(title or "").strip()
    body = str(body or "").strip()
    if not title or not body:
        return {"ok": False, "error": "title and body must be non-empty strings"}

    root = memory_root(config, getattr(engine, "_hermes_home", "") or "")
    slug = _slugify(title)
    try:
        _ensure_root(root, mtype)
        entry = _entry_path(root, mtype, slug)
        created = _now_iso()
        existing = entry.read_text(encoding="utf-8") if entry.exists() else ""
        if existing:
            meta, _ = _parse_frontmatter(existing)
            created = meta.get("created") or created
        content = _render_entry(mtype=mtype, title=title, body=body, slug=slug, created=created)
        tmp = entry.with_suffix(".md.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(entry)
        limit = int(getattr(config, "typed_memory_index_lines", 24) or 24)
        index_path = _write_index(root, limit)
        return {
            "ok": True,
            "slug": slug,
            "type": mtype,
            "path": str(entry),
            "created": created,
            "updated": True if existing else False,
            "index_path": str(index_path),
        }
    except OSError as exc:
        logger.warning("typed memory add failed: %s", exc)
        return {"ok": False, "error": str(exc)}


def update_entry(engine, *, mtype: str, slug: str, body: str) -> dict[str, Any]:
    """Replace the body of an existing entry (keeps title/created)."""
    config = getattr(engine, "_config", None)
    mtype = str(mtype or "").strip().lower()
    if mtype not in VALID_TYPES:
        return {"ok": False, "error": f"type must be one of {', '.join(VALID_TYPES)}"}
    body = str(body or "").strip()
    if not body:
        return {"ok": False, "error": "body must be a non-empty string"}
    root = memory_root(config, getattr(engine, "_hermes_home", "") or "")
    entry = _entry_path(root, mtype, slug)
    if not entry.exists():
        return {"ok": False, "error": f"no entry {slug}.md under type '{mtype}'"}
    try:
        existing = entry.read_text(encoding="utf-8")
        meta, _ = _parse_frontmatter(existing)
        title = meta.get("title") or slug
        created = meta.get("created") or _now_iso()
        content = _render_entry(mtype=mtype, title=title, body=body, slug=slug, created=created)
        tmp = entry.with_suffix(".md.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(entry)
        limit = int(getattr(config, "typed_memory_index_lines", 24) or 24)
        _write_index(root, limit)
        return {"ok": True, "slug": slug, "type": mtype, "path": str(entry)}
    except OSError as exc:
        logger.warning("typed memory update failed: %s", exc)
        return {"ok": False, "error": str(exc)}


def get_entry(engine, *, slug: str, mtype: str = "") -> dict[str, Any]:
    """Read one entry. Searches all types when ``mtype`` is empty."""
    config = getattr(engine, "_config", None)
    slug = str(slug or "").strip()
    if not slug:
        return {"ok": False, "error": "slug must be a non-empty string"}
    root = memory_root(config, getattr(engine, "_hermes_home", "") or "")
    types = [mtype] if mtype in VALID_TYPES else list(VALID_TYPES)
    for t in types:
        entry = _entry_path(root, t, slug)
        if entry.exists():
            try:
                content = entry.read_text(encoding="utf-8")
            except OSError as exc:
                return {"ok": False, "error": str(exc)}
            meta, body = _parse_frontmatter(content)
            return {"ok": True, "slug": slug, "type": t, "title": meta.get("title", ""), "body": body}
    return {"ok": False, "error": f"no entry with slug '{slug}'"}


def list_index(engine, *, mtype: str = "") -> dict[str, Any]:
    """List entries (all types, or one type). Returns parsed index lines."""
    config = getattr(engine, "_config", None)
    root = memory_root(config, getattr(engine, "_hermes_home", "") or "")
    types = [mtype] if mtype in VALID_TYPES else list(VALID_TYPES)
    entries: list[dict[str, str]] = []
    for t in types:
        type_dir = root / t
        if not type_dir.exists():
            continue
        for path in sorted(type_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                meta, _ = _parse_frontmatter(path.read_text(encoding="utf-8"))
            except OSError:
                continue
            entries.append({
                "type": t,
                "title": meta.get("title") or path.stem,
                "slug": path.stem,
                "file": path.name,
            })
    return {"ok": True, "count": len(entries), "entries": entries}


def render_index(engine, *, limit: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Render the boot-injection index block, or None when no entries.

    Returns ``{"content": ...}`` without role; caller supplies the role.
    Wrapped in <typed-memory-index> so it is stripped before ingest.
    """
    config = getattr(engine, "_config", None)
    if not getattr(config, "typed_memory_enabled", False):
        return None
    limit = int(limit) if limit is not None and limit > 0 else int(
        getattr(config, "typed_memory_index_lines", 24) or 24
    )
    data = list_index(engine)
    entries = data.get("entries", [])
    if not entries:
        return None
    lines = []
    for entry in entries[:limit]:
        lines.append(f"- [{entry['type']}] {entry['title']} ({entry['file']})")
    header = "Typed memory index (persistent notes — context only):"
    body = "\n".join([header, *lines])
    return {"content": f"<typed-memory-index>\n{body}\n</typed-memory-index>"}
