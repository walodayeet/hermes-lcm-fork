"""Pre-compaction checkpoint files for the LCM engine (batch-1 feature C).

A per-session handoff file written once, ahead of auto-compaction, when
assembly pressure first crosses ``checkpoint_pressure_ratio``. The file
carries a fixed header (timestamp, session, pressure, fresh-tail pointer)
and a mutable "checkpoint notes" section that the model can rewrite via the
``lcm_checkpoint`` tool (action=write). Pure file I/O: never touches the
store, DAG, or provider requests.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_CHECKPOINT_DIRNAME = "lcm-checkpoints"
_NOTES_START = "<!-- lcm-checkpoint-notes-start -->"
_NOTES_END = "<!-- lcm-checkpoint-notes-end -->"


def _safe_session_id(session_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(session_id or "unknown")).strip("_")
    return (safe or "unknown")[:120]


def checkpoint_dir(config, hermes_home: str = "") -> Path:
    """Resolve the checkpoint directory like extraction_output_path does."""
    configured = getattr(config, "checkpoint_output_path", "") or ""
    if configured:
        return Path(configured).expanduser()
    base = Path(hermes_home).expanduser() if hermes_home else Path("~/.hermes").expanduser()
    return base / _CHECKPOINT_DIRNAME


def checkpoint_file_path(config, hermes_home: str = "", session_id: str = "") -> Path:
    """Per-session checkpoint file path (<session_id>.md)."""
    return checkpoint_dir(config, hermes_home) / f"{_safe_session_id(session_id)}.md"


def _render_file(
    *,
    session_id: str,
    pressure_ratio: float,
    fresh_tail_pointer: int,
    note_text: str,
) -> str:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return (
        f"# LCM pre-compaction checkpoint — {timestamp}\n"
        f"\n"
        f"- session_id: {session_id}\n"
        f"- written_at_utc: {timestamp}\n"
        f"- pressure_ratio: {pressure_ratio:.4f}\n"
        f"- fresh_tail_pointer_message_index: {fresh_tail_pointer}\n"
        f"- checkpoint_for: pre-compaction handoff (state + mistakes log)\n"
        f"\n"
        f"{_NOTES_START}\n"
        f"{note_text.strip()}\n"
        f"{_NOTES_END}\n"
    )


def write_pre_compaction_checkpoint(
    engine,
    *,
    pressure_ratio: float,
    fresh_tail_pointer: int,
) -> dict[str, Any]:
    """Write the checkpoint file once; subsequent calls report already_exists.

    Never raises — failures are logged and reported in the result dict so the
    compaction path stays non-blocking.
    """
    config = getattr(engine, "_config", None)
    hermes_home = getattr(engine, "_hermes_home", "") or ""
    session_id = str(getattr(engine, "_session_id", "") or "")
    try:
        path = checkpoint_file_path(config, hermes_home, session_id)
        if path.exists():
            return {"written": False, "already_exists": True, "path": str(path)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            _render_file(
                session_id=session_id,
                pressure_ratio=float(pressure_ratio or 0.0),
                fresh_tail_pointer=int(fresh_tail_pointer or 0),
                note_text="(no notes yet)",
            ),
            encoding="utf-8",
        )
        logger.info("LCM pre-compaction checkpoint written to %s", path)
        return {"written": True, "already_exists": False, "path": str(path)}
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("LCM pre-compaction checkpoint write failed (non-blocking): %s", exc)
        return {"written": False, "already_exists": False, "error": str(exc), "path": ""}


def read_checkpoint_file(engine) -> dict[str, Any]:
    """Return the checkpoint file contents for the engine's current session."""
    config = getattr(engine, "_config", None)
    hermes_home = getattr(engine, "_hermes_home", "") or ""
    session_id = str(getattr(engine, "_session_id", "") or "")
    path = checkpoint_file_path(config, hermes_home, session_id)
    if not path.exists():
        return {"exists": False, "path": str(path), "content": ""}
    try:
        return {"exists": True, "path": str(path), "content": path.read_text(encoding="utf-8")}
    except Exception as exc:  # pragma: no cover - defensive
        return {"exists": False, "path": str(path), "content": "", "error": str(exc)}


def update_checkpoint_note(engine, note: str) -> dict[str, Any]:
    """Replace the mutable notes section of the checkpoint file (create if missing)."""
    config = getattr(engine, "_config", None)
    hermes_home = getattr(engine, "_hermes_home", "") or ""
    session_id = str(getattr(engine, "_session_id", "") or "")
    path = checkpoint_file_path(config, hermes_home, session_id)
    try:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                _render_file(
                    session_id=session_id,
                    pressure_ratio=0.0,
                    fresh_tail_pointer=0,
                    note_text="",
                ),
                encoding="utf-8",
            )
        text = path.read_text(encoding="utf-8")
        start = text.find(_NOTES_START)
        end = text.find(_NOTES_END)
        if start == -1 or end == -1:
            return {"updated": False, "path": str(path), "error": "checkpoint notes markers missing"}
        body = text[: start + len(_NOTES_START)].rstrip() + "\n"
        body += str(note or "").strip() + "\n"
        body += _NOTES_END + "\n"
        path.write_text(body, encoding="utf-8")
        return {"updated": True, "path": str(path), "note_chars": len(str(note or ""))}
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("LCM checkpoint note update failed: %s", exc)
        return {"updated": False, "path": str(path), "error": str(exc)}