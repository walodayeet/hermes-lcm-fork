"""Backup and rotate maintenance operations for the LCM store.

These are the data-layer maintenance primitives behind ``/lcm backup`` and
``/lcm rotate``: they flush the engine's SQLite connections and snapshot the
store to a timestamped or rolling backup file. They are pure functions that
take the engine so the command layer (``command.py``) keeps only the text
formatting, and the store/dag/lifecycle connection handling lives in one place.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any

from .checkpoint import checkpoint_dir
from .db_bootstrap import ensure_file_checksum_tables
from .externalize import get_large_output_storage_dir

logger = logging.getLogger(__name__)


def _sha256_of_file(path: Path, size: int) -> str:
    """Hash a file's bytes in bounded chunks. ``size`` is passed for symmetry
    with the audit loop and to avoid re-stat."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def record_file_checksum(conn, path: str, sha256: str, size: int, mtime: float) -> None:
    """Upsert one file's indexed checksum row (batch-2 feature F)."""
    ensure_file_checksum_tables(conn)
    conn.execute(
        "INSERT INTO lcm_file_checksums (path, sha256, size, mtime, updated_at)"
        " VALUES (?, ?, ?, ?, ?)"
        " ON CONFLICT(path) DO UPDATE SET"
        " sha256 = excluded.sha256, size = excluded.size,"
        " mtime = excluded.mtime, updated_at = excluded.updated_at",
        (str(path), sha256, int(size), float(mtime), datetime.now().timestamp()),
    )


def file_changed_since_index(conn, path: str, sha256: str, size: int, mtime: float) -> bool:
    """Return True when the file's content/stat no longer matches the index.

    Read-only on the source file. A missing row counts as changed (not yet
    indexed); any mismatch in sha256/size/mtime counts as changed.
    """
    ensure_file_checksum_tables(conn)
    row = conn.execute(
        "SELECT sha256, size, mtime FROM lcm_file_checksums WHERE path = ?",
        (str(path),),
    ).fetchone()
    if row is None:
        return True
    return not (
        row[0] == sha256
        and int(row[1]) == int(size)
        and abs(float(row[2]) - float(mtime)) < 1e-6
    )


def flush_engine_connections(engine) -> None:
    """Commit pending writes on every SQLite connection the engine owns.

    Shared by ``backup_database`` (timestamped backup) and
    ``rotate_backup_database`` (rolling backup) so the connection-flush
    contract stays in one place.
    """
    engine._store.commit()
    engine._dag._conn.commit()
    lifecycle_conn = getattr(getattr(engine, "_lifecycle", None), "_conn", None)
    if lifecycle_conn is not None:
        lifecycle_conn.commit()
    assertion_store = getattr(engine, "_assertions", None)
    if assertion_store is not None:
        # AssertionStore owns a multi-statement publication transaction. Its
        # lock-taking API must serialize this flush with publish_source() so a
        # backup cannot commit a half-written receipt behind the publisher.
        assertion_store.commit()
    query_views = getattr(engine, "_query_views", None)
    if query_views is not None:
        query_views.commit()


def backup_database(engine) -> dict[str, Any]:
    db_path = Path(engine._store.db_path)
    if not db_path.exists():
        return {
            "ok": False,
            "db_path": db_path,
            "error": "database file does not exist",
        }

    backup_dir = engine.backup_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"{db_path.stem}-{timestamp}.sqlite3"

    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        flush_engine_connections(engine)

        dest = sqlite3.connect(str(backup_path))
        try:
            engine._store.backup(dest)
        finally:
            dest.close()
    except (OSError, sqlite3.Error) as exc:
        return {
            "ok": False,
            "db_path": db_path,
            "error": str(exc),
        }

    backup_size = backup_path.stat().st_size if backup_path.exists() else 0
    return {
        "ok": True,
        "db_path": db_path,
        "backup_path": backup_path,
        "backup_size": backup_size,
    }


def rotate_backup_database(engine) -> dict[str, Any]:
    """Write a rolling rotate-latest SQLite snapshot of the LCM store.

    Atomic via tmp-then-rename so the slot is never half-written. Unlike
    ``backup_database`` which produces timestamped files, this overwrites a
    single rolling slot so disk usage stays bounded across repeated rotates.
    """
    db_path = Path(engine._store.db_path)
    if not db_path.exists():
        return {
            "ok": False,
            "db_path": db_path,
            "error": "database file does not exist",
        }

    backup_path = engine.rotate_backup_path()
    backup_dir = backup_path.parent
    tmp_path = backup_path.with_name(backup_path.name + ".tmp")

    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        flush_engine_connections(engine)

        if tmp_path.exists():
            tmp_path.unlink()
        dest = sqlite3.connect(str(tmp_path))
        try:
            engine._store.backup(dest)
        finally:
            dest.close()
        # Atomic replace so the rolling slot is never half-written.
        tmp_path.replace(backup_path)
    except (OSError, sqlite3.Error) as exc:
        # Best-effort cleanup of the tmp file if something failed midway.
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return {
            "ok": False,
            "db_path": db_path,
            "backup_path": backup_path,
            "error": str(exc),
        }

    backup_size = backup_path.stat().st_size if backup_path.exists() else 0
    return {
        "ok": True,
        "db_path": db_path,
        "backup_path": backup_path,
        "backup_size": backup_size,
    }


def _extraction_output_dir(engine) -> Path:
    config = getattr(engine, "_config", None)
    configured = getattr(config, "extraction_output_path", "") or ""
    if configured:
        return Path(configured).expanduser()
    base = (
        Path(getattr(engine, "_hermes_home", "")).expanduser()
        if getattr(engine, "_hermes_home", "")
        else Path("~/.hermes").expanduser()
    )
    return base / "lcm-extractions"


def _assertion_sources_presence(engine) -> dict[str, Any]:
    """Best-effort lcm_assertion_sources coverage for the audit.

    Assertion rows reference messages by store id, not file paths, so a
    per-file "referenced" check is unavailable; the audit reports table
    presence + row count and skips per-file reference flagging with a note.
    """
    store = getattr(engine, "_store", None)
    if store is None:
        return {
            "available": False,
            "note": "assertion store unavailable; per-file reference check skipped",
            "rows": 0,
        }
    try:
        conn = store.connection
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_assertion_sources'"
        ).fetchone()
        if not has_table:
            return {
                "available": False,
                "note": "lcm_assertion_sources table not materialized; per-file reference check skipped",
                "rows": 0,
            }
        rows = int(conn.execute("SELECT COUNT(*) FROM lcm_assertion_sources").fetchone()[0])
        return {
            "available": True,
            "note": "assertion rows reference store ids, not file paths; per-file reference flagging unavailable by schema",
            "rows": rows,
        }
    except Exception as exc:
        return {
            "available": False,
            "note": f"assertion source query failed; per-file reference check skipped: {exc}",
            "rows": 0,
        }


def audit_stale_context_files(engine, *, stale_days: int | None = None) -> dict[str, Any]:
    """Read-only audit of LCM-managed context files (batch-1 feature B).

    Scans the large-output externalization dir, the pre-compaction extraction
    dir, and the pre-compaction checkpoint dir, reporting per-file path, mtime,
    bytes, and age; flags files older than ``stale_days`` (default from config
    ``stale_context_days``). Never deletes or modifies anything.
    """
    config = getattr(engine, "_config", None)
    if stale_days is None:
        stale_days = int(getattr(config, "stale_context_days", 30) or 30)
    hermes_home = getattr(engine, "_hermes_home", "") or ""

    directories: list[tuple[str, Path]] = []
    try:
        directories.append(
            (
                "externalized_outputs",
                get_large_output_storage_dir(config, hermes_home, create=False),
            )
        )
    except Exception:
        pass
    directories.append(("extractions", _extraction_output_dir(engine)))
    try:
        directories.append(("checkpoints", checkpoint_dir(config, hermes_home)))
    except Exception:
        pass

    files: list[dict[str, Any]] = []
    checksum_enabled = bool(getattr(config, "checksum_staleness_enabled", True))
    checksum_max_bytes = int(getattr(config, "checksum_max_bytes", 1_000_000) or 0)
    checksum_conn = None
    if checksum_enabled:
        try:
            checksum_conn = getattr(engine, "_store", None).connection
        except Exception:
            checksum_conn = None
    checksum_changed_total = 0
    checksum_skipped_total = 0
    for kind, directory in directories:
        if not directory.exists():
            continue
        try:
            entries = sorted(
                (p for p in directory.rglob("*") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
            )
        except OSError:
            continue
        for path in entries:
            try:
                stat = path.stat()
            except OSError:
                continue
            age_days = (datetime.now().timestamp() - stat.st_mtime) / 86400.0
            file_info: dict[str, Any] = {
                "path": str(path),
                "kind": kind,
                "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                "bytes": stat.st_size,
                "age_days": round(age_days, 2),
                "stale": age_days > max(0, stale_days),
                "checksum_changed": False,
                "checksum_skipped": False,
            }
            # Batch-2 feature F: content-level staleness. Read-only on the
            # source file; only the index row in lcm.db is written.
            if checksum_conn is not None:
                try:
                    ensure_file_checksum_tables(checksum_conn)
                    if stat.st_size > checksum_max_bytes > 0:
                        file_info["checksum_skipped"] = True
                        checksum_skipped_total += 1
                    else:
                        sha256 = _sha256_of_file(path, stat.st_size)
                        changed = file_changed_since_index(
                            checksum_conn, str(path), sha256, stat.st_size, stat.st_mtime
                        )
                        file_info["checksum_changed"] = changed
                        if changed:
                            checksum_changed_total += 1
                        record_file_checksum(
                            checksum_conn, str(path), sha256, stat.st_size, stat.st_mtime
                        )
                except sqlite3.Error as exc:
                    logger.warning("checksum audit failed for %s: %s", path, exc)
                    file_info["checksum_error"] = str(exc)
            files.append(file_info)

    stale_files = [f for f in files if f["stale"]]
    return {
        "ok": True,
        "stale_context_days": stale_days,
        "scanned_directories": [str(p) for _, p in directories],
        "files": files,
        "stale_count": len(stale_files),
        "total_count": len(files),
        "stale_files": stale_files,
        "checksum_changed_count": checksum_changed_total,
        "checksum_skipped_count": checksum_skipped_total,
        "assertion_sources": _assertion_sources_presence(engine),
    }
