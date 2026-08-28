"""Session teleportation / portable session state (batch-4 feature I).

A portable session bundle is a single SQLite file carrying every row that
belongs to ONE session ``session_id`` — the lossless message store, the
summary DAG, the standing-rules registry, the per-session slice of the
bi-temporal assertion ledger, and the conversation-scoped lifecycle rows —
plus a sidecar ``session.json`` manifest. The bundle is loadable on any
machine running a schema-compatible hermes-lcm build, so a session can be
teleported between Hermes homes (Claude-Code-``/teleport``-style portability,
but for the *memory side*: the lossless store travels with the session).

Implementation notes (ponytail):

* Export builds a fresh SQLite file, replays the source ``sqlite_master`` DDL
  (tables, indexes, triggers, FTS virtual tables), then copies rows for the
  target session only. FTS5 shadow tables are deliberately NOT copied — the
  external-content FTS indexes (``messages_fts`` / ``nodes_fts``) are
  maintained by triggers on ``messages`` / ``summary_nodes``, so plain inserts
  into the content tables rebuild them in the bundle.
* Assertion rows are session-scoped indirectly through ``source_store_id``
  (a ``messages.store_id``), so the copy filters them by the session's message
  ids. ``lcm_lifecycle_state`` is conversation-scoped, so it is filtered by
  the session ids and by the conversations the session's messages reference.
* Import attaches the bundle read-only and INSERT-SELECTs rows into the live
  DB, preserving primary keys (store_id / node_id / rule_id) — AUTOINCREMENT
  sequences bump automatically. A session that already exists is refused
  unless ``overwrite=True`` (delete-then-insert within one transaction).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .db_bootstrap import (
    SCHEMA_VERSION,
    ensure_assertion_tables,
    ensure_rules_tables,
    get_schema_version,
)
from .maintenance import flush_engine_connections
from .runtime_identity import _plugin_metadata

logger = logging.getLogger(__name__)

# Tables carrying a session_id column — copied row-for-row for the session.
# Order matters: messages first (assertion + lifecycle filters depend on the
# session's store ids).
_SESSION_SCOPED_TABLES: Tuple[Tuple[str, str], ...] = (
    ("messages", "session_id"),
    ("summary_nodes", "session_id"),
    ("lcm_rules", "session_id"),
)

# Conversation-scoped lifecycle rows: included when the row names the session
# directly or belongs to one of the session's conversations.
_LIFECYCLE_TABLE = "lcm_lifecycle_state"

# Assertion ledger rows are keyed by a 64-char hash; they are included when
# their source_store_id references one of the session's messages.
_ASSERTION_TABLES = ("lcm_assertion_sources", "lcm_assertions", "lcm_assertion_relations")

# Schema bookkeeping copied verbatim so the bundle opens in any build.
_GLOBAL_TABLES = ("metadata", "lcm_migration_state")

# FTS shadow/internal tables must never be copied — triggers rebuild them.
_FTS_PREFIXES = ("messages_fts", "nodes_fts")

_DEFAULT_OUTPUT_DIR = os.path.expanduser("~/.hermes/lcm-sessions/")


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        is not None
    )


def _bundle_stem(session_id: str, timestamp: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in session_id)
    return f"lcm-session-{safe}-{timestamp}"


def _manifest_path_for(bundle_path: Path) -> Path:
    return bundle_path.with_suffix(".json")


def _write_manifest(
    bundle_path: Path,
    session_id: str,
    counts: Dict[str, int],
    schema_version: int,
) -> Path:
    manifest = {
        "session_id": session_id,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "hermes_lcm_version": _plugin_metadata().get("version", ""),
        "store_schema_version": schema_version,
        "rules_count": counts.get("rules", 0),
        "assertions_count": counts.get("assertions", 0),
        "messages_count": counts.get("messages", 0),
        "summary_nodes_count": counts.get("summary_nodes", 0),
    }
    manifest_path = _manifest_path_for(bundle_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest_path


def _read_manifest(bundle_path: Path) -> Optional[Dict[str, Any]]:
    path = _manifest_path_for(bundle_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _replay_schema(src: sqlite3.Connection, dst_conn: sqlite3.Connection) -> None:
    """Recreate the source schema (tables, indexes, triggers, FTS) in the bundle.

    FTS *virtual tables* are recreated from their CREATE VIRTUAL TABLE DDL
    (which also recreates the shadow tables); shadow-table rows are skipped.
    """
    rows = src.execute(
        "SELECT name, type, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY rowid"
    ).fetchall()
    for name, _type, sql in rows:
        if name == "sqlite_sequence":
            continue
        if name.startswith(_FTS_PREFIXES) and "CREATE VIRTUAL TABLE" not in sql:
            continue
        dst_conn.execute(sql)


def _copy_global(src: sqlite3.Connection, dst_conn: sqlite3.Connection) -> None:
    for table in _GLOBAL_TABLES:
        if not _table_exists(src, table):
            continue
        _copy_rows(src, dst_conn, table, "1 = 1", ())


def _copy_rows(src: sqlite3.Connection, dst_conn: sqlite3.Connection, table: str, where: str, args: tuple) -> int:
    """Copy columns-by-name from ``src.<table>`` into ``dst_conn.<table>``.

    Rows stream cursor-to-executemany (no ATTACH, no second connection to the
    live DB — the source connection takes only shared locks, mirroring
    ``maintenance.backup_database``'s read path). Column lists come from the
    source schema; the destination bundle replays the source DDL first so they
    always match.
    """
    cols = [r[1] for r in src.execute(f"PRAGMA table_info({table})")]
    col_list = ", ".join(cols)
    placeholders = ", ".join("?" for _ in cols)
    cur = src.execute(
        f"SELECT {col_list} FROM {table} WHERE {where}", args
    )
    total = 0
    while True:
        batch = cur.fetchmany(500)
        if not batch:
            break
        dst_conn.executemany(
            f"INSERT INTO {table} ({col_list}) VALUES ({placeholders})", batch
        )
        total += len(batch)
    return total


def _copy_session_rows(src: sqlite3.Connection, dst_conn: sqlite3.Connection, session_id: str) -> Dict[str, int]:
    """Copy every row belonging to ``session_id`` from ``src`` into the bundle."""
    counts: Dict[str, int] = {}

    counts["messages"] = (
        _copy_rows(src, dst_conn, "messages", "session_id = ?", (session_id,))
        if _table_exists(src, "messages")
        else 0
    )
    counts["summary_nodes"] = (
        _copy_rows(src, dst_conn, "summary_nodes", "session_id = ?", (session_id,))
        if _table_exists(src, "summary_nodes")
        else 0
    )
    counts["rules"] = (
        _copy_rows(src, dst_conn, "lcm_rules", "session_id = ?", (session_id,))
        if _table_exists(src, "lcm_rules")
        else 0
    )

    counts["lifecycle"] = 0
    if _table_exists(src, _LIFECYCLE_TABLE):
        counts["lifecycle"] = _copy_rows(
            src,
            dst_conn,
            _LIFECYCLE_TABLE,
            "current_session_id = ? OR last_finalized_session_id = ? OR "
            "conversation_id IN (SELECT DISTINCT conversation_id FROM "
            "(SELECT conversation_id FROM messages WHERE session_id = ?))",
            (session_id, session_id, session_id),
        )

    counts["assertions"] = 0
    if _table_exists(src, "lcm_assertions") and src.execute(
        "SELECT 1 FROM messages WHERE session_id = ? LIMIT 1", (session_id,)
    ).fetchone():
        for table in _ASSERTION_TABLES:
            if not _table_exists(src, table):
                continue
            n = _copy_rows(
                src,
                dst_conn,
                table,
                "source_store_id IN (SELECT store_id FROM messages WHERE session_id = ?)",
                (session_id,),
            )
            if table == "lcm_assertions":
                counts["assertions"] = n
    return counts


def export_session(
    engine,
    *,
    session_id: str = "",
    output_path: str = "",
) -> Dict[str, Any]:
    """Export one session's lossless LCM state to a portable SQLite bundle.

    Returns ``{"ok": True, "bundle_path": ..., "manifest_path": ...,
    "session_id": ..., "counts": {...}}`` or an error dict. The bundle is the
    single SQLite file; the sidecar ``session.json`` carries the manifest.
    """
    try:
        sid = str(session_id or "").strip() or engine.current_session_id
    except Exception as exc:  # engine without a session binding
        return {"ok": False, "error": f"cannot resolve session_id: {exc}"}
    if not sid:
        return {"ok": False, "error": "no session_id given and engine has no current session"}

    if not getattr(engine._config, "session_portability_enabled", False):
        return {
            "ok": False,
            "disabled": True,
            "error": "session_portability is disabled (config session_portability_enabled=false)",
        }

    db_path = Path(engine._store.db_path)
    if not db_path.exists():
        return {"ok": False, "db_path": str(db_path), "error": "database file does not exist"}

    out_dir = Path(
        str(output_path or "").strip()
        or getattr(engine._config, "session_portable_output_path", "")
        or _DEFAULT_OUTPUT_DIR
    )
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"ok": False, "error": f"cannot create output dir {out_dir}: {exc}"}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle_path = out_dir / f"{_bundle_stem(sid, timestamp)}.sqlite3"
    tmp_bundle = bundle_path.with_name(f"{bundle_path.name}.tmp-{os.getpid()}")

    try:
        flush_engine_connections(engine)
        src = sqlite3.connect(str(db_path))
        try:
            schema_version = get_schema_version(src)
            dst_conn = sqlite3.connect(str(tmp_bundle))
            try:
                _replay_schema(src, dst_conn)
                counts = _copy_session_rows(src, dst_conn, sid)
                _copy_global(src, dst_conn)
                dst_conn.commit()
            except Exception:
                dst_conn.rollback()
                raise
            finally:
                dst_conn.close()
        finally:
            src.close()

        os.replace(tmp_bundle, bundle_path)
        counts.setdefault("rules", 0)
        counts.setdefault("assertions", 0)
        counts.setdefault("messages", 0)
        counts.setdefault("summary_nodes", 0)
        manifest_path = _write_manifest(bundle_path, sid, counts, schema_version)
        return {
            "ok": True,
            "session_id": sid,
            "bundle_path": str(bundle_path),
            "manifest_path": str(manifest_path),
            "bundle_size": bundle_path.stat().st_size,
            "schema_version": schema_version,
            "counts": counts,
        }
    except (OSError, sqlite3.Error) as exc:
        for p in (tmp_bundle, bundle_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        return {"ok": False, "error": f"lcm session export failed: {exc}"}


def _live_has_session(conn: sqlite3.Connection, session_id: str) -> bool:
    for table, col in _SESSION_SCOPED_TABLES:
        if not _table_exists(conn, table):
            continue
        if conn.execute(
            f"SELECT 1 FROM {table} WHERE {col} = ? LIMIT 1", (session_id,)
        ).fetchone():
            return True
    return False


def _delete_session_rows(conn: sqlite3.Connection, session_id: str) -> None:
    """Delete the session's rows from the live store (overwrite path).

    FTS delete triggers fire on messages/summary_nodes deletes, keeping the
    external-content indexes coherent. The assertion ledger is keyed by
    ``source_store_id``, so its store ids are collected BEFORE messages go.
    """
    store_ids: list[int] = []
    if _table_exists(conn, "messages"):
        store_ids = [r[0] for r in conn.execute(
            "SELECT store_id FROM messages WHERE session_id = ?", (session_id,)
        )]
    for table, col in _SESSION_SCOPED_TABLES:
        if _table_exists(conn, table):
            conn.execute(f"DELETE FROM {table} WHERE {col} = ?", (session_id,))
    if _table_exists(conn, _LIFECYCLE_TABLE):
        conn.execute(
            f"DELETE FROM {_LIFECYCLE_TABLE} WHERE current_session_id = ? OR "
            "last_finalized_session_id = ?",
            (session_id, session_id),
        )
    if _table_exists(conn, "lcm_assertions"):
        for table in _ASSERTION_TABLES:
            if not _table_exists(conn, table) or not store_ids:
                continue
            conn.execute(
                f"DELETE FROM {table} WHERE source_store_id IN ({','.join('?' * len(store_ids))})",
                store_ids,
            )


def import_session(
    engine,
    *,
    bundle_path: str,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Restore a portable session bundle into the live LCM store.

    Refuses an existing session unless ``overwrite=True`` (delete-then-insert
    inside one transaction). Primary-key collisions with other sessions are
    refused; the result reports per-table row counts.
    """
    if not getattr(engine._config, "session_portability_enabled", False):
        return {
            "ok": False,
            "disabled": True,
            "error": "session_portability is disabled (config session_portability_enabled=false)",
        }

    bundle = Path(str(bundle_path or ""))
    if not bundle.exists():
        return {"ok": False, "error": f"bundle not found: {bundle}"}
    if not bundle.is_file():
        return {"ok": False, "error": f"bundle path is not a file: {bundle}"}

    manifest = _read_manifest(bundle)
    try:
        bconn = sqlite3.connect(str(bundle))
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"cannot open bundle: {exc}"}
    try:
        if not _table_exists(bconn, "metadata"):
            return {"ok": False, "error": "bundle is not an LCM session bundle (no metadata table)"}
        bundle_schema_version = get_schema_version(bconn)
        if bundle_schema_version > SCHEMA_VERSION:
            return {
                "ok": False,
                "error": (
                    f"bundle schema_version {bundle_schema_version} is newer than "
                    f"this build ({SCHEMA_VERSION}); refusing import"
                ),
            }
        if not _table_exists(bconn, "messages"):
            return {"ok": False, "error": "bundle has no messages table; not a session bundle"}
        if manifest is not None:
            session_id = str(manifest.get("session_id") or "")
            if not session_id:
                return {"ok": False, "error": "bundle manifest has no session_id"}
        else:
            row = bconn.execute("SELECT session_id FROM messages LIMIT 1").fetchone()
            if row is None:
                return {"ok": False, "error": "bundle contains no messages; nothing to import"}
            session_id = str(row[0])

        live = getattr(engine._store, "_conn", None)
        if live is None:
            return {"ok": False, "error": "LCM store not bound"}

        if _live_has_session(live, session_id) and not overwrite:
            return {
                "ok": False,
                "error": f"session '{session_id}' already exists in this store (use overwrite=True to replace)",
                "session_id": session_id,
                "overwrite": False,
            }

        try:
            with live:
                if overwrite:
                    _delete_session_rows(live, session_id)

                # Primary-key collision guard against OTHER sessions' rows:
                # bundle pks for the session must not exist under another session.
                for table, col in _SESSION_SCOPED_TABLES:
                    if not _table_exists(bconn, table) or not _table_exists(live, table):
                        continue
                    pk_cols = [r[1] for r in live.execute(f"PRAGMA table_info({table})") if r[5]]
                    if not pk_cols:
                        continue
                    pks = tuple(
                        r[0]
                        for r in bconn.execute(
                            f"SELECT {pk_cols[0]} FROM {table} WHERE {col} = ?",
                            (session_id,),
                        )
                    )
                    if not pks:
                        continue
                    for pk in pk_cols:
                        row = live.execute(
                            f"SELECT 1 FROM {table} WHERE {pk} IN ({','.join('?' * len(pks))}) "
                            f"AND {col} != ? LIMIT 1",
                            (*pks, session_id),
                        ).fetchone()
                        if row:
                            return {
                                "ok": False,
                                "error": (
                                    f"import would collide on {table}.{pk} with a row "
                                    "belonging to a different session"
                                ),
                                "table": table,
                                "session_id": session_id,
                            }

                # Opt-in feature tables may not exist in a fresh live store;
                # create them (idempotently) when the bundle carries rows.
                if not _table_exists(live, "lcm_rules") and _table_exists(bconn, "lcm_rules"):
                    ensure_rules_tables(live)
                if not _table_exists(live, "lcm_assertions") and _table_exists(bconn, "lcm_assertions"):
                    ensure_assertion_tables(live)

                counts = {
                    table: _copy_rows(bconn, live, table, f"{col} = ?", (session_id,))
                    if _table_exists(bconn, table) and _table_exists(live, table)
                    else 0
                    for table, col in _SESSION_SCOPED_TABLES
                }
                if _table_exists(bconn, _LIFECYCLE_TABLE) and _table_exists(live, _LIFECYCLE_TABLE):
                    counts["lifecycle"] = _copy_rows(
                        bconn,
                        live,
                        _LIFECYCLE_TABLE,
                        "current_session_id = ? OR last_finalized_session_id = ? OR "
                        "conversation_id IN (SELECT DISTINCT conversation_id FROM "
                        "(SELECT conversation_id FROM messages WHERE session_id = ?))",
                        (session_id, session_id, session_id),
                    )
                counts["assertions"] = 0
                if _table_exists(bconn, "lcm_assertions") and _table_exists(live, "lcm_assertions"):
                    for table in _ASSERTION_TABLES:
                        if not _table_exists(bconn, table) or not _table_exists(live, table):
                            continue
                        n = _copy_rows(
                            bconn,
                            live,
                            table,
                            "source_store_id IN (SELECT store_id FROM messages WHERE session_id = ?)",
                            (session_id,),
                        )
                        if table == "lcm_assertions":
                            counts["assertions"] = n
        except sqlite3.Error as exc:
            live.rollback()
            return {
                "ok": False,
                "error": f"lcm session import failed: {exc}",
                "session_id": session_id,
            }
    finally:
        bconn.close()

    counts.setdefault("messages", 0)
    counts.setdefault("summary_nodes", 0)
    counts.setdefault("rules", 0)
    counts.setdefault("lifecycle", 0)
    counts.setdefault("assertions", 0)
    return {
        "ok": True,
        "session_id": session_id,
        "overwrite": bool(overwrite),
        "schema_version": bundle_schema_version,
        "manifest": manifest,
        "counts": counts,
    }