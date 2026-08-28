"""Standing-rules registry (batch-2 feature D).

Rules survive compaction: they live in their OWN ``lcm_rules`` table, never
in the summary DAG, so a compaction pass cannot collapse or evict them. The
assembly seam appends a compact "standing rules" block (capped at 8 rules)
when the feature is enabled; an empty registry injects nothing.

The table is created idempotently by :func:`ensure_rules_tables` in
db_bootstrap (mirroring the rollup style), so a disabled install stays at
the base schema.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from typing import Any, Optional

from .db_bootstrap import ensure_rules_tables

logger = logging.getLogger(__name__)

# Max rules injected into the assembly-time standing-rules block.
_INJECTION_RULE_CAP = 8

# lcm_rules column order (SELECT * consumers). The shared store connection
# does not set row_factory=sqlite3.Row, so rows come back as plain tuples.
_RULE_COLUMNS = (
    "session_id",
    "rule_id",
    "rule_text",
    "source_message_id",
    "added_at",
    "updated_at",
    "status",
)


def _connection(engine) -> Optional[sqlite3.Connection]:
    conn = getattr(getattr(engine, "_store", None), "_conn", None)
    return conn if conn is not None else None


def _ensure_connection(engine) -> Optional[sqlite3.Connection]:
    """Return the store connection, creating the table if the store is bound.

    The rules table is lazily created via the same idempotent bootstrap the
    rollup/assertion stores use, so a database opened before this feature
    existed gains the table on first rule write.
    """
    conn = _connection(engine)
    if conn is not None:
        ensure_rules_tables(conn)
    return conn


def add_rule(engine, *, session_id: str, rule_text: str, source_message_id: Optional[int] = None) -> dict[str, Any]:
    """Add a standing rule for ``session_id``. Returns the new row as a dict."""
    conn = _ensure_connection(engine)
    if conn is None:
        return {"ok": False, "error": "LCM store not bound"}
    text = str(rule_text or "").strip()
    if not text:
        return {"ok": False, "error": "rule_text must be a non-empty string"}
    sid = str(session_id or "")
    if not sid:
        return {"ok": False, "error": "session_id must be a non-empty string"}

    cap = int(getattr(getattr(engine, "_config", None), "rules_registry_session_cap", 64) or 64)
    now = time.time()
    try:
        with conn:
            active = conn.execute(
                "SELECT COUNT(*) FROM lcm_rules WHERE session_id = ? AND status = 'active'",
                (sid,),
            ).fetchone()
            if active and int(active[0]) >= max(1, cap):
                return {
                    "ok": False,
                    "error": f"active rule cap ({cap}) reached for session",
                    "cap": cap,
                }
            cur = conn.execute(
                "INSERT INTO lcm_rules (session_id, rule_text, source_message_id, added_at, updated_at, status)"
                " VALUES (?, ?, ?, ?, ?, 'active')",
                (sid, text, source_message_id, now, now),
            )
            return {
                "ok": True,
                "rule": _row_to_dict(conn.execute(
                    "SELECT * FROM lcm_rules WHERE rule_id = ?",
                    (cur.lastrowid,),
                ).fetchone()),
            }
    except sqlite3.Error as exc:
        logger.warning("lcm_rules add failed: %s", exc)
        return {"ok": False, "error": str(exc)}


def get_rules(engine, *, session_id: str = "", include_inactive: bool = False) -> list[dict[str, Any]]:
    """Return rules for ``session_id`` (all sessions when empty), newest first."""
    conn = _connection(engine)
    if conn is None:
        return []
    try:
        if session_id:
            rows = conn.execute(
                "SELECT * FROM lcm_rules WHERE session_id = ?"
                + ("" if include_inactive else " AND status = 'active'")
                + " ORDER BY rule_id DESC",
                (session_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM lcm_rules"
                + ("" if include_inactive else " WHERE status = 'active'")
                + " ORDER BY rule_id DESC",
            ).fetchall()
        return [_row_to_dict(r) for r in rows]
    except sqlite3.Error as exc:
        logger.warning("lcm_rules list failed: %s", exc)
        return []


def update_rule(engine, *, rule_id: int, rule_text: str) -> dict[str, Any]:
    """Replace the text of one active rule."""
    conn = _ensure_connection(engine)
    if conn is None:
        return {"ok": False, "error": "LCM store not bound"}
    text = str(rule_text or "").strip()
    if not text:
        return {"ok": False, "error": "rule_text must be a non-empty string"}
    try:
        with conn:
            cur = conn.execute(
                "UPDATE lcm_rules SET rule_text = ?, updated_at = ?"
                " WHERE rule_id = ? AND status = 'active'",
                (text, time.time(), rule_id),
            )
            if cur.rowcount == 0:
                return {"ok": False, "error": f"no active rule with rule_id={rule_id}"}
            return {
                "ok": True,
                "rule": _row_to_dict(conn.execute(
                    "SELECT * FROM lcm_rules WHERE rule_id = ?",
                    (rule_id,),
                ).fetchone()),
            }
    except sqlite3.Error as exc:
        logger.warning("lcm_rules update failed: %s", exc)
        return {"ok": False, "error": str(exc)}


def invalidate_rule(engine, *, rule_id: int) -> dict[str, Any]:
    """Mark a rule inactive (soft delete; row stays for audit)."""
    conn = _ensure_connection(engine)
    if conn is None:
        return {"ok": False, "error": "LCM store not bound"}
    try:
        with conn:
            cur = conn.execute(
                "UPDATE lcm_rules SET status = 'inactive', updated_at = ?"
                " WHERE rule_id = ? AND status = 'active'",
                (time.time(), rule_id),
            )
            if cur.rowcount == 0:
                return {"ok": False, "error": f"no active rule with rule_id={rule_id}"}
            return {"ok": True, "rule_id": rule_id, "status": "inactive"}
    except sqlite3.Error as exc:
        logger.warning("lcm_rules invalidate failed: %s", exc)
        return {"ok": False, "error": str(exc)}


def get_rules_summary(engine, *, session_id: str = "") -> dict[str, Any]:
    """Compact summary: count + active rules for the injection block."""
    rules = get_rules(engine, session_id=session_id)
    active = [r for r in rules if r.get("status") == "active"]
    return {
        "enabled": bool(getattr(getattr(engine, "_config", None), "rules_registry_enabled", True)),
        "count": len(active),
        "rules": active,
    }


def render_rules_block(engine, *, session_id: str = "") -> Optional[dict[str, Any]]:
    """Render the assembly-time standing-rules block, or None when empty.

    Returns ``{"role": ..., "content": ...}``-shaped dict WITHOUT the role;
    the caller supplies the role (summary_role) so the block matches the
    assembly prefix placement. Content is wrapped in <standing-rules> so it is
    stripped before ingest and never re-enters the lossless store.
    """
    config = getattr(engine, "_config", None)
    if not getattr(config, "rules_registry_enabled", False):
        return None
    rules = get_rules(engine, session_id=session_id)
    active = [r for r in rules if r.get("status") == "active"][:_INJECTION_RULE_CAP]
    if not active:
        return None
    lines = []
    for rule in active:
        text = (rule.get("rule_text") or "").strip().replace("\n", " ")
        if not text:
            continue
        lines.append(f"- {text}")
    if not lines:
        return None
    header = "Standing rules (persist across compaction — follow unless superseded):"
    body = "\n".join([header, *lines])
    return {"content": f"<standing-rules>\n{body}\n</standing-rules>"}


def _row_to_dict(row) -> dict[str, Any]:
    if row is None:
        return {}
    d: dict[str, Any] = dict(zip(_RULE_COLUMNS, row))
    d["rule_id"] = int(d.get("rule_id", 0))
    return d
