"""Cross-session messaging between parallel sessions (batch-4 feature J).

A lightweight, file-per-message mail-drop: one session leaves a JSON note a
different (parallel) session picks up later. Deliberately tiny — this is a
mailbox, not a transport: files live in ``session_mail_dir`` (auto:
``~/.hermes/lcm-mail/``), each file is one message with a deterministic
``<ts>_<from>_<n>.json`` filename, and reading is delete-on-read (the
simplest possible inbox semantics).

Session identity is the engine's current session id (``engine._session_id``).
Sending does not require the recipient to exist — it is a drop, and the
recipient may not even be running on this machine yet (portable by design:
the mail dir can be synced with the session bundle).
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_MAIL_DIR = os.path.expanduser("~/.hermes/lcm-mail/")

_MESSAGE_FIELDS = ("from_session", "to_session", "sent_at", "subject", "body", "ack")


def _mail_dir(engine) -> Path:
    configured = str(
        getattr(engine._config, "session_mail_dir", "") or ""
    ).strip()
    return Path(configured or _DEFAULT_MAIL_DIR)


def _current_session(engine) -> str:
    sid = getattr(engine, "_session_id", None) or engine.current_session_id
    if not sid:
        raise ValueError("engine has no current session id (_session_id is empty)")
    return str(sid)


def _filename(sent_ns: int, from_session: str, seq: int) -> str:
    safe_from = "".join(
        c if c.isalnum() or c in "-_." else "_" for c in from_session
    )
    return f"{sent_ns}_{safe_from}_{seq}.json"


def _next_seq(mail_dir: Path, sent_ns: int, from_session: str) -> int:
    prefix = f"{sent_ns}_{from_session}_"
    n = 0
    for p in mail_dir.glob("*.json"):
        if p.name.startswith(prefix):
            try:
                n = max(n, int(p.name[len(prefix) : -len(".json")]))
            except ValueError:
                continue
    return n + 1


def _iter_messages(mail_dir: Path) -> List[Dict[str, Any]]:
    """Read every mail file (oldest first by filename ordering)."""
    messages: List[Dict[str, Any]] = []
    for path in sorted(mail_dir.glob("*.json")):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("lcm mail: unreadable file %s: %s", path, exc)
            continue
        data["_file"] = str(path)
        messages.append(data)
    return messages


def send_mail(engine, *, to_session: str, subject: str, body: str) -> Dict[str, Any]:
    """Leave one JSON message for ``to_session`` in the mail drop.

    Returns ``{"ok": True, "file": ..., "message": {...}}`` or an error dict.
    """
    try:
        from_session = _current_session(engine)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    to = str(to_session or "").strip()
    if not to:
        return {"ok": False, "error": "to_session must be a non-empty string"}
    subj = str(subject or "").strip()
    body_text = "" if body is None else str(body)

    mail_dir = _mail_dir(engine)
    try:
        mail_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"ok": False, "error": f"cannot create mail dir {mail_dir}: {exc}"}

    sent_ns = time.time_ns()
    seq = _next_seq(mail_dir, sent_ns, from_session)
    filename = _filename(sent_ns, from_session, seq)
    message = {
        "from_session": from_session,
        "to_session": to,
        "sent_at": datetime.now(timezone.utc).isoformat(),
        "subject": subj,
        "body": body_text,
        "ack": False,
    }
    path = mail_dir / filename
    tmp_path = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        tmp_path.write_text(
            json.dumps(message, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except OSError as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return {"ok": False, "error": f"cannot write mail file: {exc}"}

    return {"ok": True, "file": str(path), "message": message}


def read_mail(engine, *, from_session: str = "") -> Dict[str, Any]:
    """Deliver the current session's inbox: messages addressed to it.

    Delete-on-read: delivered messages are removed from the drop, so a second
    read returns only messages that arrived in between. Returns
    ``{"ok": True, "messages": [...], "delivered": n}`` — each message carries
    ``from_session`` / ``to_session`` / ``sent_at`` / ``subject`` / ``body``.
    """
    try:
        me = _current_session(engine)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    mail_dir = _mail_dir(engine)
    if not mail_dir.exists():
        return {"ok": True, "messages": [], "delivered": 0}

    frm = str(from_session or "").strip()
    inbox: List[Dict[str, Any]] = []
    for message in _iter_messages(mail_dir):
        if message.get("to_session") != me:
            continue
        if frm and message.get("from_session") != frm:
            continue
        inbox.append(message)
        try:
            Path(message["_file"]).unlink()
        except OSError as exc:
            logger.warning("lcm mail: failed to remove delivered %s: %s", message["_file"], exc)

    for message in inbox:
        message.pop("_file", None)
    return {"ok": True, "messages": inbox, "delivered": len(inbox)}


def list_mail(engine, *, to_session: str = "") -> Dict[str, Any]:
    """List mail files in the drop (all destinations when ``to_session`` is empty).

    Read-only — never removes files. Returns ``{"ok": True, "messages": [...],
    "total": n}``.
    """
    mail_dir = _mail_dir(engine)
    if not mail_dir.exists():
        return {"ok": True, "messages": [], "total": 0}

    to = str(to_session or "").strip()
    seen: List[Dict[str, Any]] = []
    for message in _iter_messages(mail_dir):
        if to and message.get("to_session") != to:
            continue
        message.pop("_file", None)
        seen.append(message)
    return {"ok": True, "messages": seen, "total": len(seen)}