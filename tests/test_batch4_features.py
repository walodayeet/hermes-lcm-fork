"""Focused tests for batch-4 features: session teleportation / portable
session state (feature I) and cross-session mail between parallel sessions
(feature J).

Mirrors the batch-1/2/3 pattern: real LCMEngine(s) over a tmp HERMES_HOME /
tmp SQLite stores, no network or model calls (assertion publishing uses the
deterministic ``parse_assertion_extraction`` path already used by the
assertion-lifecycle tests).
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from hermes_lcm.assertion_extraction import parse_assertion_extraction
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.portable_session import export_session, import_session
from hermes_lcm.rules_registry import add_rule, get_rules
from hermes_lcm.session_mail import list_mail, read_mail, send_mail


def _engine(tmp_path, dbname, session_id, **overrides):
    cfg = LCMConfig(database_path=str(tmp_path / dbname), **overrides)
    engine = LCMEngine(config=cfg, hermes_home=str(tmp_path / "hermes"))
    engine._session_id = session_id
    return engine


def _wire(snapshot, quote, *, predicate="test.topic", value=None, kind="fact"):
    start = snapshot.content.index(quote)
    value = value or quote
    return {
        "source_span_start": start,
        "source_span_end": start + len(quote),
        "source_quote": quote,
        "subject_key": "user:self",
        "subject_resolution": "self",
        "predicate_key": predicate,
        "object_value": value,
        "value_text": str(value),
        "kind": kind,
        "polarity": "positive",
        "strength": None,
        "scope_key": "",
        "event_at": None,
        "valid_from": None,
        "valid_to": None,
        "confidence": 1.0,
    }


def _publish_assertion(engine, store_id, content, quote):
    snapshot = engine._assertions.snapshot_source(store_id)
    payload = {
        "schema_version": 1,
        "source_store_id": snapshot.store_id,
        "source_content_sha256": snapshot.content_sha256,
        "assertions": [_wire(snapshot, quote)],
        "relations": [],
    }
    extraction = parse_assertion_extraction(snapshot, payload, store=engine._assertions)
    engine._assertions.publish_source(
        snapshot, extraction.assertions, relations=extraction.relations
    )


def _counts(engine):
    conn = engine._store._conn
    has = lambda table: conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None
    return {
        "messages": conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
        "fts": conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0],
        "rules": (
            conn.execute("SELECT COUNT(*) FROM lcm_rules").fetchone()[0]
            if has("lcm_rules")
            else 0
        ),
        "assertions": (
            conn.execute("SELECT COUNT(*) FROM lcm_assertions").fetchone()[0]
            if has("lcm_assertions")
            else 0
        ),
    }


# -- Feature I: session portability -----------------------------------------


def test_config_defaults_and_env_for_portability(monkeypatch):
    config = LCMConfig()
    assert config.session_portability_enabled is False
    assert config.session_portable_output_path == ""
    assert config.session_mail_enabled is False
    assert config.session_mail_dir == ""

    monkeypatch.setenv("LCM_SESSION_PORTABILITY_ENABLED", "true")
    monkeypatch.setenv("LCM_SESSION_PORTABLE_OUTPUT_PATH", "/tmp/lcm-bundles")
    monkeypatch.setenv("LCM_SESSION_MAIL_ENABLED", "1")
    monkeypatch.setenv("LCM_SESSION_MAIL_DIR", "/tmp/lcm-mail-test")
    config = LCMConfig.from_env()
    assert config.session_portability_enabled is True
    assert config.session_portable_output_path == "/tmp/lcm-bundles"
    assert config.session_mail_enabled is True
    assert config.session_mail_dir == "/tmp/lcm-mail-test"


def test_portability_tools_are_registered(tmp_path):
    engine = _engine(tmp_path, "tool.db", "tool-session")
    try:
        names = {schema["name"] for schema in engine.get_tool_schemas()}
        assert {"lcm_session_export", "lcm_session_import"}.issubset(names)
    finally:
        engine._store.close()


def test_export_import_roundtrip_preserves_messages_rules_assertions(tmp_path):
    bundle_dir = tmp_path / "bundles"
    A = _engine(
        tmp_path, "a.db", "alpha",
        session_portability_enabled=True,
        assertions_enabled=True,
    )
    try:
        ids = [
            A._store.append("alpha", {"role": "user", "content": f"message number {i} about teleportation"})
            for i in range(3)
        ]
        assert add_rule(A, session_id="alpha", rule_text="always cite the bundle path")["ok"]
        # second session on A must never leak into the bundle
        A._store.append("other", {"role": "user", "content": "secret other session message"})
        _publish_assertion(A, ids[0], "message number 0 about teleportation", "teleportation")
        A._store.commit()

        export = export_session(A, session_id="alpha", output_path=str(bundle_dir))
        assert export["ok"], export
        bundle_path = export["bundle_path"]
        assert bundle_dir.exists()
        assert export["counts"]["messages"] == 3
        assert export["counts"]["rules"] == 1
        assert export["counts"]["assertions"] == 1

        manifest_path = Path(export["manifest_path"])
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["session_id"] == "alpha"
        assert manifest["messages_count"] == 3
        assert manifest["rules_count"] == 1
        assert manifest["assertions_count"] == 1
        assert manifest["store_schema_version"] == 5

        # bundle is a standalone single-file session store
        bconn = sqlite3.connect(bundle_path)
        try:
            assert bconn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 3
            assert bconn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id='other'"
            ).fetchone()[0] == 0  # no leak
            assert bconn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0] == 3
            assert bconn.execute("SELECT COUNT(*) FROM lcm_rules").fetchone()[0] == 1
            assert bconn.execute("SELECT COUNT(*) FROM lcm_assertions").fetchone()[0] == 1
        finally:
            bconn.close()

        B = _engine(
            tmp_path, "b.db", "beta", session_portability_enabled=True
        )
        try:
            imported = import_session(B, bundle_path=bundle_path)
            assert imported["ok"], imported
            assert imported["session_id"] == "alpha"
            counts = _counts(B)
            assert counts["messages"] == 3
            assert counts["fts"] == 3
            assert counts["rules"] == 1
            assert counts["assertions"] == 1
            rules = get_rules(B, session_id="alpha")
            assert [r["rule_text"] for r in rules] == ["always cite the bundle path"]

            # smoke: recall + status across the imported session
            recall = json.loads(B.handle_tool_call("lcm_recall", {"query": "teleportation"}))
            assert recall.get("total_results", 0) >= 1
            assert recall["hits"][0]["session_id"] == "alpha"
            status = json.loads(B.handle_tool_call("lcm_status", {}))
            assert status.get("session_id") in ("beta", "alpha")
        finally:
            B._store.close()
    finally:
        A._store.close()


def test_import_refused_when_session_exists_and_overwrite_replaces(tmp_path):
    bundle_dir = tmp_path / "bundles"
    A = _engine(tmp_path, "a.db", "alpha", session_portability_enabled=True)
    try:
        A._store.append("alpha", {"role": "user", "content": "first version"})
        add_rule(A, session_id="alpha", rule_text="v1 rule")
        A._store.commit()
        export = export_session(A, session_id="alpha", output_path=str(bundle_dir))
        assert export["ok"]

        B = _engine(tmp_path, "b.db", "beta", session_portability_enabled=True)
        try:
            assert import_session(B, bundle_path=export["bundle_path"])["ok"]

            # same session again -> refused without overwrite
            refused = import_session(B, bundle_path=export["bundle_path"])
            assert refused["ok"] is False
            assert "already exists" in refused["error"]

            # evolve session in A and re-export
            A._store.append("alpha", {"role": "user", "content": "second version"})
            add_rule(A, session_id="alpha", rule_text="v2 rule")
            A._store.commit()
            export2 = export_session(A, session_id="alpha", output_path=str(bundle_dir))
            assert export2["ok"]
            assert export2["counts"]["messages"] == 2

            # overwrite replaces old rows instead of duplicating
            replaced = import_session(
                B, bundle_path=export2["bundle_path"], overwrite=True
            )
            assert replaced["ok"], replaced
            counts = _counts(B)
            assert counts["messages"] == 2
            rules = get_rules(B, session_id="alpha")
            assert {r["rule_text"] for r in rules} == {"v1 rule", "v2 rule"}
        finally:
            B._store.close()
    finally:
        A._store.close()


def test_overwrite_with_assertions_does_not_duplicate(tmp_path):
    """Regression: overwrite must delete old assertion rows (keyed by
    source_store_id) before re-inserting, or UNIQUE constraint fires."""
    bundle_dir = tmp_path / "bundles"
    A = _engine(
        tmp_path, "a.db", "alpha",
        session_portability_enabled=True,
        assertions_enabled=True,
    )
    try:
        store_id = A._store.append(
            "alpha", {"role": "user", "content": "decision about teleportation"}
        )
        _publish_assertion(A, store_id, "decision about teleportation", "teleportation")
        A._store.commit()
        export = export_session(A, session_id="alpha", output_path=str(bundle_dir))
        assert export["ok"] and export["counts"]["assertions"] == 1

        B = _engine(
            tmp_path, "b.db", "beta",
            session_portability_enabled=True,
            assertions_enabled=True,
        )
        try:
            assert import_session(B, bundle_path=export["bundle_path"])["ok"]
            assert _counts(B)["assertions"] == 1
            replaced = import_session(
                B, bundle_path=export["bundle_path"], overwrite=True
            )
            assert replaced["ok"], replaced
            assert _counts(B)["assertions"] == 1
        finally:
            B._store.close()
    finally:
        A._store.close()


def test_export_import_gated_by_config(tmp_path):
    A = _engine(tmp_path, "a.db", "alpha")  # portability disabled
    try:
        A._store.append("alpha", {"role": "user", "content": "hello"})
        A._store.commit()
        export = export_session(A, session_id="alpha", output_path=str(tmp_path / "x"))
        assert export["ok"] is False
        assert export.get("disabled") is True

        tool_result = json.loads(A.handle_tool_call(
            "lcm_session_export", {"session_id": "alpha"}
        ))
        assert tool_result["ok"] is False
        assert tool_result.get("disabled") is True
    finally:
        A._store.close()


def test_import_rejects_newer_schema_bundle(tmp_path):
    from hermes_lcm.db_bootstrap import SCHEMA_VERSION

    bundle_path = tmp_path / "future.sqlite3"
    conn = sqlite3.connect(str(bundle_path))
    try:
        conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute(
            "INSERT INTO metadata (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION + 1),),
        )
        conn.execute("CREATE TABLE messages (store_id INTEGER PRIMARY KEY, session_id TEXT)")
        conn.commit()
    finally:
        conn.close()

    B = _engine(tmp_path, "b.db", "beta", session_portability_enabled=True)
    try:
        result = import_session(B, bundle_path=str(bundle_path))
        assert result["ok"] is False
        assert "newer" in result["error"]
    finally:
        B._store.close()


# -- Feature J: cross-session mail ------------------------------------------


def _mail_pair(tmp_path):
    mail_dir = tmp_path / "lcm-mail"
    A = _engine(
        tmp_path, "a.db", "session-a",
        session_mail_enabled=True,
        session_mail_dir=str(mail_dir),
    )
    B = _engine(
        tmp_path, "b.db", "session-b",
        session_mail_enabled=True,
        session_mail_dir=str(mail_dir),
    )
    return A, B


def test_mail_send_read_delivers_and_removes(tmp_path):
    A, B = _mail_pair(tmp_path)
    try:
        sent = A.handle_tool_call(
            "lcm_mail_send",
            {"to_session": "session-b", "subject": "handoff", "body": "pick up the bundle"},
        )
        result = json.loads(sent)
        assert result["ok"] is True
        assert result["message"]["from_session"] == "session-a"
        assert result["message"]["to_session"] == "session-b"
        assert Path(result["file"]).exists()

        # delivered to session-b: message arrives, file removed (delete-on-read)
        read1 = json.loads(B.handle_tool_call("lcm_mail_read", {}))
        assert read1["ok"] is True
        assert read1["delivered"] == 1
        assert read1["messages"][0]["subject"] == "handoff"
        assert read1["messages"][0]["body"] == "pick up the bundle"
        assert read1["messages"][0]["from_session"] == "session-a"

        # second read sees nothing new
        read2 = json.loads(B.handle_tool_call("lcm_mail_read", {}))
        assert read2["delivered"] == 0
        assert read2["messages"] == []

        # sending engine's own inbox does not see it (addressed to B only)
        read_a = json.loads(A.handle_tool_call("lcm_mail_read", {}))
        assert read_a["delivered"] == 0
    finally:
        A._store.close()
        B._store.close()


def test_mail_from_session_filter(tmp_path):
    A, B = _mail_pair(tmp_path)
    try:
        send_mail(A, to_session="session-b", subject="one", body="first")
        # a second sender C leaves a note for B too
        C = _engine(
            tmp_path, "c.db", "session-c",
            session_mail_enabled=True,
            session_mail_dir=str(tmp_path / "lcm-mail"),
        )
        try:
            send_mail(C, to_session="session-b", subject="two", body="second")
            assert list_mail(B)["total"] == 2

            filtered = read_mail(B, from_session="session-a")
            assert filtered["ok"] is True
            assert filtered["delivered"] == 1
            assert filtered["messages"][0]["from_session"] == "session-a"
            assert [m["subject"] for m in filtered["messages"]] == ["one"]

            # C's note is still in the drop
            assert list_mail(B)["total"] == 1
            remaining = list_mail(B)["messages"][0]
            assert remaining["from_session"] == "session-c"
        finally:
            C._store.close()
    finally:
        A._store.close()
        B._store.close()


def test_mail_gated_by_config(tmp_path):
    A = _engine(tmp_path, "a.db", "session-a")  # mail disabled
    try:
        result = json.loads(A.handle_tool_call(
            "lcm_mail_send", {"to_session": "b", "subject": "x", "body": "y"}
        ))
        assert result["ok"] is False
        assert result.get("disabled") is True
        result = json.loads(A.handle_tool_call("lcm_mail_read", {}))
        assert result["ok"] is False
        assert result.get("disabled") is True
    finally:
        A._store.close()