"""Focused tests for batch-3 features: intake gate (feature G) and
bi-temporal assertion history (feature H).

Mirrors the batch-1/2 pattern: real LCMEngine / AssertionStore over a tmp
HERMES_HOME, no network or model calls (model seams are monkeypatched).
"""

from __future__ import annotations

import copy
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

import hermes_lcm.engine as engine_module
from hermes_lcm import intake_gate as gate_module
from hermes_lcm.assertion_state import (
    query_assertion_asof,
    query_assertion_history,
)
from hermes_lcm.assertion_store import (
    AssertionCandidate,
    AssertionRelationCandidate,
    AssertionStore,
)
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import (
    LCMEngine,
    _ASSERTION_EXTRACTION_PROCESS_SLOT,
)
from hermes_lcm.rules_registry import get_rules
from hermes_lcm.store import MessageStore
from hermes_lcm.tools import (
    lcm_assertion_history,
    lcm_memory_add,
    lcm_rule_add,
)

# -- Feature G: intake gate --------------------------------------------------


def test_config_defaults_for_intake_gate():
    config = LCMConfig()
    assert config.intake_gate_enabled is False
    assert config.intake_gate_model == ""
    assert config.intake_gate_prompt == ""


def test_config_env_overrides_for_intake_gate(monkeypatch):
    monkeypatch.setenv("LCM_INTAKE_GATE_ENABLED", "true")
    monkeypatch.setenv("LCM_INTAKE_GATE_MODEL", "gate-model")
    monkeypatch.setenv("LCM_INTAKE_GATE_PROMPT", "custom gate prompt")
    config = LCMConfig.from_env()
    assert config.intake_gate_enabled is True
    assert config.intake_gate_model == "gate-model"
    assert config.intake_gate_prompt == "custom gate prompt"


def _gate_rule_engine(tmp_path, **overrides):
    config = LCMConfig(database_path=str(tmp_path / "gate.db"), **overrides)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    engine._session_id = "gate-session"
    return engine


def test_gate_disabled_write_proceeds_without_model_call(tmp_path, monkeypatch):
    model_calls: list[str] = []

    def _model_spy(prompt, model, timeout_seconds=15.0):
        model_calls.append(str(prompt))
        return "YES"

    monkeypatch.setattr(gate_module, "_call_gate_llm", _model_spy)
    engine = _gate_rule_engine(tmp_path)
    try:
        result = json.loads(engine.handle_tool_call(
            "lcm_rule_add", {"rule_text": "always cite the source file path"}
        ))
        assert result["ok"] is True
        assert result["gated"] is False
        assert len(get_rules(engine, session_id="gate-session")) == 1
        # Disabled gate never consulted the model.
        assert model_calls == []
    finally:
        engine._store.close()


def test_gate_enabled_rule_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(gate_module, "decide_keep", lambda *a, **k: False)
    engine = _gate_rule_engine(tmp_path, intake_gate_enabled=True)
    try:
        result = json.loads(engine.handle_tool_call(
            "lcm_rule_add", {"rule_text": "this rule should be gated"}
        ))
        assert result["ok"] is False
        assert result["gated"] is True
        assert result["reason"] == "intake_gate"
        assert get_rules(engine, session_id="gate-session") == []
    finally:
        engine._store.close()


def test_gate_enabled_rule_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(gate_module, "decide_keep", lambda *a, **k: True)
    engine = _gate_rule_engine(tmp_path, intake_gate_enabled=True)
    try:
        result = json.loads(engine.handle_tool_call(
            "lcm_rule_add", {"rule_text": "keep this rule"}
        ))
        assert result["ok"] is True
        assert result["gated"] is False
        assert [r["rule_text"] for r in get_rules(engine, session_id="gate-session")] == [
            "keep this rule"
        ]
    finally:
        engine._store.close()


def test_gate_memory_add_refused_when_decide_keep_false(tmp_path, monkeypatch):
    monkeypatch.setattr(gate_module, "decide_keep", lambda *a, **k: False)
    engine = _gate_rule_engine(tmp_path, intake_gate_enabled=True)
    try:
        result = json.loads(engine.handle_tool_call(
            "lcm_memory_add",
            {"type": "user", "title": "noise", "body": "utterly useless detail"},
        ))
        assert result["ok"] is False
        assert result["gated"] is True
        entry_path = (tmp_path / "hermes" / "lcm-typed-memory" / "user" / "noise.md")
        assert not entry_path.exists()
    finally:
        engine._store.close()


def test_gate_memory_add_proceeds_when_decide_keep_true(tmp_path, monkeypatch):
    monkeypatch.setattr(gate_module, "decide_keep", lambda *a, **k: True)
    engine = _gate_rule_engine(tmp_path, intake_gate_enabled=True)
    try:
        result = json.loads(engine.handle_tool_call(
            "lcm_memory_add",
            {"type": "user", "title": "kept-note", "body": "valuable fact"},
        ))
        assert result["ok"] is True
        assert result["gated"] is False
        entry_path = (tmp_path / "hermes" / "lcm-typed-memory" / "user" / "kept-note.md")
        assert entry_path.exists()
    finally:
        engine._store.close()


def test_decide_keep_fail_open_on_model_error(tmp_path, monkeypatch):
    def _boom(prompt, model, timeout_seconds=15.0):
        raise RuntimeError("curator provider down")

    monkeypatch.setattr(gate_module, "_call_gate_llm", _boom)
    engine = _gate_rule_engine(tmp_path, intake_gate_enabled=True)
    try:
        # Direct decision: model raises -> keep (never lose data).
        assert gate_module.decide_keep(
            engine, content="anything", derived_kind="rule"
        ) is True
        # Tool path: write proceeds despite the failed model call.
        result = json.loads(engine.handle_tool_call(
            "lcm_rule_add", {"rule_text": "survives the outage"}
        ))
        assert result["ok"] is True
        assert [r["rule_text"] for r in get_rules(engine, session_id="gate-session")] == [
            "survives the outage"
        ]
    finally:
        engine._store.close()


def test_decide_keep_verdict_parsing(tmp_path, monkeypatch):
    answers: list[str] = []

    def _fake_llm(prompt, model, timeout_seconds=15.0):
        return answers.pop(0)

    monkeypatch.setattr(gate_module, "_call_gate_llm", _fake_llm)
    engine = _gate_rule_engine(tmp_path, intake_gate_enabled=True)
    try:
        answers.append("NO")
        assert gate_module.decide_keep(engine, content="a", derived_kind="rule") is False
        answers.append("no.")
        assert gate_module.decide_keep(engine, content="b", derived_kind="rule") is False
        answers.append("YES")
        assert gate_module.decide_keep(engine, content="c", derived_kind="rule") is True
        answers.append("Maybe?")
        # Garbage verdict is not an unambiguous NO -> fail-open keep.
        assert gate_module.decide_keep(engine, content="d", derived_kind="rule") is True
        answers.append("NO")
        # Identical content + kind hits the cache: no second model call.
        assert gate_module.decide_keep(engine, content="a", derived_kind="rule") is False
        # The queued answer was NOT consumed -> the cache served the verdict.
        assert answers == ["NO"]
    finally:
        engine._store.close()


def test_assertion_extraction_batch_obeys_gate(tmp_path, monkeypatch):
    """The engine's derived publish path drops gated extractions without writing."""
    config = LCMConfig(
        database_path=str(tmp_path / "extract.db"),
        assertions_enabled=True,
        assertion_extraction_enabled=True,
        intake_gate_enabled=True,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        # A real persisted source to snapshot and publish.
        engine._session_id = "s-extract"
        content = "user prefers cold brew over tea"
        store_id = engine._store.append(
            "s-extract", {"role": "user", "content": content}
        )
        now = time.time()
        engine._store._conn.execute(
            "UPDATE messages SET timestamp = ? WHERE store_id = ?",
            (now, store_id),
        )
        engine._store._conn.commit()
        snapshot = engine._assertions.snapshot_source(store_id)

        candidate = AssertionCandidate(
            source_span_start=content.index("prefers"),
            source_span_end=content.index("prefers") + len("prefers"),
            subject_key="user:self",
            predicate_key="prefers",
            object_value="cold brew",
            value_text="cold brew",
            kind="fact",
        )
        fake_extraction = SimpleNamespace(
            assertions=[candidate],
            relations=[],
            call_count=1,
            total_input_tokens=10,
            total_output_tokens=5,
        )

        class _FakeExtractor:
            def __init__(self, writer, model="", timeout_seconds=30.0):
                self.call_count = fake_extraction.call_count
                self.total_input_tokens = fake_extraction.total_input_tokens
                self.total_output_tokens = fake_extraction.total_output_tokens

            def __call__(self, snapshot):
                return fake_extraction

        monkeypatch.setattr(engine_module, "ModelAssertionExtractor", _FakeExtractor)

        # Round 1: gate says DROP -> nothing published, gated counter bumped.
        monkeypatch.setattr(gate_module, "decide_keep", lambda *a, **k: False)
        _ASSERTION_EXTRACTION_PROCESS_SLOT.acquire()
        engine._run_assertion_extraction_batch(
            str(tmp_path / "extract.db"), (snapshot,), model="", timeout_seconds=1.0
        )
        assert engine._assertion_extraction_sources_gated == 1
        assert engine._assertions.has_current_receipt(snapshot) is False

        # Round 2: gate says KEEP -> same source is published.
        monkeypatch.setattr(gate_module, "decide_keep", lambda *a, **k: True)
        _ASSERTION_EXTRACTION_PROCESS_SLOT.acquire()
        engine._run_assertion_extraction_batch(
            str(tmp_path / "extract.db"), (snapshot,), model="", timeout_seconds=1.0
        )
        assert engine._assertions.has_current_receipt(snapshot) is True
        assert engine._assertion_extraction_sources_gated == 1
        assert engine._assertion_extraction_sources_completed == 1
    finally:
        engine._store.close()


# -- Feature H: bi-temporal assertion history --------------------------------


def _publish_message(
    assertions: AssertionStore,
    messages: MessageStore,
    *,
    content: str,
    quote: str,
    subject: str,
    predicate: str,
    value: object,
    observed_at: float,
    valid_from: float | None,
    valid_to: float | None = None,
    relations=(),
) -> str:
    store_id = messages.append("session-a", {"role": "user", "content": content})
    messages._conn.execute(
        "UPDATE messages SET timestamp = ? WHERE store_id = ?",
        (float(observed_at), store_id),
    )
    messages._conn.commit()
    snapshot = assertions.snapshot_source(store_id)
    start = content.index(quote)
    candidate = AssertionCandidate(
        source_span_start=start,
        source_span_end=start + len(quote),
        subject_key=subject,
        predicate_key=predicate,
        object_value=value,
        value_text=str(value),
        kind="fact",
        valid_from=valid_from,
        valid_to=valid_to,
    )
    result = assertions.publish_source(snapshot, [candidate], relations=relations)
    return result.assertion_ids[0]


@pytest.fixture
def assertion_env(tmp_path):
    db_path = tmp_path / "bt.db"
    messages = MessageStore(db_path)
    assertions = AssertionStore(db_path)
    try:
        yield db_path, messages, assertions
    finally:
        assertions.close()
        messages.close()


def test_asof_event_and_transaction_time(assertion_env):
    _, _, assertions = assertion_env
    now = time.time()
    observed = now - 1 * 86400  # learned yesterday
    old_id = _publish_message(
        assertions,
        assertion_env[1],
        content="user prefers cold brew",
        quote="prefers",
        subject="user:self",
        predicate="prefers",
        value="cold brew",
        observed_at=observed,
        valid_from=observed,
    )

    # Before the fact existed (event + transaction time): nothing.
    before = query_assertion_asof(assertions, subject_key="user:self", at_time=now - 2 * 86400)
    assert before.assertions == ()

    # At "now" the fact is valid and known.
    current = query_assertion_asof(assertions, subject_key="user:self", at_time=now)
    assert [row["assertion_id"] for row in current.assertions] == [old_id]
    assert current.assertions[0]["superseded_at"] is None


def test_supersede_updates_asof_and_history(assertion_env):
    _, messages, assertions = assertion_env
    now = time.time()
    observed = now - 1 * 86400
    old_id = _publish_message(
        assertions,
        messages,
        content="user prefers cold brew",
        quote="prefers",
        subject="user:self",
        predicate="prefers",
        value="cold brew",
        observed_at=observed,
        valid_from=observed,
    )

    # Supersede: new observation today replaces the old fact.
    new_content = "user prefers iced latte now"
    new_quote = "prefers"
    new_start = new_content.index(new_quote)
    new_candidate = AssertionCandidate(
        source_span_start=new_start,
        source_span_end=new_start + len(new_quote),
        subject_key="user:self",
        predicate_key="prefers",
        object_value="iced latte",
        value_text="iced latte",
        kind="fact",
        valid_from=now,
    )
    snapshot2 = _snapshot_of(messages, assertions, new_content, now)
    new_id = assertions.assertion_id_for(snapshot2, new_candidate)
    relation = AssertionRelationCandidate(
        source_span_start=0,
        source_span_end=len("prefers"),
        from_assertion_id=new_id,
        relation_type="supersedes",
        to_assertion_id=old_id,
    )
    result = assertions.publish_source(
        snapshot2, [new_candidate], relations=[relation]
    )
    assert new_id in result.assertion_ids

    # Transaction-time as-of AFTER the supersession: only the new fact.
    later = query_assertion_asof(assertions, subject_key="user:self", at_time=now + 86400)
    assert [row["assertion_id"] for row in later.assertions] == [new_id]

    # Full lifecycle history: both rows, old one stamped superseded_at.
    history = query_assertion_history(assertions, subject_key="user:self")
    by_id = {row["assertion_id"]: row for row in history.assertions}
    assert set(by_id) == {old_id, new_id}
    assert by_id[old_id]["superseded_at"] is not None
    assert by_id[new_id]["superseded_at"] is None
    assert by_id[old_id]["valid_from"] == observed
    assert by_id[new_id]["valid_from"] == now


def test_superseded_at_column_added_to_legacy_db(tmp_path):
    """A pre-existing DB without superseded_at gains it without losing rows."""
    db_path = tmp_path / "legacy.db"
    messages = MessageStore(db_path)

    # Build the OLD lcm_assertions shape (pre-feature-H) by hand.
    old_ddl = """
    CREATE TABLE lcm_assertions (
        assertion_id TEXT PRIMARY KEY CHECK(length(assertion_id) = 64),
        source_store_id INTEGER NOT NULL,
        extraction_version TEXT NOT NULL,
        source_content_sha256 TEXT NOT NULL CHECK(length(source_content_sha256) = 64),
        subject_key TEXT NOT NULL CHECK(length(trim(subject_key)) > 0),
        predicate_key TEXT NOT NULL CHECK(length(trim(predicate_key)) > 0),
        object_json TEXT NOT NULL,
        value_text TEXT NOT NULL DEFAULT '',
        kind TEXT NOT NULL CHECK(kind IN (
            'fact', 'event', 'preference', 'recommendation', 'commitment',
            'action', 'status', 'quotation'
        )),
        polarity TEXT NOT NULL CHECK(polarity IN ('positive', 'negative', 'unknown')),
        strength REAL CHECK(strength IS NULL OR (strength >= 0.0 AND strength <= 1.0)),
        scope_key TEXT NOT NULL DEFAULT '',
        speaker_role TEXT NOT NULL DEFAULT '',
        observed_at REAL NOT NULL,
        event_at REAL,
        valid_from REAL,
        valid_to REAL,
        source_span_start INTEGER NOT NULL CHECK(source_span_start >= 0),
        source_span_end INTEGER NOT NULL CHECK(source_span_end > source_span_start),
        source_quote TEXT NOT NULL,
        confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
        created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
        CHECK(valid_from IS NULL OR valid_to IS NULL OR valid_to > valid_from)
    );
    """
    messages._conn.executescript(old_ddl)
    messages._conn.execute(
        """
        INSERT INTO lcm_assertions(
            assertion_id, source_store_id, extraction_version, source_content_sha256,
            subject_key, predicate_key, object_json, value_text, kind, polarity,
            scope_key, speaker_role, observed_at, source_span_start, source_span_end,
            source_quote, confidence, created_at
        ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "a" * 64,
            1,
            "assertions-v1",
            "b" * 64,
            "user:self",
            "prefers",
            json.dumps({"value": "tea"}),
            "tea",
            "fact",
            "positive",
            "",
            "user",
            time.time(),
            0,
            4,
            "prefers",
            1.0,
            time.time(),
        ),
    )
    messages._conn.commit()
    messages.close()

    # Opening the AssertionStore migrates: adds superseded_at, preserves rows.
    assertions = AssertionStore(db_path)
    try:
        columns = {
            str(row[1])
            for row in assertions._conn.execute("PRAGMA table_info(lcm_assertions)")
        }
        assert "superseded_at" in columns
        row = assertions._conn.execute(
            "SELECT assertion_id, superseded_at FROM lcm_assertions"
        ).fetchone()
        assert row[0] == "a" * 64
        assert row[1] is None
        # Re-running the ensure is idempotent (no duplicate column).
        from hermes_lcm.db_bootstrap import ensure_assertion_tables

        ensure_assertion_tables(assertions._conn)
        columns2 = {
            str(column[1])
            for column in assertions._conn.execute("PRAGMA table_info(lcm_assertions)")
        }
        assert columns2 == columns
    finally:
        assertions.close()


def test_lcm_assertion_history_tool(assertion_env, tmp_path):
    db_path, messages, assertions = assertion_env
    now = time.time()
    observed = now - 1 * 86400
    old_id = _publish_message(
        assertions,
        messages,
        content="user prefers cold brew",
        quote="prefers",
        subject="user:self",
        predicate="prefers",
        value="cold brew",
        observed_at=observed,
        valid_from=observed,
    )

    config = LCMConfig(
        database_path=str(db_path),
        assertions_enabled=True,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        # as-of mode (at_time given) -> only the still-current row.
        asof = json.loads(engine.handle_tool_call(
            "lcm_assertion_history",
            {"subject_key": "user:self", "at_time": now},
        ))
        assert asof["status"] == "ok"
        assert asof["mode"] == "as_of"
        assert [a["assertion_id"] for a in asof["assertions"]] == [old_id]

        # history mode (no at_time) -> lifecycle rows with timestamps.
        history = json.loads(engine.handle_tool_call(
            "lcm_assertion_history", {"subject_key": "user:self"}
        ))
        assert history["status"] == "ok"
        assert history["mode"] == "history"
        assert [a["assertion_id"] for a in history["assertions"]] == [old_id]
        assert history["assertions"][0]["superseded_at"] is None
        assert history["assertions"][0]["valid_from"] == observed
        assert history["assertions"][0]["created_at"] is not None
    finally:
        engine._store.close()


def test_lcm_assertion_history_tool_disabled_when_store_off(tmp_path):
    config = LCMConfig(database_path=str(tmp_path / "plain.db"))
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        result = json.loads(engine.handle_tool_call(
            "lcm_assertion_history", {"subject_key": "user:self"}
        ))
        assert result["status"] == "disabled"
    finally:
        engine._store.close()


def _new_store_id(messages: MessageStore, content: str) -> int:
    return messages.append("session-a", {"role": "user", "content": content})


def _snapshot_of(messages: MessageStore, assertions: AssertionStore, content: str, observed_at: float):
    store_id = _new_store_id(messages, content)
    messages._conn.execute(
        "UPDATE messages SET timestamp = ? WHERE store_id = ?",
        (float(observed_at), store_id),
    )
    messages._conn.commit()
    return assertions.snapshot_source(store_id)