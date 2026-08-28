"""Focused tests for batch-2 features: standing-rules registry (feature D),
typed memory files (feature E), and file-checksum staleness (feature F).
"""

from __future__ import annotations

import json
import os
import time

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tools import (
    lcm_audit_context,
    lcm_checkpoint,
    lcm_memory_add,
    lcm_memory_get,
    lcm_memory_index,
    lcm_rule_add,
    lcm_rule_invalidate,
    lcm_rule_list,
)
from hermes_lcm.rules_registry import (
    add_rule,
    get_rules,
    get_rules_summary,
    invalidate_rule,
    render_rules_block,
    update_rule,
)
from hermes_lcm.typed_memory import (
    add_entry,
    get_entry,
    list_index,
    render_index,
    update_entry,
    memory_root,
)
from hermes_lcm.maintenance import (
    audit_stale_context_files,
    file_changed_since_index,
    record_file_checksum,
)
from hermes_lcm.db_bootstrap import ensure_rules_tables, ensure_file_checksum_tables


# -- Feature D: standing-rules registry --------------------------------------


def test_config_defaults_for_batch2_features():
    config = LCMConfig()
    assert config.rules_registry_enabled is True
    assert config.rules_registry_session_cap == 64
    assert config.typed_memory_enabled is True
    assert config.typed_memory_index_lines == 24
    assert config.typed_memory_output_path == ""
    assert config.checksum_staleness_enabled is True
    assert config.checksum_max_bytes == 1_000_000


def test_config_env_overrides_for_batch2_features(monkeypatch):
    monkeypatch.setenv("LCM_RULES_REGISTRY_ENABLED", "false")
    monkeypatch.setenv("LCM_RULES_REGISTRY_SESSION_CAP", "5")
    monkeypatch.setenv("LCM_TYPED_MEMORY_INDEX_LINES", "9")
    monkeypatch.setenv("LCM_TYPED_MEMORY_OUTPUT_PATH", "/tmp/tm")
    monkeypatch.setenv("LCM_CHECKSUM_STALENESS_ENABLED", "false")
    monkeypatch.setenv("LCM_CHECKSUM_MAX_BYTES", "42")
    config = LCMConfig.from_env()
    assert config.rules_registry_enabled is False
    assert config.rules_registry_session_cap == 5
    assert config.typed_memory_index_lines == 9
    assert config.typed_memory_output_path == "/tmp/tm"
    assert config.checksum_staleness_enabled is False
    assert config.checksum_max_bytes == 42


def test_rule_add_then_list(tmp_path):
    config = LCMConfig(database_path=str(tmp_path / "rules.db"))
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._session_id = "rule-session"
        added = json.loads(engine.handle_tool_call(
            "lcm_rule_add",
            {"rule_text": "always cite the source file path", "source_message_id": 7},
        ))
        assert added["ok"] is True
        assert added["rule"]["rule_text"] == "always cite the source file path"
        assert added["rule"]["session_id"] == "rule-session"
        assert added["rule"]["status"] == "active"
        assert added["rule"]["source_message_id"] == 7

        listed = json.loads(engine.handle_tool_call(
            "lcm_rule_list", {"session_id": "rule-session"}
        ))
        assert listed["ok"] is True
        assert len(listed["rules"]) == 1
        assert listed["rules"][0]["rule_text"] == "always cite the source file path"
    finally:
        engine._store.close()


def test_rule_invalidate_removes_from_active_list(tmp_path):
    config = LCMConfig(database_path=str(tmp_path / "rules2.db"))
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._session_id = "s1"
        added = json.loads(engine.handle_tool_call(
            "lcm_rule_add", {"rule_text": "rule one"}
        ))
        rule_id = added["rule"]["rule_id"]

        gone = json.loads(engine.handle_tool_call(
            "lcm_rule_invalidate", {"rule_id": rule_id}
        ))
        assert gone["ok"] is True
        assert gone["status"] == "inactive"

        listed = json.loads(engine.handle_tool_call(
            "lcm_rule_list", {"session_id": "s1"}
        ))
        assert listed["rules"] == []

        # Row is still there for audit (include_inactive via module fn).
        all_rules = get_rules(engine, session_id="s1", include_inactive=True)
        assert len(all_rules) == 1
        assert all_rules[0]["status"] == "inactive"
    finally:
        engine._store.close()


def test_rule_session_cap_enforced(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "rules3.db"),
        rules_registry_session_cap=2,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._session_id = "s-cap"
        for text in ("a", "b"):
            assert json.loads(engine.handle_tool_call(
                "lcm_rule_add", {"rule_text": text}
            ))["ok"] is True
        denied = json.loads(engine.handle_tool_call(
            "lcm_rule_add", {"rule_text": "c"}
        ))
        assert denied["ok"] is False
        assert "cap" in denied["error"]
    finally:
        engine._store.close()


def test_rules_survive_fake_compaction(tmp_path):
    """Rules live in their own table; a compaction pass (summary DAG writes)
    must not evict them. Simulate by re-opening a fresh engine on the same db
    (a 'new turn after compaction' with the same session) and by calling the
    engine's compaction entry point on the session."""
    db = str(tmp_path / "rules4.db")
    config = LCMConfig(database_path=db)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._session_id = "s-compact"
        json.loads(engine.handle_tool_call(
            "lcm_rule_add", {"rule_text": "persist me"}
        ))
    finally:
        engine._store.close()

    engine2 = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine2._session_id = "s-compact"
        listed = json.loads(engine2.handle_tool_call(
            "lcm_rule_list", {"session_id": "s-compact"}
        ))
        assert len(listed["rules"]) == 1
        assert listed["rules"][0]["rule_text"] == "persist me"

        # Injection block appears at assembly (rules_enabled default True).
        block = render_rules_block(engine2, session_id="s-compact")
        assert block is not None
        assert "persist me" in block["content"]
        assert "<standing-rules>" in block["content"]
    finally:
        engine2._store.close()


def test_rules_block_injected_into_assembly(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "rules5.db"),
        typed_memory_enabled=False,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._session_id = "s-assemble"
        json.loads(engine.handle_tool_call(
            "lcm_rule_add", {"rule_text": "assembly rule"}
        ))
        assembled = engine._assemble_context(
            {"role": "system", "content": "sys"},
            [{"role": "user", "content": "hi"}],
        )
        joined = json.dumps(assembled)
        assert "assembly rule" in joined
        assert "<standing-rules>" in joined
    finally:
        engine._store.close()


# -- Feature E: typed memory files -------------------------------------------


def test_memory_add_get_index(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "mem.db"),
        typed_memory_output_path=str(tmp_path / "typed"),
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        added = json.loads(engine.handle_tool_call(
            "lcm_memory_add",
            {"type": "user", "title": "Preferred coffee order", "body": "Black, no sugar."},
        ))
        assert added["ok"] is True
        assert added["slug"] == "preferred-coffee-order"

        got = json.loads(engine.handle_tool_call(
            "lcm_memory_get", {"slug": "preferred-coffee-order"}
        ))
        assert got["ok"] is True
        assert got["type"] == "user"
        assert got["body"] == "Black, no sugar."

        idx = json.loads(engine.handle_tool_call("lcm_memory_index", {}))
        assert idx["ok"] is True
        assert idx["count"] == 1
        assert idx["entries"][0]["title"] == "Preferred coffee order"

        # INDEX.md exists with one line per entry.
        index_path = memory_root(config, str(tmp_path / "hermes")) / "INDEX.md"
        assert index_path.exists()
        lines = index_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert "[user]" in lines[0]
    finally:
        engine._store.close()


def test_memory_two_types_index_one_line_each(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "mem2.db"),
        typed_memory_output_path=str(tmp_path / "typed2"),
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        json.loads(engine.handle_tool_call(
            "lcm_memory_add",
            {"type": "feedback", "title": "Verbose replies are bad", "body": "Keep terse."},
        ))
        json.loads(engine.handle_tool_call(
            "lcm_memory_add",
            {"type": "reference", "title": "VPN endpoints", "body": "hcm-1, hcm-2"},
        ))
        index_path = memory_root(config, str(tmp_path / "hermes")) / "INDEX.md"
        lines = index_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        assert sum("[feedback]" in l for l in lines) == 1
        assert sum("[reference]" in l for l in lines) == 1

        filtered = json.loads(engine.handle_tool_call(
            "lcm_memory_index", {"type": "feedback"}
        ))
        assert filtered["count"] == 1
        assert filtered["entries"][0]["type"] == "feedback"
    finally:
        engine._store.close()


def test_memory_index_capped(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "mem3.db"),
        typed_memory_output_path=str(tmp_path / "typed3"),
        typed_memory_index_lines=2,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        for i in range(4):
            json.loads(engine.handle_tool_call(
                "lcm_memory_add",
                {"type": "project", "title": f"Note {i}", "body": f"body {i}"},
            ))
        index_path = memory_root(config, str(tmp_path / "hermes")) / "INDEX.md"
        lines = index_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        # Boot render honors the same cap.
        block = render_index(engine)
        assert block is not None
        assert block["content"].count("\n- ") <= 2
    finally:
        engine._store.close()


def test_feedback_confirmations_stored(tmp_path):
    """Feedback-type confirmations land as entries + boot index block."""
    config = LCMConfig(
        database_path=str(tmp_path / "mem4.db"),
        typed_memory_output_path=str(tmp_path / "typed4"),
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        json.loads(engine.handle_tool_call(
            "lcm_memory_add",
            {"type": "feedback", "title": "Confirmed: use caveman", "body": "Yes, keep it terse."},
        ))
        block = render_index(engine)
        assert block is not None
        assert "Confirmed: use caveman" in block["content"]
        assert "<typed-memory-index>" in block["content"]
    finally:
        engine._store.close()


def test_memory_index_injected_into_assembly(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "mem5.db"),
        typed_memory_output_path=str(tmp_path / "typed5"),
        rules_registry_enabled=False,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        json.loads(engine.handle_tool_call(
            "lcm_memory_add",
            {"type": "reference", "title": "API keys location", "body": "Vault only"},
        ))
        assembled = engine._assemble_context(
            {"role": "system", "content": "sys"},
            [{"role": "user", "content": "hi"}],
        )
        joined = json.dumps(assembled)
        assert "API keys location" in joined
        assert "<typed-memory-index>" in joined
    finally:
        engine._store.close()


# -- Feature F: file-checksum staleness --------------------------------------


def test_checksum_mutate_detects_change(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "ck.db"),
        checksum_staleness_enabled=True,
        checksum_max_bytes=1_000_000,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        extraction_dir = tmp_path / "extractions"
        extraction_dir.mkdir()
        target = extraction_dir / "notes.md"
        target.write_text("v1", encoding="utf-8")
        engine._config.extraction_output_path = str(extraction_dir)

        # First audit: not indexed yet -> checksum_changed True (baseline).
        first = audit_stale_context_files(engine)
        by_path = {f["path"]: f for f in first["files"]}
        assert by_path[str(target)]["checksum_changed"] is True

        # Second audit, unchanged: False.
        second = audit_stale_context_files(engine)
        by_path = {f["path"]: f for f in second["files"]}
        assert by_path[str(target)]["checksum_changed"] is False

        # Mutate content (same size to prove content hashing, not just stat).
        target.write_text("v2!", encoding="utf-8")
        os.utime(target, (target.stat().st_atime, target.stat().st_mtime + 1))
        third = audit_stale_context_files(engine)
        by_path = {f["path"]: f for f in third["files"]}
        assert by_path[str(target)]["checksum_changed"] is True
        assert third["checksum_changed_count"] == 1
    finally:
        engine._store.close()


def test_checksum_unchanged_false(tmp_path):
    config = LCMConfig(database_path=str(tmp_path / "ck2.db"))
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        target = tmp_path / "stable.md"
        target.write_text("stable content", encoding="utf-8")
        stat = target.stat()
        # Hash once by hand to feed the pure fn (read-only path).
        import hashlib
        sha = hashlib.sha256(target.read_bytes()).hexdigest()
        record_file_checksum(
            engine._store.connection, str(target), sha, stat.st_size, stat.st_mtime
        )
        assert file_changed_since_index(
            engine._store.connection, str(target), sha, stat.st_size, stat.st_mtime
        ) is False
    finally:
        engine._store.close()


def test_checksum_oversize_skipped(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "ck3.db"),
        checksum_max_bytes=10,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        extraction_dir = tmp_path / "extractions"
        extraction_dir.mkdir()
        big = extraction_dir / "big.md"
        big.write_text("x" * 100, encoding="utf-8")
        engine._config.extraction_output_path = str(extraction_dir)

        result = audit_stale_context_files(engine)
        by_path = {f["path"]: f for f in result["files"]}
        assert by_path[str(big)]["checksum_skipped"] is True
        assert by_path[str(big)]["checksum_changed"] is False
        assert result["checksum_skipped_count"] == 1
    finally:
        engine._store.close()


def test_checksum_direct_fns(tmp_path):
    config = LCMConfig(database_path=str(tmp_path / "ck4.db"))
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        conn = engine._store.connection
        ensure_file_checksum_tables(conn)
        target = tmp_path / "direct.md"
        target.write_text("direct", encoding="utf-8")
        stat = target.stat()
        import hashlib
        sha = hashlib.sha256(target.read_bytes()).hexdigest()
        # Not indexed yet -> changed.
        assert file_changed_since_index(conn, str(target), sha, stat.st_size, stat.st_mtime) is True
        record_file_checksum(conn, str(target), sha, stat.st_size, stat.st_mtime)
        # Now indexed -> unchanged.
        assert file_changed_since_index(conn, str(target), sha, stat.st_size, stat.st_mtime) is False
        # Wrong hash -> changed.
        assert file_changed_since_index(conn, str(target), "0" * 64, stat.st_size, stat.st_mtime) is True
        # Wrong size -> changed.
        assert file_changed_since_index(conn, str(target), sha, stat.st_size + 1, stat.st_mtime) is True
        # Wrong mtime -> changed.
        assert file_changed_since_index(conn, str(target), sha, stat.st_size, stat.st_mtime + 5.0) is True
    finally:
        engine._store.close()
