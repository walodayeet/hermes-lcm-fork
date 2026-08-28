"""Focused tests for batch-1 features: pre-compaction cost awareness,
stale injected-context audit (lcm_audit_context), and the pre-compaction
checkpoint file + lcm_checkpoint tool.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tools import lcm_audit_context, lcm_checkpoint, lcm_status
from hermes_lcm.checkpoint import checkpoint_file_path, read_checkpoint_file
from hermes_lcm.maintenance import audit_stale_context_files


# -- Feature A: pre-compaction cost awareness ---------------------------------


def test_config_defaults_for_batch1_features():
    config = LCMConfig()
    assert config.compaction_cost_warn_enabled is True
    assert config.compaction_cost_warn_tokens == 200_000
    assert config.stale_context_days == 30
    assert config.checkpoint_enabled is True
    assert config.checkpoint_pressure_ratio == 0.65
    assert config.checkpoint_output_path == ""


def test_config_env_overrides_for_batch1_features(monkeypatch):
    monkeypatch.setenv("LCM_COMPACTION_COST_WARN_TOKENS", "12345")
    monkeypatch.setenv("LCM_STALE_CONTEXT_DAYS", "7")
    monkeypatch.setenv("LCM_CHECKPOINT_PRESSURE_RATIO", "0.4")
    monkeypatch.setenv("LCM_COMPACTION_COST_WARN_ENABLED", "false")
    config = LCMConfig.from_env()
    assert config.compaction_cost_warn_tokens == 12345
    assert config.stale_context_days == 7
    assert config.checkpoint_pressure_ratio == 0.4
    assert config.compaction_cost_warn_enabled is False


def test_compaction_cost_warn_metric_increments_above_threshold(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "cost.db"),
        compaction_cost_warn_tokens=50,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._warn_on_compaction_cost(100)
        assert engine._compaction_cost_warned == 1
        assert engine._compaction_cost_estimate_tokens == 100

        # Below threshold: estimate updates, warn counter does not.
        engine._warn_on_compaction_cost(10)
        assert engine._compaction_cost_warned == 1
        assert engine._compaction_cost_estimate_tokens == 10

        # Disabled: no metric movement at all.
        engine._config.compaction_cost_warn_enabled = False
        engine._warn_on_compaction_cost(500)
        assert engine._compaction_cost_warned == 1
        assert engine._compaction_cost_estimate_tokens == 10
    finally:
        engine._store.close()


def test_lcm_status_surfaces_compaction_cost_and_checkpoint_keys(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "status.db"),
        compaction_cost_warn_tokens=999,
        stale_context_days=12,
        checkpoint_pressure_ratio=0.5,
        checkpoint_output_path=str(tmp_path / "checkpoints"),
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine.on_session_start("status-session", platform="cli", context_length=100_000)
        engine._warn_on_compaction_cost(1200)

        payload = json.loads(engine.handle_tool_call("lcm_status", {}))
        assert payload["compaction_cost_estimate_tokens"] == 1200
        assert payload["compaction_cost_warned"] == 1
        assert payload["compaction_cost_warn_enabled"] is True
        assert payload["compaction_cost_warn_tokens"] == 999
        assert payload["stale_context_days"] == 12
        assert payload["checkpoint"]["enabled"] is True
        assert payload["checkpoint"]["pressure_ratio"] == 0.5
    finally:
        engine._store.close()


# -- Feature B: stale injected-context audit ----------------------------------


def test_audit_flags_stale_and_keeps_fresh(tmp_path):
    extraction_dir = tmp_path / "extractions"
    extraction_dir.mkdir()
    old = extraction_dir / "2026-01-01.md"
    old.write_text("stale decisions", encoding="utf-8")
    fresh = extraction_dir / "2026-08-27.md"
    fresh.write_text("fresh decisions", encoding="utf-8")
    old_bytes = old.stat().st_size

    old_mtime = time.time() - (40 * 86400)
    os.utime(old, (old_mtime, old_mtime))

    config = LCMConfig(database_path=str(tmp_path / "audit.db"), stale_context_days=30)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._config.extraction_output_path = str(extraction_dir)
        result = audit_stale_context_files(engine)

        assert result["ok"] is True
        assert result["stale_context_days"] == 30
        by_path = {f["path"]: f for f in result["files"]}
        assert str(old) in by_path
        assert str(fresh) in by_path
        assert by_path[str(old)]["stale"] is True
        assert by_path[str(old)]["age_days"] >= 39.0
        assert by_path[str(fresh)]["stale"] is False
        assert result["stale_count"] == 1
        assert result["total_count"] == 2
        # Read-only: file bytes untouched.
        assert old.stat().st_size == old_bytes

        # Assertion store is unavailable on this engine: noted, not fatal.
        assert result["assertion_sources"]["available"] is False
    finally:
        engine._store.close()


def test_audit_scans_checkpoint_dir_and_honors_override(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    stale_ckpt = checkpoint_dir / "old-session.md"
    stale_ckpt.write_text("# ckpt", encoding="utf-8")
    old_mtime = time.time() - (10 * 86400)
    os.utime(stale_ckpt, (old_mtime, old_mtime))

    config = LCMConfig(database_path=str(tmp_path / "audit2.db"), stale_context_days=30)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._config.checkpoint_output_path = str(checkpoint_dir)
        # Default threshold: not stale. Override: stale.
        assert audit_stale_context_files(engine)["stale_count"] == 0
        result = audit_stale_context_files(engine, stale_days=5)
        assert result["stale_count"] == 1
        assert result["stale_files"][0]["kind"] == "checkpoints"
    finally:
        engine._store.close()


def test_lcm_audit_context_tool_returns_json(tmp_path):
    extraction_dir = tmp_path / "extractions"
    extraction_dir.mkdir()
    stale = extraction_dir / "old.md"
    stale.write_text("x", encoding="utf-8")
    old_mtime = time.time() - (60 * 86400)
    os.utime(stale, (old_mtime, old_mtime))

    config = LCMConfig(database_path=str(tmp_path / "audit3.db"), stale_context_days=30)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    try:
        engine._config.extraction_output_path = str(extraction_dir)
        payload = json.loads(engine.handle_tool_call("lcm_audit_context", {}))
        assert payload["ok"] is True
        assert payload["stale_count"] == 1
        assert payload["stale_files"][0]["path"] == str(stale)
    finally:
        engine._store.close()


# -- Feature C: pre-compaction checkpoint -------------------------------------


def _checkpoint_engine(tmp_path, *, ratio: float = 0.65):
    config = LCMConfig(
        database_path=str(tmp_path / "ckpt.db"),
        checkpoint_pressure_ratio=ratio,
        checkpoint_output_path=str(tmp_path / "checkpoints"),
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    engine._session_id = "checkpoint-session"
    return engine


def test_checkpoint_written_once_per_session(tmp_path):
    engine = _checkpoint_engine(tmp_path, ratio=0.5)
    messages = [{"role": "user", "content": "state snapshot"}]
    try:
        engine._maybe_write_pre_compaction_checkpoint(messages, pressure_ratio=0.7)
        path = checkpoint_file_path(
            engine._config, engine._hermes_home, engine._session_id
        )
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "checkpoint-session" in content
        assert "0.7000" in content
        assert "fresh_tail_pointer_message_index" in content

        mtime_before = path.stat().st_mtime
        engine._maybe_write_pre_compaction_checkpoint(messages, pressure_ratio=0.9)
        # Write-once: second crossing must not rewrite the file.
        assert path.stat().st_mtime == mtime_before
        assert path.read_text(encoding="utf-8") == content
    finally:
        engine._store.close()


def test_checkpoint_not_written_below_ratio(tmp_path):
    engine = _checkpoint_engine(tmp_path, ratio=0.65)
    messages = [{"role": "user", "content": "low pressure"}]
    try:
        engine._maybe_write_pre_compaction_checkpoint(messages, pressure_ratio=0.3)
        path = checkpoint_file_path(
            engine._config, engine._hermes_home, engine._session_id
        )
        assert not path.exists()
    finally:
        engine._store.close()


def test_lcm_checkpoint_tool_write_then_read(tmp_path):
    engine = _checkpoint_engine(tmp_path)
    try:
        engine._maybe_write_pre_compaction_checkpoint(
            [{"role": "user", "content": "x"}], pressure_ratio=0.8
        )
        payload = json.loads(engine.handle_tool_call("lcm_checkpoint", {"action": "read"}))
        assert payload["exists"] is True

        written = json.loads(
            engine.handle_tool_call(
                "lcm_checkpoint",
                {"action": "write", "note": "Mistakes: don't trust the old summary"},
            )
        )
        assert written["updated"] is True

        after = json.loads(engine.handle_tool_call("lcm_checkpoint", {"action": "read"}))
        assert "Mistakes: don't trust the old summary" in after["content"]

        # Missing note fails cleanly.
        bad = json.loads(engine.handle_tool_call("lcm_checkpoint", {"action": "write"}))
        assert bad["error"]
    finally:
        engine._store.close()


def test_checkpoint_write_creates_file_when_missing(tmp_path):
    engine = _checkpoint_engine(tmp_path)
    try:
        written = json.loads(
            engine.handle_tool_call(
                "lcm_checkpoint",
                {"action": "write", "note": "fresh handoff"},
            )
        )
        assert written["updated"] is True
        payload = json.loads(engine.handle_tool_call("lcm_checkpoint", {"action": "read"}))
        assert payload["exists"] is True
        assert "fresh handoff" in payload["content"]
    finally:
        engine._store.close()