"""Focused tests for batch-5 feature K: the codebase knowledge graph.

Real LCMEngine over a tmp HERMES_HOME / tmp SQLite store plus a temp
filesystem repo. No network or model calls; the indexer is deterministic
regex-based structure extraction, so assertions are exact.

Mirrors the batch-1..4 pattern (see tests/test_batch4_features.py).
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_lcm.codegraph import (
    codegraph_status,
    index_repo,
    query_file,
    query_symbol,
)
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


def _engine(tmp_path, dbname, session_id, **overrides):
    cfg = LCMConfig(database_path=str(tmp_path / dbname), **overrides)
    engine = LCMEngine(config=cfg, hermes_home=str(tmp_path / "hermes"))
    engine._session_id = session_id
    return engine


def _write(root: Path, relative: str, content: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _make_repo(root: Path) -> dict[str, Path]:
    """A/B/C python files (A imports B and calls B's fn; C imports B's fn),
    plus a .ts and a .go file."""
    files = {
        "alpha.py": "import beta\n\n\ndef run():\n    return beta.helper(1)\n",
        "beta.py": "def helper(x):\n    return x + 1\n",
        "gamma.py": "from beta import helper\n\n\ndef wrap():\n    return helper(2)\n",
        "app.ts": "import { log } from './logger';\nconst label = 'x';\nexport function boot() { log(label); }\n",
        "main.go": "package main\n\nimport \"fmt\"\n\nfunc main() {\n    fmt.Println(\"hi\")\n}\n",
    }
    written = {name: _write(root, name, content) for name, content in files.items()}
    return written


def _cfg_kwargs(root: Path) -> dict:
    return {
        "codegraph_enabled": True,
        "codegraph_root": str(root),
        "codegraph_max_files": 1000,
    }


def test_index_query_cross_file_references(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_repo(repo)
    engine = _engine(tmp_path, "cg.db", "s1", **_cfg_kwargs(repo))

    result = index_repo(engine, root=str(repo))
    assert result["indexed"] == 5, result
    assert result["skipped"] == 0, result
    assert result["errors"] == [], result

    status = codegraph_status(engine)
    assert status["enabled"] is True
    assert status["root"] == str(repo)
    assert status["file_count"] == 5

    # beta.py declares helper; alpha.py + gamma.py reference it via imports.
    q = query_symbol(engine, symbol="helper")
    declaring = [d["path"] for d in q["declaring_files"]]
    assert "beta.py" in str(declaring), q
    referencing = q["referencing_files"]
    assert any("alpha.py" in p for p in referencing), q
    assert any("gamma.py" in p for p in referencing), q
    importers = {(e["importer"], e["imported"]) for e in q["import_edges"]}
    assert any("alpha.py" in imp for imp, _ in importers), q
    assert any("beta.py" in imp for _, imp in importers), q

    # alpha.py's own symbol run is declared but unreferenced.
    q2 = query_symbol(engine, symbol="run")
    assert [d["path"] for d in q2["declaring_files"]] == [str(repo / "alpha.py")], q2
    assert q2["referencing_files"] == [], q2


def test_incremental_reindex_skips_unchanged(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    files = _make_repo(repo)
    engine = _engine(tmp_path, "cg.db", "s1", **_cfg_kwargs(repo))

    index_repo(engine, root=str(repo))
    second = index_repo(engine, root=str(repo))
    assert second["indexed"] == 0, second
    assert second["skipped"] == 5, second
    assert second["errors"] == [], second

    # Touching one file re-indexes just it.
    beta = files["beta.py"]
    now = time.time()
    os.utime(beta, (now + 10, now + 10))
    third = index_repo(engine, root=str(repo))
    assert third["indexed"] == 1, third
    assert third["skipped"] == 4, third

    # A deleted file gets dropped from the graph.
    files["gamma.py"].unlink()
    fourth = index_repo(engine, root=str(repo))
    assert fourth["removed"] == 1, fourth
    assert codegraph_status(engine)["file_count"] == 4


def test_ignore_patterns(tmp_path):
    repo = tmp_path / "repo"
    (repo / "node_modules").mkdir(parents=True)
    (repo / "src").mkdir()
    _write(repo, "src/app.py", "def main():\n    pass\n")
    _write(repo, "node_modules/junk.js", "export function junk() { return 1; }\n")
    _write(repo, ".git/config", "[core]\n")
    engine = _engine(tmp_path, "cg.db", "s1", **_cfg_kwargs(repo))

    result = index_repo(engine, root=str(repo))
    assert result["indexed"] == 1, result
    status = codegraph_status(engine)
    assert status["file_count"] == 1
    # The ignored dirs produced no rows.
    conn = engine._store._conn
    paths = [r[0] for r in conn.execute("SELECT path FROM lcm_codegraph_files")]
    assert all("node_modules" not in p and ".git" not in p for p in paths), paths


def test_query_symbol_unknown_returns_empty(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_repo(repo)
    engine = _engine(tmp_path, "cg.db", "s1", **_cfg_kwargs(repo))
    index_repo(engine, root=str(repo))

    q = query_symbol(engine, symbol="does_not_exist_anywhere")
    assert q["declaring_files"] == []
    assert q["referencing_files"] == []
    assert q["import_edges"] == []


def test_query_file_and_missing(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    files = _make_repo(repo)
    engine = _engine(tmp_path, "cg.db", "s1", **_cfg_kwargs(repo))
    index_repo(engine, root=str(repo))

    info = query_file(engine, path=str(files["beta.py"]))
    assert info["found"] is True
    assert info["lang"] == "python"
    assert "helper" in info["declared_symbols"]

    missing = query_file(engine, path=str(repo / "nope.py"))
    assert missing["found"] is False


def test_table_exists_and_json_columns(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    files = _make_repo(repo)
    engine = _engine(tmp_path, "cg.db", "s1", **_cfg_kwargs(repo))
    index_repo(engine, root=str(repo))

    conn = engine._store._conn
    row = conn.execute(
        "SELECT lang, imports, declared_symbols, referenced_symbols"
        " FROM lcm_codegraph_files WHERE path = ?",
        (str(files["alpha.py"]),),
    ).fetchone()
    assert row is not None
    lang, imports, declared, referenced = row
    assert lang == "python"
    assert "beta" in json.loads(imports)
    assert "run" in json.loads(declared)
    assert "helper" in json.loads(referenced)


def test_tools_registered_and_dispatched(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_repo(repo)
    engine = _engine(tmp_path, "cg.db", "s1", **_cfg_kwargs(repo))

    names = {schema["name"] for schema in engine.get_tool_schemas()}
    assert {"lcm_codegraph_index", "lcm_codegraph_query", "lcm_codegraph_status"}.issubset(names)

    status = json.loads(engine.handle_tool_call("lcm_codegraph_status", {}))
    assert status["enabled"] is True

    indexed = json.loads(
        engine.handle_tool_call("lcm_codegraph_index", {"root": str(repo)})
    )
    assert indexed["indexed"] == 5

    q = json.loads(
        engine.handle_tool_call("lcm_codegraph_query", {"symbol": "helper"})
    )
    assert any("beta.py" in p for p in [d["path"] for d in q["declaring_files"]])


def test_disabled_gate(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_repo(repo)
    engine = _engine(
        tmp_path, "cg.db", "s1",
        codegraph_enabled=False,
        codegraph_root=str(repo),
    )

    result = json.loads(engine.handle_tool_call("lcm_codegraph_index", {}))
    assert result.get("disabled") is True
    result = json.loads(engine.handle_tool_call("lcm_codegraph_query", {"symbol": "x"}))
    assert result.get("disabled") is True
    # Status still answers so the model can explain why queries are off.
    status = json.loads(engine.handle_tool_call("lcm_codegraph_status", {}))
    assert status["enabled"] is False