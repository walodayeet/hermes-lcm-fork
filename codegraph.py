"""Codebase knowledge graph (batch-5 feature K).

A lightweight DETERMINISTIC structural index of a repository: per-file
language, import module strings, declared symbols, and symbols the file
references that are declared by OTHER indexed files. No LLM extraction, no
tree-sitter — a small per-language regex table over the filesystem, so the
model can answer structural questions ("where is X defined, who calls it,
what imports what") with a graph query instead of file-by-file exploration.

Config-gated: ``codegraph_enabled`` (opt-in), ``codegraph_root``,
``codegraph_max_files``, ``codegraph_ignore_patterns``. The tools call these
functions on demand (like lcm_recall); nothing is injected into assembly.

Rows live in ``lcm_codegraph_files``, created idempotently by
:func:`ensure_codegraph_tables` in db_bootstrap (rollup/rules style), so a
disabled install stays at the base schema.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from typing import Any, Optional

from .db_bootstrap import ensure_codegraph_tables

logger = logging.getLogger(__name__)

# Extension -> language. Unknown -> "text" (parsed as nothing).
_LANG_BY_EXT = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
}

# Tiny per-language declared-symbol regexes (anchored, line-oriented; NOT a
# parser — matched against each line). Group 1 = symbol name.
_SYMBOL_PATTERNS: dict[str, list[re.Pattern]] = {
    "python": [
        re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*class\s+([A-Za-z_]\w*)"),
    ],
    "javascript": [
        re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*export\s+default\s+(?:async\s+)?function\s+([A-Za-z_$]\w*)"),
    ],
    "typescript": [
        re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*export\s+default\s+(?:async\s+)?function\s+([A-Za-z_$]\w*)"),
    ],
    "tsx": [
        re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$]\w*)"),
        re.compile(r"^\s*export\s+default\s+(?:async\s+)?function\s+([A-Za-z_$]\w*)"),
    ],
    "go": [
        re.compile(r"^\s*func\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*type\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(?:var|const)\s+([A-Za-z_]\w*)"),
    ],
    "rust": [
        re.compile(r"^\s*(?:pub\s+)?fn\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait|type)\s+([A-Za-z_]\w*)"),
    ],
    "java": [
        re.compile(
            r"^\s*(?:public|private|protected|static|final|abstract|synchronized\s+)*"
            r"(?:class|interface|enum)\s+([A-Za-z_]\w*)"
        ),
        re.compile(
            r"^\s*(?:public|private|protected)\s+(?:static\s+|final\s+|abstract\s+)*"
            r"[\w<>\[\],.?\s]+\s+([A-Za-z_]\w*)\s*\("
        ),
    ],
    "c": [
        re.compile(r"^\s*(?:static\s+|extern\s+|inline\s+)*(?:[\w:*&<>]+\s+)+([A-Za-z_]\w*)\s*\("),
        re.compile(r"^\s*(?:typedef\s+)?(?:struct|enum|union)\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*#define\s+([A-Za-z_]\w*)"),
    ],
    "cpp": [
        re.compile(r"^\s*(?:static\s+|extern\s+|inline\s+)*(?:[\w:*&<>,]+\s+)+([A-Za-z_]\w*)\s*\("),
        re.compile(r"^\s*(?:typedef\s+)?(?:struct|class|enum|union)\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*#define\s+([A-Za-z_]\w*)"),
    ],
}

# Tiny per-language import regexes. Group 1 = the imported module string.
_IMPORT_PATTERNS: dict[str, list[re.Pattern]] = {
    "python": [
        re.compile(r"^\s*from\s+([\w.]+)\s+import"),
        re.compile(r"^\s*import\s+([\w.]+)"),
    ],
    "javascript": [
        re.compile(r"^\s*import\s+[^'\"]*from\s+['\"]([^'\"]+)['\"]"),
        re.compile(r"^\s*import\s+['\"]([^'\"]+)['\"]"),
        re.compile(r"\brequire\(\s*['\"]([^'\"]+)['\"]\s*\)"),
    ],
    "typescript": [
        re.compile(r"^\s*import\s+[^'\"]*from\s+['\"]([^'\"]+)['\"]"),
        re.compile(r"^\s*import\s+['\"]([^'\"]+)['\"]"),
        re.compile(r"\brequire\(\s*['\"]([^'\"]+)['\"]\s*\)"),
    ],
    "tsx": [
        re.compile(r"^\s*import\s+[^'\"]*from\s+['\"]([^'\"]+)['\"]"),
        re.compile(r"^\s*import\s+['\"]([^'\"]+)['\"]"),
        re.compile(r"\brequire\(\s*['\"]([^'\"]+)['\"]\s*\)"),
    ],
    "go": [
        re.compile(r"^\s*import\s+\w*\s*\"([^\"]+)\""),
    ],
    "rust": [
        re.compile(r"^\s*(?:pub\s+)?use\s+([\w:]+)"),
    ],
    "java": [
        re.compile(r"^\s*import\s+([\w.]+)"),
    ],
    "c": [
        re.compile(r"^\s*#include\s*[<\"]([^>\"]+)[>\"]"),
    ],
    "cpp": [
        re.compile(r"^\s*#include\s*[<\"]([^>\"]+)[>\"]"),
    ],
}

# Token scanner for cross-file symbol references.
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Clamp for referenced-symbol computation on pathological files.
_MAX_REFERENCE_TOKENS = 50_000


def _connection(engine) -> Optional[sqlite3.Connection]:
    conn = getattr(getattr(engine, "_store", None), "_conn", None)
    return conn if conn is not None else None


def _ensure_connection(engine) -> Optional[sqlite3.Connection]:
    """Return the store connection, creating the codegraph table if bound."""
    conn = _connection(engine)
    if conn is not None:
        ensure_codegraph_tables(conn)
    return conn


def _lang_for(path: str) -> str:
    return _LANG_BY_EXT.get(os.path.splitext(path)[1].lower(), "text")


def _uniquify(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _extract_symbols(content: str, lang: str) -> list[str]:
    if lang not in _SYMBOL_PATTERNS:
        return []
    found: list[str] = []
    for line in content.splitlines():
        for pattern in _SYMBOL_PATTERNS[lang]:
            match = pattern.match(line)
            if match:
                found.append(match.group(1))
    return _uniquify(found)


def _extract_imports(content: str, lang: str) -> list[str]:
    if lang not in _IMPORT_PATTERNS:
        return []
    found: list[str] = []
    in_go_import_block = False
    for line in content.splitlines():
        # Go's grouped import block needs a tiny state machine because the
        # module strings are bare quoted literals on their own lines.
        if lang == "go":
            stripped = line.strip()
            if stripped == "import (":
                in_go_import_block = True
                continue
            if stripped == ")":
                in_go_import_block = False
                continue
            if in_go_import_block:
                quoted = re.match(r'^\s*"?([^"\s]+)"?\s*$', line)
                if quoted and not quoted.group(1).startswith("//"):
                    # Strip any leading alias token on grouped import lines.
                    part = quoted.group(1)
                    if " " in part:
                        part = part.split()[-1]
                    if part not in ('"', ""):
                        found.append(part.strip('"'))
                continue
        for pattern in _IMPORT_PATTERNS[lang]:
            match = pattern.search(line)
            if match:
                found.append(match.group(1))
                break
    return _uniquify(found)


def _ignored(name: str, rel_dir: str, patterns: list[str]) -> bool:
    """True when a directory should be pruned from the walk."""
    segments = rel_dir.split(os.sep) if rel_dir and rel_dir != "." else []
    for raw in patterns:
        pat = str(raw or "").strip()
        if not pat:
            continue
        if name == pat:
            return True
        if "/" in pat:
            # Pattern with a path (e.g. "vendor/github.com") matches the
            # relative directory prefix.
            if rel_dir == pat or rel_dir.startswith(pat + os.sep):
                return True
        elif pat in segments:
            return True
    return False


def _walk_candidates(root: str, patterns: list[str], max_files: int) -> list[str]:
    candidates: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        dirnames[:] = [d for d in dirnames if not _ignored(d, rel_dir, patterns)]
        for filename in filenames:
            if len(candidates) >= max_files:
                break
            candidates.append(os.path.join(dirpath, filename))
        if len(candidates) >= max_files:
            break
    return candidates


def _parse_file(path: str) -> Optional[dict[str, Any]]:
    try:
        stat = os.stat(path)
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            content = handle.read()
    except OSError as exc:
        logger.debug("codegraph: cannot read %s: %s", path, exc)
        return None
    lang = _lang_for(path)
    return {
        "lang": lang,
        "imports": _extract_imports(content, lang),
        "declared": _extract_symbols(content, lang),
        "size": int(stat.st_size),
        "mtime": float(stat.st_mtime),
        "content": content,
    }


def _reference_tokens(content: str) -> set[str]:
    if len(content) > _MAX_REFERENCE_TOKENS:
        content = content[:_MAX_REFERENCE_TOKENS]
    return set(_TOKEN_RE.findall(content))


def index_repo(engine, *, root: str = "", incremental: bool = True) -> dict[str, Any]:
    """Walk ``root`` and (re)index changed files into ``lcm_codegraph_files``.

    Deterministic and non-parsing: language + imports + declared symbols come
    from the tiny per-language regex table. Cross-file ``referenced_symbols``
    are computed in a second pass over the declared-symbol index. Incremental
    runs skip files whose (size, mtime) are unchanged; rows for files that
    disappeared from the walk are removed.
    """
    root = str(root or "").strip()
    if not root:
        return {"indexed": 0, "skipped": 0, "errors": ["codegraph_root not set"], "removed": 0, "total_files": 0}
    if not os.path.isdir(root):
        return {"indexed": 0, "skipped": 0, "errors": [f"root is not a directory: {root}"], "removed": 0, "total_files": 0}

    conn = _ensure_connection(engine)
    if conn is None:
        return {"indexed": 0, "skipped": 0, "errors": ["LCM store not bound"], "removed": 0, "total_files": 0}

    cfg = getattr(engine, "_config", None)
    ignore = [str(p) for p in getattr(cfg, "codegraph_ignore_patterns", None) or []]
    max_files = int(getattr(cfg, "codegraph_max_files", None) or 20_000)

    candidates = _walk_candidates(root, ignore, max(1, max_files))

    known: dict[str, tuple[int, float]] = {}
    if incremental:
        try:
            for path, size, mtime in conn.execute(
                "SELECT path, size, mtime FROM lcm_codegraph_files"
            ):
                known[str(path)] = (int(size), float(mtime))
        except sqlite3.Error as exc:  # pragma: no cover - defensive
            logger.warning("codegraph: incremental read failed: %s", exc)

    parsed: dict[str, dict[str, Any]] = {}
    indexed = 0
    skipped = 0
    errors: list[str] = []
    for path in candidates:
        try:
            stat = os.stat(path)
        except OSError as exc:
            errors.append(f"{path}: {exc}")
            continue
        cached = known.get(path)
        if incremental and cached == (int(stat.st_size), float(stat.st_mtime)):
            skipped += 1
            continue
        info = _parse_file(path)
        if info is None:
            errors.append(f"{path}: unreadable")
            continue
        parsed[path] = info
        indexed += 1

    # Declared-symbol index over every file that is still part of the repo:
    # freshly parsed rows (in-memory) + unchanged rows (from the DB).
    symbol_files: dict[str, set[str]] = {}
    try:
        for db_path, db_declared in conn.execute(
            "SELECT path, declared_symbols FROM lcm_codegraph_files"
        ):
            if db_path in candidates:
                try:
                    declared = json.loads(db_declared or "[]")
                except (TypeError, ValueError):
                    declared = []
                for symbol in declared:
                    symbol_files.setdefault(str(symbol), set()).add(str(db_path))
    except sqlite3.Error as exc:  # pragma: no cover - defensive
        logger.warning("codegraph: declared index read failed: %s", exc)

    for path, info in parsed.items():
        for symbol in info["declared"]:
            symbol_files.setdefault(symbol, set()).add(path)

    # Second pass: referenced symbols = tokens matching declared symbols of
    # OTHER files (files that also declare the same symbol still count, since
    # at least one OTHER file declares it).
    now = time.time()
    for path, info in parsed.items():
        refs: list[str] = []
        for token in _reference_tokens(info["content"]):
            declaring = symbol_files.get(token)
            if not declaring:
                continue
            if any(other != path for other in declaring):
                refs.append(token)
        info["referenced"] = _uniquify(refs)
        info["indexed_at"] = now

    try:
        listed = set(candidates)
        with conn:
            # Drop rows for files that no longer exist (or moved out of the
            # walk) so queries never return dead paths. Counted before the
            # DELETE so the report is exact.
            removed = 0
            for db_path, in conn.execute("SELECT path FROM lcm_codegraph_files"):
                if db_path not in listed:
                    removed += 1
                    conn.execute("DELETE FROM lcm_codegraph_files WHERE path = ?", (db_path,))
            for path, info in parsed.items():
                conn.execute(
                    "INSERT OR REPLACE INTO lcm_codegraph_files"
                    " (path, lang, imports, declared_symbols, referenced_symbols, size, mtime, indexed_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        path,
                        info["lang"],
                        json.dumps(info["imports"]),
                        json.dumps(info["declared"]),
                        json.dumps(info["referenced"]),
                        info["size"],
                        info["mtime"],
                        info["indexed_at"],
                    ),
                )
    except sqlite3.Error as exc:  # pragma: no cover - defensive
        logger.warning("codegraph: upsert failed: %s", exc)
        return {"indexed": indexed, "skipped": skipped, "errors": [str(exc)], "removed": 0, "total_files": len(candidates)}

    return {
        "indexed": indexed,
        "skipped": skipped,
        "errors": errors,
        "removed": removed,
        "total_files": len(candidates),
    }


def query_symbol(engine, *, symbol: str, root: str = "") -> dict[str, Any]:
    """Files declaring/using ``symbol`` plus import edges.

    ``root`` is accepted for symmetry with the tool schema but the query is
    over the whole index table (the table is global per LCM database).
    """
    symbol = str(symbol or "").strip()
    conn = _connection(engine)
    if conn is None:
        return {"symbol": symbol, "error": "LCM store not bound"}
    if not symbol:
        return {"symbol": "", "declaring_files": [], "referencing_files": [], "import_edges": []}
    try:
        rows = conn.execute(
            "SELECT path, lang, imports, declared_symbols, referenced_symbols"
            " FROM lcm_codegraph_files"
        ).fetchall()
    except sqlite3.Error as exc:
        return {"symbol": symbol, "error": str(exc)}

    declaring: list[dict[str, Any]] = []
    referencing: list[str] = []
    meta: dict[str, dict[str, Any]] = {}
    for path, lang, imports_json, declared_json, referenced_json in rows:
        try:
            declared = json.loads(declared_json or "[]")
            referenced = json.loads(referenced_json or "[]")
            imports = json.loads(imports_json or "[]")
        except (TypeError, ValueError):
            declared, referenced, imports = [], [], []
        meta[str(path)] = {"lang": str(lang), "imports": imports}
        if symbol in declared:
            declaring.append({"path": str(path), "lang": str(lang), "imports": imports})
        if symbol in referenced:
            referencing.append(str(path))

    # Import edges: a referencing file imports a module whose last path/dotted
    # component matches one of the declaring files' stems.
    import_edges: list[dict[str, str]] = []
    for ref_path in referencing:
        for module in meta.get(ref_path, {}).get("imports", []):
            module_str = str(module).replace("\\", "/")
            # "util.mathx" -> "mathx", "./logger" -> "logger", "fmt" -> "fmt"
            module_base = module_str.rstrip("/").rsplit("/", 1)[-1].rsplit(".", 1)[-1]
            for decl in declaring:
                decl_base = os.path.splitext(os.path.basename(decl["path"]))[0]
                if module_base and module_base == decl_base:
                    edge = {"importer": ref_path, "imported": decl["path"], "module": str(module)}
                    if edge not in import_edges:
                        import_edges.append(edge)

    return {
        "symbol": symbol,
        "declaring_files": declaring,
        "referencing_files": referencing,
        "import_edges": import_edges,
    }


def query_file(engine, *, path: str) -> dict[str, Any]:
    """Stored metadata for one file (found=False when not indexed)."""
    path = str(path or "")
    conn = _connection(engine)
    if conn is None:
        return {"path": path, "error": "LCM store not bound"}
    try:
        row = conn.execute(
            "SELECT path, lang, imports, declared_symbols, referenced_symbols, size, mtime, indexed_at"
            " FROM lcm_codegraph_files WHERE path = ?",
            (path,),
        ).fetchone()
    except sqlite3.Error as exc:
        return {"path": path, "error": str(exc)}
    if row is None:
        return {"path": path, "found": False}
    try:
        imports = json.loads(row[2] or "[]")
        declared = json.loads(row[3] or "[]")
        referenced = json.loads(row[4] or "[]")
    except (TypeError, ValueError):
        imports, declared, referenced = [], [], []
    return {
        "path": row[0],
        "found": True,
        "lang": row[1],
        "imports": imports,
        "declared_symbols": declared,
        "referenced_symbols": referenced,
        "size": row[5],
        "mtime": row[6],
        "indexed_at": row[7],
    }


def codegraph_status(engine) -> dict[str, Any]:
    """Counts, configured root, and last indexed time for the graph."""
    cfg = getattr(engine, "_config", None)
    enabled = bool(getattr(cfg, "codegraph_enabled", False))
    root = str(getattr(cfg, "codegraph_root", None) or "")
    conn = _connection(engine)
    if conn is None:
        return {"enabled": enabled, "root": root or None, "file_count": 0, "symbol_count": 0, "last_indexed_at": None}
    try:
        file_count = conn.execute("SELECT COUNT(*) FROM lcm_codegraph_files").fetchone()[0]
        symbol_count = 0
        last_indexed_at = None
        for declared_json, indexed_at in conn.execute(
            "SELECT declared_symbols, indexed_at FROM lcm_codegraph_files"
        ):
            try:
                symbol_count += len(json.loads(declared_json or "[]"))
            except (TypeError, ValueError):
                pass
            if last_indexed_at is None or (indexed_at or 0) > last_indexed_at:
                last_indexed_at = indexed_at
    except sqlite3.Error as exc:
        return {"enabled": enabled, "root": root or None, "error": str(exc)}
    return {
        "enabled": enabled,
        "root": root or None,
        "file_count": int(file_count),
        "symbol_count": int(symbol_count),
        "last_indexed_at": last_indexed_at,
    }