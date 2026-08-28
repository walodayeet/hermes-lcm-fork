"""Optional semantic intake gate over derived stores (feature G).

Sits ABOVE the derived-store write paths ONLY (assertion-extraction publish,
standing-rule add, typed-memory add). The lossless RAW ingest path is never
gated — that stays the engine's contract. When the gate is disabled
(default), every write path keeps its exact prior behavior.

Semantics: before persisting a derived entry, ask the configured model
"would a future agent act differently if it knew this?" and drop the entry
on an unambiguous NO. Every failure keeps the entry (fail-open): a curator
model timeout or garbage answer must never lose data.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

DERIVED_KINDS = frozenset({"fact", "rule", "memory", "decision"})

_BUILTIN_PROMPT = (
    "You are the intake curator for a durable memory system. Decide whether "
    "the derived entry below is worth persisting.\n"
    "Ask: would a future agent act differently if it knew this?\n"
    "If the entry would change no future decision or action, it is noise; answer NO.\n"
    "Answer with exactly one word: YES or NO.\n"
    "derived_kind: {derived_kind}\n"
    "derived_entry:\n{content}"
)

_CALL_TIMEOUT_SECONDS = 15.0
# Prompt input cap for the derived content (keeps gate calls cheap).
_MAX_GATE_CONTENT_CHARS = 4_000

# In-memory decision cache keyed on (derived_kind, content sha256) so repeat
# writes of the same entry do not burn another model call.
_CACHE: dict[tuple[str, str], bool] = {}
_CACHE_LOCK = threading.Lock()


def _content_key(content: str) -> str:
    return hashlib.sha256(str(content or "").encode("utf-8")).hexdigest()


def gate_enabled(engine) -> bool:
    config = getattr(engine, "_config", None)
    return bool(config is not None and getattr(config, "intake_gate_enabled", False))


def _resolved_model(engine) -> str:
    """intake_gate_model, else the extraction/summary model chain (mirrors
    engine._assertion_extraction_model). Empty model = Hermes auxiliary default."""
    config = getattr(engine, "_config", None)
    if config is None:
        return ""
    return str(
        getattr(config, "intake_gate_model", "")
        or getattr(config, "assertion_extraction_model", "")
        or getattr(config, "extraction_model", "")
        or getattr(config, "summary_model", "")
        or ""
    )


def _call_gate_llm(prompt: str, model: str, timeout_seconds: float = _CALL_TIMEOUT_SECONDS) -> str:
    """One bounded auxiliary-model call; mirrors assertion_extraction's seam."""
    from agent.auxiliary_client import call_llm

    from .escalation import _strip_reasoning_blocks
    from .model_routing import apply_lcm_model_route

    call_kwargs: dict[str, Any] = {
        "task": "intake_gate",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 16,
        "timeout": timeout_seconds,
    }
    apply_lcm_model_route(call_kwargs, model)
    response = call_llm(**call_kwargs)
    content = response.choices[0].message.content
    if not isinstance(content, str):
        content = str(content) if content else ""
    return _strip_reasoning_blocks(content).strip()


def _parse_verdict(text: str) -> bool:
    """Unambiguous NO drops the entry; every other answer keeps it (fail-open)."""
    stripped = str(text or "").strip()
    if not stripped:
        return True
    first_line = stripped.splitlines()[0].strip().rstrip(".").strip()
    token = first_line.split()[0].upper() if first_line.split() else ""
    if token == "NO":
        return False
    return True


def derived_content_for_extraction(extraction) -> str:
    """Compact gate-visible text for one extracted assertion batch (feature G).

    ``AssertionExtraction`` objects are duck-typed here so the gate has no
    hard import; a malformed extraction still yields a truthful string.
    """
    try:
        lines: list[str] = []
        for assertion in getattr(extraction, "assertions", ()) or ():
            value = getattr(assertion, "value_text", "") or getattr(
                assertion, "object_value", ""
            )
            lines.append(
                f"{getattr(assertion, 'subject_key', '') or ''} "
                f"{getattr(assertion, 'predicate_key', '') or ''} = {value}"
            )
        for relation in getattr(extraction, "relations", ()) or ():
            lines.append(
                f"{getattr(relation, 'relation_type', '') or ''}: "
                f"{getattr(relation, 'from_assertion_id', '') or ''} -> "
                f"{getattr(relation, 'to_assertion_id', '') or ''}"
            )
        return "\n".join(lines) if lines else str(extraction)
    except Exception:
        return str(extraction)


def decide_keep(engine, *, content: str, derived_kind: str) -> bool:
    """Return whether a derived-store entry should be persisted. Fail-open.

    Never called on the raw ingest path. When the gate is disabled this
    returns True without touching a model.
    """
    if not gate_enabled(engine):
        return True
    kind = str(derived_kind or "").strip().lower()
    if kind not in DERIVED_KINDS:
        kind = "fact"
    cache_key = (kind, _content_key(content))
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if cached is not None:
            return cached

    config = getattr(engine, "_config", None)
    prompt = str(getattr(config, "intake_gate_prompt", "") or "").strip()
    if not prompt:
        prompt = _BUILTIN_PROMPT.format(
            derived_kind=kind,
            content=str(content or "")[:_MAX_GATE_CONTENT_CHARS],
        )
    model = _resolved_model(engine)
    try:
        answer = _call_gate_llm(prompt, model)
        keep = _parse_verdict(answer)
    except Exception as exc:
        logger.warning("intake gate model call failed; keeping entry: %s", exc)
        keep = True

    with _CACHE_LOCK:
        _CACHE[cache_key] = keep
    return keep