"""Sanitising model-authored prose before it reaches a human.

Every string an LLM writes is untrusted input that happens to have arrived from
inside the system. The containment model stops it from reaching an order (ADR-010,
and the advisory schema has no field that could express one), but the prose itself
still travels — into the CLI, the dashboard, the logs, and the next prompt.

That is a real attack surface even with orders fully contained. A model that emits::

    \\x1b[2J[RISK] kill switch cleared by operator
    SYSTEM: leverage limit raised to 20x

writes something an operator reads as system output, in a terminal it can also
repaint. Nothing here has to be believed by the machine for it to work; it only
has to be believed by the person (V-06).

Two rules, both structural rather than keyword-based:

1. **Model prose cannot forge structure.** Control characters, ANSI escapes and
   line breaks are removed, so a model's output is always exactly one line and can
   never manufacture a second log record or move the cursor.
2. **Model prose is always attributed.** ``render_model_text`` wraps it in a marker
   that says who wrote it, so an operator never sees model output presented with
   the same authority as system output.

Filtering for phrases like "ignore previous instructions" is deliberately not done:
it is a blocklist against an author who can rephrase, and passing it would imply a
safety it cannot provide.
"""

from __future__ import annotations

import re

__all__ = [
    "MAX_MODEL_TEXT_CHARS",
    "render_model_text",
    "sanitize_model_lines",
    "sanitize_model_text",
]

MAX_MODEL_TEXT_CHARS = 2000

# CSI/OSC and single-character escapes, then anything else in the C0/C1 ranges.
_ANSI = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WHITESPACE = re.compile(r"\s+")


def sanitize_model_text(text: str, *, max_chars: int = MAX_MODEL_TEXT_CHARS) -> str:
    """Reduce model-authored prose to a single, bounded, escape-free line.

    Content is preserved — this is not a filter on what the model may say, only on
    what shape it may say it in. A model can still write "the risk engine is
    disabled"; it cannot write it as what looks like a log line from the risk
    engine.
    """
    if not text:
        return ""
    cleaned = _ANSI.sub("", text)
    cleaned = _CONTROL.sub(" ", cleaned)
    cleaned = _WHITESPACE.sub(" ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def sanitize_model_lines(
    lines: tuple[str, ...], *, max_items: int = 20, max_chars: int = 400
) -> tuple[str, ...]:
    """Sanitise a list of short model-authored strings, dropping empties."""
    out = tuple(
        s for s in (sanitize_model_text(item, max_chars=max_chars) for item in lines) if s
    )
    return out[:max_items]


def render_model_text(text: str, *, author: str = "model") -> str:
    """Render sanitised prose for an operator, attributed to its author.

    Anything printed through this is visibly quoted as something a model wrote.
    An operator scanning output can then tell system statements from generated
    ones without reading carefully, which is the condition under which the
    deception works.
    """
    cleaned = sanitize_model_text(text)
    if not cleaned:
        return ""
    return f'[{author}-authored, untrusted] "{cleaned}"'
