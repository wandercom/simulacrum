"""Shared Anthropic request options and text extraction.

Responses may lead with a thinking content block, so callers scan for the
first non-blank text-type block rather than assume `resp.content[0]`. If
thinking uses up `max_tokens` before any text, `first_text` raises instead of
returning "" so callers don't silently fall back.
"""

from __future__ import annotations

import re

_CLAUDE_5_FAMILY = re.compile(r"^claude-(fable|opus|sonnet|haiku)-5($|-)")


def anthropic_kwargs(model: str) -> dict:
    """Use low-effort adaptive thinking for Claude 5 models."""
    if _CLAUDE_5_FAMILY.match(model):
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}
    return {}


class TruncatedResponseError(RuntimeError):
    """The model hit max_tokens before writing any text."""


def first_text(resp) -> str:
    """First non-blank text-type content block's text, stripped.

    Empty string if the model wrote no text. Raises TruncatedResponseError if
    it stopped at max_tokens without any non-blank text (thinking used the
    budget).
    """
    for block in resp.content:
        if getattr(block, "type", "") == "text" and block.text.strip():
            return block.text.strip()
    if getattr(resp, "stop_reason", None) == "max_tokens":
        raise TruncatedResponseError(
            "model hit max_tokens before writing any text; raise max_tokens "
            "or use a model whose thinking can be turned off"
        )
    return ""
