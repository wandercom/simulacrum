"""Shared Anthropic request options and text extraction."""

from __future__ import annotations

import re

_CLAUDE_5_FAMILY = re.compile(r"^claude-(fable|opus|sonnet|haiku)-5($|-)")


def anthropic_kwargs(model: str) -> dict:
    """Use low-effort adaptive thinking for Claude 5 models."""
    if _CLAUDE_5_FAMILY.match(model):
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}
    return {}


def first_text(resp) -> str:
    """First text-type content block's text, stripped. Empty string if none."""
    for block in resp.content:
        if getattr(block, "type", "") == "text":
            return block.text.strip()
    return ""
