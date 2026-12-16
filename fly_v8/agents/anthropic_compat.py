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


class ClassifierError(RuntimeError):
    """A classifier gave no usable label, even after its bounded retry."""


CLASSIFIER_MAX_TOKENS = 200
CLASSIFIER_RETRY_MAX_TOKENS = 1024


def classify(client, *, model: str, prompt: str, label_pattern: str,
             name: str) -> tuple[str, str]:
    """Run a one-shot `<TAG>: <label>` / `REASON:` classifier.

    A reply counts only if it finished normally (not at max_tokens) and
    contains a label matching `label_pattern` (one capture group). Otherwise
    the call is retried once with a larger budget; if that also fails,
    ClassifierError is raised instead of silently picking a default.
    """
    attempts = []
    for budget in (CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS):
        resp = client.messages.create(
            model=model,
            max_tokens=budget,
            **anthropic_kwargs(model),
            messages=[{"role": "user", "content": prompt}],
        )
        stop_reason = getattr(resp, "stop_reason", None)
        try:
            text = first_text(resp)
        except TruncatedResponseError:
            text = ""
        label = re.search(label_pattern, text)
        if label and stop_reason != "max_tokens":
            reason = re.search(r"REASON:\s*(.+)", text)
            return label.group(1), reason.group(1).strip() if reason else ""
        attempts.append(f"max_tokens={budget} stop_reason={stop_reason} text={text[:120]!r}")
    raise ClassifierError(
        f"{name} classifier gave no valid label in {len(attempts)} attempts: "
        + "; ".join(attempts)
    )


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
