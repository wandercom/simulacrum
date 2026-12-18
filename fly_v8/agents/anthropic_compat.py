"""Anthropic Messages API compatibility helpers, shared by dispatcher and specialist.

Two adjustments keep callers on a text-only contract across SDK and model
generations:

  1. Never send sampling parameters. Anthropic SDK 2.x targets API version
     2026-10-21, which removed `temperature`/`top_p`/`top_k` on every model;
     the SDK rejects the kwarg client-side (TypeError) before any request.
     Thinking is turned off where the model allows it. Sonnet 5.5 rejects
     `{"type": "disabled"}` but accepts `{"type": "between_tools"}`, which
     means no thinking on a call without tools. Fable, Mythos and Opus 5.5
     cannot turn thinking off, so they run at low effort to keep it short.
  2. Responses may lead with a thinking content block, so callers must scan
     for the first text-type block rather than assume `resp.content[0]`.
     If thinking uses up `max_tokens` before any text, `first_text` raises
     instead of returning "" so callers don't silently fall back.

The `temperature` argument is accepted and ignored so call sites keep their
signature.
"""

from __future__ import annotations

import re

_CLAUDE_5_FAMILY = re.compile(r"^claude-(fable|mythos|opus|sonnet|haiku)-5($|-)")
# Reject {"type": "disabled"}; thinking off is spelled {"type": "between_tools"}.
_BETWEEN_TOOLS = re.compile(r"^claude-sonnet-5-5($|-)")
# Thinking cannot be turned off at all; effort is the only control.
_THINKING_ALWAYS_ON = re.compile(r"^claude-((fable|mythos)-5|opus-5-5)($|-)")


def anthropic_kwargs(model: str, temperature: float | None = None) -> dict:
    """Model-appropriate extra kwargs for an Anthropic messages.create call.

    Body fields go through `extra_body`, not as named kwargs: the web app pins
    anthropic==0.40.0, whose messages.create has no `thinking` or
    `output_config` parameter, while the sim CLI runs SDK 2.x. `extra_body`
    is accepted by both and merged into the request JSON as-is.
    """
    del temperature  # removed from the API; kept for call-site compatibility
    if _BETWEEN_TOOLS.match(model):
        return {"extra_body": {"thinking": {"type": "between_tools"}}}
    if _THINKING_ALWAYS_ON.match(model):
        return {"extra_body": {"output_config": {"effort": "low"}}}
    if _CLAUDE_5_FAMILY.match(model):
        return {"extra_body": {"thinking": {"type": "disabled"}}}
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

    The whole reply is validated: the text of every text block, not just the
    first. A reply counts only if it finished normally (not at max_tokens)
    and contains exactly one decision: every match of `label_pattern` (one
    capture group), in any text block, names the same label. No label, a truncated reply, or two
    different labels (for example both `MODE: A` and `MODE: DEFAULT`) is
    retried once with a larger budget; if that also fails, ClassifierError is
    raised instead of silently picking a default or the first match.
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
        text = all_text(resp)
        labels = sorted({m.group(1) for m in re.finditer(label_pattern, text)})
        if len(labels) == 1 and stop_reason != "max_tokens":
            reason = re.search(r"REASON:\s*(.+)", text)
            return labels[0], reason.group(1).strip() if reason else ""
        problem = (f"conflicting labels {labels}" if len(labels) > 1
                   else "truncated" if stop_reason == "max_tokens" else "no label")
        attempts.append(f"{problem} (max_tokens={budget} stop_reason={stop_reason} text={text[:120]!r})")
    raise ClassifierError(
        f"{name} classifier gave no single unambiguous label in {len(attempts)} attempts: "
        + "; ".join(attempts)
    )


def all_text(resp) -> str:
    """Every text-type content block's text, stripped and joined with newlines.

    Thinking and other non-text blocks are not output and are left out.
    """
    return "\n".join(
        block.text.strip() for block in resp.content
        if getattr(block, "type", "") == "text" and block.text.strip()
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
