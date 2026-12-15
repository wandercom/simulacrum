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

    Body fields go through `extra_body`, not as named kwargs: older SDKs such
    as 0.40.0 have no `thinking` or `output_config` parameter on
    messages.create, and downstream builds may not install the version pinned
    in fly_v8/requirements.txt. Every SDK version accepts `extra_body` and
    merges it into the request JSON as-is.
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


def classify(client, *, model: str, prompt: str, tag: str, labels: tuple[str, ...],
             name: str) -> tuple[str, str]:
    """Run a one-shot classifier whose documented output is a `<TAG>: <label>`
    line and a `REASON: <one sentence>` line.

    The whole reply is validated: the text of every text block, not just the
    first. A reply counts only if

    - it finished normally (`stop_reason == "end_turn"`, the only completion
      a one-shot, no-tools call should produce; `refusal`,
      `model_context_window_exceeded`, `max_tokens` and anything else are
      never treated as a classification), and
    - every line that starts with `<TAG>:` (a decision line), in any text
      block, is exactly `<TAG>: <label>` for one of `labels`, and those lines
      name a single label.

    Only decision lines are decisions. A label mentioned elsewhere (in the
    REASON, mid-line, or with no decision line at all, as in "this does not
    match MODE: A") neither decides nor conflicts, and a tag inside another
    word ("SUBPHASE: ...") is not a decision line. Line endings are
    normalized first, so CRLF replies parse like LF ones.

    A malformed decision line, such as an echoed format line
    (`MODE: A | DEFAULT`), conflicting decision lines, no decision line, or
    any other finish is retried once with a larger budget; if that also
    fails, ClassifierError is raised. `model_context_window_exceeded` raises
    at once: the same prompt with a larger output budget frees no context, so
    a retry would only re-send a prompt that already fills the window. In
    every case ClassifierError is raised instead of silently picking a default or
    the first match. The error names the problem, stop reason and budget, and
    only labels from `labels`; it never includes reply text, which can echo
    user dialog into logs.
    """
    tag_line = re.compile(rf"^[ \t]*{re.escape(tag)}[ \t]*:(.*)$", re.MULTILINE)
    exact = re.compile(rf"[ \t]*({'|'.join(map(re.escape, labels))})[ \t]*")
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
        decisions = [m.group(1) for m in tag_line.finditer(text)]
        malformed = sum(1 for d in decisions if not exact.fullmatch(d))
        found = sorted({exact.fullmatch(d).group(1) for d in decisions if exact.fullmatch(d)})
        if stop_reason == "end_turn" and not malformed and len(found) == 1:
            reason = re.search(r"^[ \t]*REASON[ \t]*:[ \t]*(.+)$", text, re.MULTILINE)
            return found[0], reason.group(1).strip() if reason else ""
        if stop_reason == "max_tokens":
            problem = "truncated at max_tokens"
        elif stop_reason == "model_context_window_exceeded":
            problem = "truncated: context window exceeded"
        elif stop_reason == "refusal":
            problem = "refused"
        elif stop_reason != "end_turn":
            problem = f"unexpected stop_reason {stop_reason!r}"
        elif malformed:
            problem = f"{malformed} malformed {tag} line(s)"
        elif len(found) > 1:
            problem = f"conflicting labels {found}"
        else:
            problem = f"no {tag} line"
        attempts.append(f"{problem} (max_tokens={budget}, stop_reason={stop_reason!r}, "
                        f"{len(decisions)} {tag} line(s), {len(text)} chars)")
        if stop_reason == "model_context_window_exceeded":
            break  # a larger output budget can't free context; don't retry
    raise ClassifierError(
        f"{name} classifier gave no single unambiguous label in {len(attempts)} attempts: "
        + "; ".join(attempts)
    )


def all_text(resp) -> str:
    """Every text-type content block's text, stripped and joined with newlines.

    Line endings are normalized to LF. Thinking and other non-text blocks are
    not output and are left out.
    """
    return "\n".join(
        block.text.replace("\r\n", "\n").replace("\r", "\n").strip() for block in resp.content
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
