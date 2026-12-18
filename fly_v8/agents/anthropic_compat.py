"""Shared Anthropic request options and text extraction.

Responses may lead with a thinking content block and may split their text
across several text blocks, so replies and classifiers read every text block
with `all_text` rather than assume `resp.content[0]`. `first_text` returns only
the first non-blank text block and raises if thinking used up `max_tokens`
before any text.
"""

from __future__ import annotations

import re

_CLAUDE_5_FAMILY = re.compile(r"^claude-(fable|opus|sonnet|haiku)-5($|-)")


def anthropic_kwargs(model: str) -> dict:
    """Use low-effort adaptive thinking for Claude 5 models."""
    if _CLAUDE_5_FAMILY.match(model):
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}
    return {}


# A reply is complete only when it ends normally. Any other stop (a limit, a
# refusal, a pause, or none) means the text is incomplete. Truncated is the
# subset where a limit cut it off.
REPLY_COMPLETE_STOP_REASON = "end_turn"
REPLY_TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})


class TruncatedResponseError(RuntimeError):
    """The model hit max_tokens before writing any text."""


class ClassifierError(RuntimeError):
    """A classifier gave no usable label, even after its bounded retry."""


CLASSIFIER_MAX_TOKENS = 200
CLASSIFIER_RETRY_MAX_TOKENS = 1024


def retry_max_tokens(first: int) -> int:
    """Budget for the single classifier retry: at least 1024, and never below
    twice the first attempt, so a raised first budget still retries larger."""
    return max(CLASSIFIER_RETRY_MAX_TOKENS, 2 * first)


def classify(client, *, model: str, prompt: str, tag: str, labels: tuple[str, ...],
             name: str, max_tokens: int = CLASSIFIER_MAX_TOKENS) -> tuple[str, str]:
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
    any other finish is retried once with a larger budget (`max_tokens` for
    the first attempt, `retry_max_tokens(max_tokens)` for the retry; 200 and
    1024 by default); if that also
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
    for budget in (max_tokens, retry_max_tokens(max_tokens)):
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
