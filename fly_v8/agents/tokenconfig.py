"""Output token limits for replies and classifiers."""

import os

SPECIALIST_DEFAULT = 8192
GENERALIST_DEFAULT = 4096
CLASSIFIER_DEFAULT = 200

# The Anthropic SDK refuses a non-streaming request whose max_tokens implies more
# than 10 minutes of output (above 21,333 tokens), and caps some models lower
# (Opus 4 and 4.1 at 8,192). Anthropic limits stop at the lower of the two for the
# configured model. The classifier limit stops at half, so its retry
# (max(1024, 2 x limit)) fits too. The generalist is OpenAI and has no such
# ceiling here.
MAX_NON_STREAMING_TOKENS = 21333
CLASSIFIER_MAX = MAX_NON_STREAMING_TOKENS // 2


def anthropic_ceiling(model: str | None = None) -> int:
    """Largest non-streaming max_tokens the installed Anthropic SDK accepts for model."""
    try:  # the SDK's own per-model table; private, so fall back to the general ceiling
        from anthropic._constants import MODEL_NONSTREAMING_TOKENS
    except ImportError:  # pragma: no cover
        MODEL_NONSTREAMING_TOKENS = {}
    return min(MAX_NON_STREAMING_TOKENS,
               MODEL_NONSTREAMING_TOKENS.get(model or "", MAX_NON_STREAMING_TOKENS))


def _max_tokens(name: str, default: int, maximum: int | None = None, model: str | None = None) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    digits = raw.removeprefix("+")
    if not digits.isascii() or not digits.isdecimal():
        raise RuntimeError(f"{name} must be a positive integer")
    value = int(digits)
    if value <= 0:
        raise RuntimeError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        target = f" for {model}" if model else ""
        raise RuntimeError(f"{name} must be at most {maximum}{target} "
                           "(the Anthropic SDK requires streaming above that)")
    return value


def specialist_max_tokens(model: str | None = None) -> int:
    ceiling = anthropic_ceiling(model)
    return _max_tokens("SIMULACRUM_SPECIALIST_MAX_TOKENS", min(SPECIALIST_DEFAULT, ceiling), ceiling, model)


def generalist_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_GENERALIST_MAX_TOKENS", GENERALIST_DEFAULT)


def classifier_max_tokens(model: str | None = None) -> int:
    ceiling = anthropic_ceiling(model) // 2
    return _max_tokens("SIMULACRUM_CLASSIFIER_MAX_TOKENS", min(CLASSIFIER_DEFAULT, ceiling), ceiling, model)
