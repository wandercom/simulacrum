"""Output token limits for replies and classifiers."""

import os

SPECIALIST_DEFAULT = 8192
GENERALIST_DEFAULT = 4096
CLASSIFIER_DEFAULT = 200

# The Anthropic SDK refuses a non-streaming request whose max_tokens implies more
# than 10 minutes of output (above 21,333 tokens), so the Anthropic limits stop
# there. The classifier limit stops at half, so its doubled retry fits too. The
# generalist is OpenAI and has no such ceiling here.
MAX_NON_STREAMING_TOKENS = 21333
CLASSIFIER_MAX = MAX_NON_STREAMING_TOKENS // 2


def _max_tokens(name: str, default: int, maximum: int | None = None) -> int:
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
        raise RuntimeError(f"{name} must be at most {maximum} "
                           "(the Anthropic SDK requires streaming above that)")
    return value


def specialist_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_SPECIALIST_MAX_TOKENS", SPECIALIST_DEFAULT, MAX_NON_STREAMING_TOKENS)


def generalist_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_GENERALIST_MAX_TOKENS", GENERALIST_DEFAULT)


def classifier_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_CLASSIFIER_MAX_TOKENS", CLASSIFIER_DEFAULT, CLASSIFIER_MAX)
