"""Output token limits for replies and classifiers."""

import os

SPECIALIST_DEFAULT = 8192
GENERALIST_DEFAULT = 4096
CLASSIFIER_DEFAULT = 200


def _max_tokens(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    digits = raw.removeprefix("+")
    if not digits.isascii() or not digits.isdecimal():
        raise RuntimeError(f"{name} must be a positive integer")
    value = int(digits)
    if value <= 0:
        raise RuntimeError(f"{name} must be a positive integer")
    return value


def specialist_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_SPECIALIST_MAX_TOKENS", SPECIALIST_DEFAULT)


def generalist_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_GENERALIST_MAX_TOKENS", GENERALIST_DEFAULT)


def classifier_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_CLASSIFIER_MAX_TOKENS", CLASSIFIER_DEFAULT)
