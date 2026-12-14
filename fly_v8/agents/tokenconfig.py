"""Output token limits for replies and classifiers."""

import os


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
    return _max_tokens("SIMULACRUM_SPECIALIST_MAX_TOKENS", 8192)


def generalist_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_GENERALIST_MAX_TOKENS", 4096)


def classifier_max_tokens() -> int:
    return _max_tokens("SIMULACRUM_CLASSIFIER_MAX_TOKENS", 200)
