"""The owner's settings of the Predictor and their validation. NO value has a default: unset means unset (RULES D2).

The keys are the list the owner approved on 2026-12-07 (`predictor config set|unset|show`). `rate_limit_per_min`, `lockout_failures`
and `lockout_seconds` are optional: unset means no rate limit and no lockout (`doctor` says so); the lockout needs both of its keys.
The training cadence is not a setting (the Server's scheduler starts the jobs) and no acceptance threshold exists.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from .errors import ConfigError, SettingMissing

DEFAULTS: dict = {}
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
URL_KEYS = ("hub.url", "screener.url")
FILE_KEYS = ("hub.token_file", "screener.token_file")
DATE_KEYS = ("holdout.start", "holdout.end")
# key -> (low, high) inclusive: mechanical bounds only (a count of at least one; months fit a calendar), not recommendations
INT_KEYS = {"min_sample_size": (1, 999_999_999), "evaluation.train_months": (1, 1200), "evaluation.test_months": (1, 1200),
            "evaluation.step_months": (1, 1200), "http.timeout_s": (1, 300),
            "rate_limit_per_min": (1, 1_000_000), "lockout_failures": (1, 10_000), "lockout_seconds": (1, 86_400)}
OPTIONAL_KEYS = ("rate_limit_per_min", "lockout_failures", "lockout_seconds")      # unset = off
KEYS = ("min_sample_size",) + URL_KEYS + FILE_KEYS + tuple(k for k in INT_KEYS if k != "min_sample_size" and k not in OPTIONAL_KEYS) + DATE_KEYS \
       + OPTIONAL_KEYS
REQUIRED_FOR_SERVE = ("min_sample_size",)
REQUIRED_FOR_TRAIN = ("min_sample_size", "hub.url", "hub.token_file", "screener.url", "screener.token_file", "evaluation.train_months",
                      "evaluation.test_months", "evaluation.step_months", "holdout.start", "holdout.end", "http.timeout_s")
REQUIRED_FOR_SCORE = ("min_sample_size", "hub.url", "hub.token_file", "http.timeout_s")
HTTP_TIMEOUT_KEY = "http.timeout_s"
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def _url(key: str, value: str) -> str:
    try:
        p = urlsplit(value)
        host, _ = p.hostname, p.port
    except ValueError:
        raise ConfigError(f"{key}: not a valid URL") from None
    if p.scheme != "http" or host not in LOOPBACK or p.username or p.password or p.path not in ("", "/") or p.query or p.fragment:
        raise ConfigError(f"{key}: a loopback http URL is required, like http://127.0.0.1:8707")
    return value.rstrip("/")


def validate_setting(key: str, value: str) -> str:
    """The normalised value, or ConfigError. Token files are only named here (their mode is checked when used)."""
    if key not in KEYS:
        raise ConfigError(f"unknown key {key!r}; keys: {', '.join(KEYS)}")
    value = value.strip()
    if not value or "\n" in value:
        raise ConfigError(f"{key}: a one-line value is required")
    if key in URL_KEYS:
        return _url(key, value)
    if key in FILE_KEYS:
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ConfigError(f"{key}: an absolute path is required")
        return str(path)
    if key in DATE_KEYS:
        try:
            if not _DATE.match(value):
                raise ValueError
            return date.fromisoformat(value).isoformat()
        except ValueError:
            raise ConfigError(f"{key}: a date YYYY-MM-DD is required") from None
    lo, hi = INT_KEYS[key]
    if not re.fullmatch(r"[0-9]{1,9}", value) or not lo <= int(value) <= hi:
        raise ConfigError(f"{key}: an integer from {lo} to {hi} is required")
    return str(int(value))


def require(have: dict, keys) -> dict:
    """`have` when every key is set; else SettingMissing naming the first missing key (in the order of `keys`)."""
    for k in keys:
        if k not in have:
            raise SettingMissing(k)
    return have
