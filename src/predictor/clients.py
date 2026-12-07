"""The only readers of other components (IF-S31 Registrar-Hub, IF-S32 Screener): REST GET with the caller's own read token.

Rules: GET only (no write site exists in this file); the token is read from a mode-600 file at each call and never put in an
error, a log or an argument; loopback http URLs only (RULES E3); numbers arrive as `Decimal` (JSON floats are parsed with
`parse_float=Decimal`, so no figure becomes a binary float); 429 and 5xx are retried a bounded number of times, then they are
a dependency outage (`RemoteError.dependency`, exit 3). Paging follows `next_after`. No other module touches the network.
"""
from __future__ import annotations

import ipaddress
import json
import time
import urllib.error
import urllib.request
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit

from . import config
from .errors import (ConfigError, RemoteAuthError, RemoteConfigError, RemoteError, RemoteMalformed, RemoteNotConfigured,
                     RemoteNotFound)

MAX_PAGE_LIMIT = 200          # both remote APIs cap `limit` at 200 (registrar-hub.md section 8, screener.md section 6)
MAX_BODY = 8 * 1024 * 1024
RETRIES = 2
RETRY_WAIT_S = 2.0


def _loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


class RestClient:
    name = "remote"

    def __init__(self, base_url: str, token_file, timeout_s: int | float, *, page_limit: int = MAX_PAGE_LIMIT,
                 retries: int = RETRIES, sleep=None):
        try:
            p = urlsplit(base_url)
            host, _ = p.hostname, p.port
        except ValueError:
            raise RemoteConfigError(f"{self.name}: not a valid URL") from None
        if p.scheme != "http" or not _loopback(host) or p.username or p.password or p.path not in ("", "/") or p.query or p.fragment:
            raise RemoteConfigError(f"{self.name}: a loopback http URL is required, like http://127.0.0.1:8707")
        self.base = base_url.rstrip("/")
        self.token_file = Path(token_file).expanduser()
        self.timeout_s = timeout_s
        self.page_limit = max(1, min(int(page_limit), MAX_PAGE_LIMIT))
        self.retries = retries
        self.sleep = sleep or time.sleep

    # ---- transport ---------------------------------------------------------------------------------------
    def _token(self) -> str:
        try:
            config.require_secret_file(self.token_file, f"the {self.name} token file")
            token = self.token_file.read_text().strip()
        except ConfigError as e:
            raise RemoteConfigError(e.reason) from None
        except OSError:
            raise RemoteConfigError(f"the {self.name} token file cannot be read") from None
        if not token:
            raise RemoteConfigError(f"the {self.name} token file is empty")
        return token

    def get(self, path: str, query: dict | None = None) -> dict:
        url = f"{self.base}{path}" + (("?" + urlencode(query)) if query else "")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # loopback: no proxy
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self._token()}", "Accept": "application/json"})
            try:
                with opener.open(req, timeout=self.timeout_s) as r:
                    raw = r.read(MAX_BODY + 1)
                if len(raw) > MAX_BODY:
                    raise RemoteMalformed(f"{self.name}: the answer is too large")
                return self._json(raw)
            except urllib.error.HTTPError as e:
                code = self._code(e)
                if e.code in (401, 403):
                    raise RemoteAuthError(f"{self.name} refused the token (HTTP {e.code})") from None
                if e.code == 404:
                    raise RemoteNotFound(code or "not_found") from None
                if e.code == 503 and code == "not_configured":
                    raise RemoteNotConfigured(f"{self.name} answered not_configured (one of its owner settings is unset)") from None
                if e.code == 429 or e.code >= 500:
                    if attempt < self.retries:
                        self.sleep(RETRY_WAIT_S)
                        continue
                    raise RemoteError(f"{self.name} unavailable (HTTP {e.code})") from None
                raise RemoteError(f"{self.name} rejected the request (HTTP {e.code})") from None
            except (urllib.error.URLError, OSError, TimeoutError):
                if attempt < self.retries:
                    self.sleep(RETRY_WAIT_S)
                    continue
                raise RemoteError(f"{self.name} is unreachable") from None
        raise RemoteError(f"{self.name} is unreachable")        # unreachable: the loop returns or raises

    @staticmethod
    def _code(e) -> str | None:
        try:
            return json.loads(e.read(65536)).get("code")
        except (ValueError, AttributeError, OSError):
            return None

    def _json(self, raw: bytes) -> dict:
        try:
            body = json.loads(raw, parse_float=Decimal)
        except ValueError:
            raise RemoteMalformed(f"{self.name}: the answer is not JSON") from None
        if not isinstance(body, dict):
            raise RemoteMalformed(f"{self.name}: the answer is not a JSON object")
        return body

    def pages(self, path: str, key: str, query: dict | None = None):
        """Yield every row of a paged list (`{key: [...], next_after}`), following `next_after` until it is null."""
        after = None
        seen = set()
        while True:
            q = {**(query or {}), "limit": self.page_limit, **({"after": after} if after is not None else {})}
            body = self.get(path, q)
            rows = body.get(key)
            if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                raise RemoteMalformed(f"{self.name}: `{key}` is missing from the answer")
            yield from rows
            after = body.get("next_after")
            if after is None:
                return
            if after in seen:
                raise RemoteMalformed(f"{self.name}: paging does not advance")
            seen.add(after)


class HubClient(RestClient):
    """Registrar-Hub, IF-S31: `/v1/theses`, `/v1/theses/{id}/outcome`, `/v1/stats`."""
    name = "registrar-hub"

    def theses(self, origin: str | None = None):
        return self.pages("/v1/theses", "theses", {"origin": origin} if origin else None)

    def outcome(self, thesis_id: str) -> dict | None:
        """The outcome row, or None while the thesis has none (404 no_outcome)."""
        try:
            return self.get(f"/v1/theses/{quote(thesis_id, safe='')}/outcome").get("outcome")
        except RemoteNotFound:
            return None

    def stats(self) -> dict:
        return self.get("/v1/stats")


class ScreenerClient(RestClient):
    """Screener, IF-S32: `/v1/ideas`, `/v1/grades`, `/v1/runs`."""
    name = "screener"

    def ideas(self, *, ticker: str | None = None, as_of: str | None = None, horizon: str | None = None, since: str | None = None):
        q = {k: v for k, v in (("ticker", ticker), ("as_of", as_of), ("horizon", horizon), ("since", since)) if v}
        return self.pages("/v1/ideas", "ideas", q)

    def grades(self, *, since: str | None = None, horizon_days: int | None = None):
        q = {k: v for k, v in (("since", since), ("horizon_days", horizon_days)) if v is not None}
        return self.pages("/v1/grades", "grades", q)

    def runs(self, *, kind: str | None = None, limit: int = 50) -> list[dict]:
        body = self.get("/v1/runs", {**({"kind": kind} if kind else {}), "limit": min(limit, MAX_PAGE_LIMIT)})
        rows = body.get("runs")
        if not isinstance(rows, list):
            raise RemoteMalformed("screener: `runs` is missing from the answer")
        return rows
