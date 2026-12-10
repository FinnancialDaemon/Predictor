"""The REST API (design.md S14, predictor.md section 5): read-only `/v1` routes, stdlib HTTP, loopback only.

    GET /v1/health                  public
    GET /v1/scores?thesis_id=       scope read; also limit (1-200) and after (the previous next_after)
    GET /v1/scores/{thesis_id}      scope read
    GET /v1/models                  scope read

Pattern of the Screener's `api.py`: a ROUTES tuple and `PredictorApp.handle(method, path, headers, body, client)`, so every
route is tested without a socket. Rules no route bypasses: every response has the envelope (`as_of`, `provider`, `quality`,
`status`) and `Cache-Control: no-store`; no exception text, SQL or path reaches a client; no route writes (any other method is
405); the token's scope is checked before the handler; every authenticated call is audited as endpoint template + status.
The owner's minimum: while `min_sample_size` is unset every figure route refuses with 503 `not_configured` naming it, and a score or
an evaluation whose sample is below it is not served (`status: below_minimum`, `score: null`).
The owner's optional settings `rate_limit_per_min` (per token) and `lockout_failures` + `lockout_seconds` (failed tokens per address) are read per request; unset means no limit and no lockout (memory only, nothing is written).
"""
from __future__ import annotations

import ipaddress
import json
import re
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__, settings
from .auth import AuthError
from .errors import ConfigError, DatabaseError, SettingMissing

PROVIDER = "predictor"
API_PREFIX = "/v1"
MAX_BODY = 4096
DEFAULT_LIMIT, MAX_LIMIT = 50, 200
RULE = "predictor request validation"
THESIS_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,119}\Z")      # the Hub's thesis id shape
DIGITS_RE = re.compile(r"^[0-9]{1,18}\Z")


class ApiError(Exception):
    def __init__(self, status: int, code: str, reason: str, extra: dict | None = None):
        super().__init__(reason)
        self.status, self.code, self.reason, self.extra = status, code, reason, extra or {}

    def body(self) -> dict:
        return {"code": self.code, "reason": self.reason, "rule": RULE, **self.extra}


def _fail(status, code, reason, **extra):
    raise ApiError(status, code, reason, extra)


@dataclass
class Response:
    status: int
    body: dict | None = None
    headers: dict = field(default_factory=dict)


@dataclass
class Session:
    """What one request uses: a token service, the store and a closer (a database connection in the daemon)."""
    tokens: object
    data: object
    close: object = lambda: None


@dataclass
class ApiContext:
    open_session: object          # callable() -> Session; raises DatabaseError when the database is unreachable
    clock: object


@dataclass(frozen=True)
class Route:
    method: str
    template: str
    handler: str
    scope: str | None            # None = public
    pattern: re.Pattern = field(default=None, compare=False, repr=False)


def _route(method, template, handler, scope) -> Route:
    regex = re.sub(r"\{(\w+)\}", lambda m: f"(?P<{m.group(1)}>[^/]+)", template)
    return Route(method, template, handler, scope, re.compile(f"^{regex}$"))


P = API_PREFIX
ROUTES = (
    _route("GET", f"{P}/health", "health", None),
    _route("GET", f"{P}/scores", "scores", "read"),
    _route("GET", f"{P}/scores/{{thesis_id}}", "score", "read"),
    _route("GET", f"{P}/models", "models", "read"),
)


# ---- JSON without float: Decimal is written from its string ---------------------------------------------------------
def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _plain(v):
    if isinstance(v, Decimal):
        return format(v, "f")
    if isinstance(v, datetime):
        return _iso(v)
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def encode(value) -> str:
    return json.dumps(_plain(value), sort_keys=False, separators=(",", ":"), allow_nan=False)


def _unknown(query, allowed):
    extra = sorted(set(query) - set(allowed))
    if extra:
        _fail(422, "unknown_parameter", f"unknown parameter: {', '.join(extra)}")


def _limit(query) -> int:
    raw = query.get("limit")
    if raw is None:
        return DEFAULT_LIMIT
    if not re.fullmatch(r"[0-9]{1,9}", raw) or int(raw) < 1:
        _fail(422, "invalid_field", "limit must be a whole number from 1")
    return min(int(raw), MAX_LIMIT)                 # capped, not refused (the answer shows the limit applied)


def _after(query) -> int:
    raw = query.get("after")
    if raw is None:
        return 0
    if not DIGITS_RE.match(raw):
        _fail(422, "invalid_field", "after must be the digits of a previous next_after")
    return int(raw)


class _Rate:
    """Requests per key inside a sliding window, on the injected clock. A refused request is not recorded (it costs no quota)."""

    def __init__(self, clock):
        self.clock = clock
        self._hits: dict = {}
        self._lock = threading.Lock()

    def _sweep(self, seconds):
        edge = self.clock.now() - timedelta(seconds=seconds)
        for k in [k for k, d in self._hits.items() if not d or d[-1] <= edge]:
            del self._hits[k]

    def allow(self, key, limit, seconds) -> bool:
        with self._lock:
            now = self.clock.now()
            self._sweep(seconds)                    # keys of idle tokens are released, so the table stays as small as the live set
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - timedelta(seconds=seconds):
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True

    def size(self) -> int:
        with self._lock:
            return len(self._hits)


class _Lockout:
    """Failures per address inside `seconds`; reaching `failures` locks the address until `seconds` after that moment."""

    def __init__(self, clock):
        self.clock = clock
        self._state: dict = {}                      # key -> [deque of failure times, locked_until | None]
        self._lock = threading.Lock()

    def _sweep(self, seconds):
        now = self.clock.now()
        edge = now - timedelta(seconds=seconds)
        for k in [k for k, (d, until) in self._state.items() if (until is None or until <= now) and (not d or d[-1] <= edge)]:
            del self._state[k]

    def locked(self, key) -> bool:
        with self._lock:
            st = self._state.get(key)
            return bool(st and st[1] is not None and st[1] > self.clock.now())

    def fail(self, key, failures, seconds) -> None:
        with self._lock:
            now = self.clock.now()
            self._sweep(seconds)
            st = self._state.setdefault(key, [deque(), None])
            st[0].append(now)
            while st[0] and st[0][0] <= now - timedelta(seconds=seconds):
                st[0].popleft()
            if len(st[0]) >= failures:
                st[0].clear()
                st[1] = now + timedelta(seconds=seconds)

    def size(self) -> int:
        with self._lock:
            return len(self._state)


class PredictorApp:
    def __init__(self, ctx: ApiContext):
        self.ctx = ctx
        self._rate = _Rate(ctx.clock)
        self._failures = _Lockout(ctx.clock)

    @staticmethod
    def route_table() -> list[dict]:
        return [{"method": r.method, "path": r.template, "scope": r.scope} for r in ROUTES]

    # ---- entry point ------------------------------------------------------------------------------
    def handle(self, method: str, raw_path: str, headers: dict, body: bytes = b"", client: str = "-") -> Response:
        headers = {k.lower(): v for k, v in headers.items()}
        url = urlparse(raw_path)
        query = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        try:
            route, params = self._match(method, url.path)
            if len(body) > MAX_BODY:
                _fail(413, "body_too_large", f"bodies are limited to {MAX_BODY} bytes")
            response = self._run(route, params, query, headers, client)
        except ApiError as e:
            response = Response(e.status, e.body())
            if e.status == 405:
                response.headers["Allow"] = response.body.pop("allow")
        except DatabaseError:
            response = Response(503, {"code": "not_ready", "reason": "the database is not available", "rule": RULE})
        except Exception:  # noqa: BLE001 - no exception text, path or SQL reaches a client
            response = Response(500, {"code": "internal_error", "reason": "internal error", "rule": RULE})
        return self._decorate(response)

    def _decorate(self, response: Response) -> Response:
        if response.body is not None:
            quality = response.body.pop("_quality", "n/a")
            status = response.body.pop("_status", None) or "ready"
            response.body = _plain({"as_of": _iso(self.ctx.clock.now()), "provider": PROVIDER, "quality": quality, "status": status,
                                    **response.body})
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    def _match(self, method, path):
        allowed = []
        for route in ROUTES:
            m = route.pattern.match(path)
            if m:
                if route.method == method:
                    return route, {k: unquote(v) for k, v in m.groupdict().items()}
                allowed.append(route.method)
        if allowed:
            _fail(405, "method_not_allowed", f"{method} is not allowed here", allow=", ".join(allowed))
        _fail(404, "not_found", "no such route")

    # ---- authentication, audit ---------------------------------------------------------------------
    def _run(self, route, params, query, headers, client) -> Response:
        session = self.ctx.open_session()
        try:
            if route.scope is None:
                return self._call(route, params, query, session)
            token = self._bearer(headers)
            if token is None:
                _fail(401, "unauthenticated", "a bearer token is required")
            have = session.data.get_settings()
            lock = self._lockout(have)
            key = client                      # per address: a changed token text must not start a fresh count
            if lock and self._failures.locked(key):
                _fail(429, "too_many_failures", "too many failed attempts from this address; wait")
            info = self._verify(session, token, route, key, lock)
            endpoint, status = f"{route.method} {route.template}", 500
            try:
                if "rate_limit_per_min" in have and not self._rate.allow(info.id, int(have["rate_limit_per_min"]), 60):
                    _fail(429, "rate_limited", "too many requests for this token; wait a minute")
                response = self._call(route, params, query, session)
                status = response.status
                return response
            except ApiError as e:
                status = e.status
                raise
            finally:
                session.tokens.audit_call(info.id, endpoint, status)
        finally:
            session.close()

    @staticmethod
    def _bearer(headers):
        scheme, _, value = headers.get("authorization", "").partition(" ")
        return value.strip() if scheme.lower() == "bearer" and value.strip() else None

    @staticmethod
    def _lockout(have):
        """(failures, seconds) when the owner set both, else None (no lockout)."""
        if "lockout_failures" in have and "lockout_seconds" in have:
            return int(have["lockout_failures"]), int(have["lockout_seconds"])
        return None

    def _verify(self, session, token, route, key, lock):
        try:
            return session.tokens.verify(token, required_scope=route.scope)
        except AuthError as e:
            if e.reason.startswith("missing scope"):
                if e.token_id:
                    session.tokens.audit_call(e.token_id, f"{route.method} {route.template}", 403)
                _fail(403, "forbidden", e.reason)
            if lock:
                self._failures.fail(key, lock[0], lock[1])
            _fail(401, "unauthenticated", e.reason)

    def _call(self, route, params, query, session) -> Response:
        result = getattr(self, f"_h_{route.handler}")(params, query, session)
        return result if isinstance(result, Response) else Response(200, result)

    # ---- the owner's minimum ------------------------------------------------------------------------
    @staticmethod
    def _min_sample(session) -> int:
        try:
            return int(settings.require(session.data.get_settings(), settings.REQUIRED_FOR_SERVE)["min_sample_size"])
        except SettingMissing as e:
            _fail(503, "not_configured", f"no figure is served: {e.key} is not set by the owner (no default exists)", missing=[e.key])

    @staticmethod
    def _score_view(row: dict, min_sample: int) -> dict:
        below = row["sample_size"] < min_sample
        return {"thesis_id": row["thesis_id"], "score": None if below or row["score"] is None else row["score"],
                "model_version": row["model_version"], "trained_from": row["trained_from"], "trained_through": row["trained_through"],
                "sample_size": row["sample_size"], "status": "below_minimum" if below else row["status"]}

    # ---- handlers -----------------------------------------------------------------------------------
    def _h_health(self, params, query, session):
        try:
            session.data.ping()
        except DatabaseError:
            raise
        except Exception:  # noqa: BLE001
            _fail(503, "not_ready", "the database is not available")
        return {"version": __version__, "healthy": True}

    def _h_scores(self, params, query, session):
        _unknown(query, {"thesis_id", "limit", "after"})
        tid = query.get("thesis_id")
        if tid is not None and not THESIS_ID_RE.match(tid):
            _fail(422, "invalid_field", "thesis_id is not a thesis id")
        limit, after = _limit(query), _after(query)
        min_sample = self._min_sample(session)
        rows, nxt = session.data.scores(thesis_id=tid, after=after, limit=limit)
        return {"scores": [self._score_view(r, min_sample) for r in rows], "limit": limit,
                "next_after": None if nxt is None else str(nxt)}

    def _h_score(self, params, query, session):
        _unknown(query, set())
        min_sample = self._min_sample(session)
        tid = params["thesis_id"]
        row = session.data.latest_score(tid) if THESIS_ID_RE.match(tid) else None
        if row is not None:
            return {"score": self._score_view(row, min_sample)}
        if THESIS_ID_RE.match(tid) and session.data.latest_model() is None:
            return {"score": {"thesis_id": tid, "score": None, "model_version": None, "trained_from": None, "trained_through": None,
                              "sample_size": None, "status": "no_model"}}
        _fail(404, "not_found", "no score for this thesis")

    def _h_models(self, params, query, session):
        _unknown(query, set())
        min_sample = self._min_sample(session)
        out = []
        for m in session.data.models():
            ev = session.data.evaluations(m["version"])
            shown = m["sample_size"] >= min_sample
            out.append({"version": m["version"], "kind": m["kind"], "trained_from": m["trained_from"],
                        "trained_through": m["trained_through"], "sample_size": m["sample_size"], "created_at": m["created_at"],
                        "evaluation": ev[-1]["summary"] if ev and shown else None})
        return {"models": out}


# ---- the socket server ----------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "predictor"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 10

    def log_message(self, *args):     # no access log: nothing of a request is written
        pass

    def _send(self, status, body, headers=None):
        data = encode(body).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _dispatch(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self.close_connection = True
            return self._send(400 if length < 0 else 413, {"code": "bad_request", "reason": "bad or oversized body", "rule": RULE})
        body = self.rfile.read(length) if length else b""
        r = self.server.app.handle(self.command, self.path, dict(self.headers), body, self.client_address[0])
        self._send(r.status, r.body, r.headers)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _dispatch


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _Server(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True


def make_server(ctx: ApiContext, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Create (not start) the server. Loopback only: any other host is refused."""
    if not _is_loopback(host):
        raise ConfigError(f"refusing to bind {host}: the predictor API is plain HTTP on loopback only")
    server = _Server((host, port), Handler)
    server.app = PredictorApp(ctx)
    return server
