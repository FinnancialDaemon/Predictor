"""Fake loopback servers for Registrar-Hub (IF-S31) and the Screener (IF-S32): same paths, paging and error shapes as the real
APIs (registrar hub_api.py and screener api.py), bearer token checked, every request recorded. Loopback only."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HUB_TOKEN = "rg_" + "a" * 16 + "_" + "b" * 64
SCR_TOKEN = "sc_" + "c" * 16 + "_" + "d" * 64


class FakeRemote:
    """routes: {path: callable(query) -> (status, body) | body}; body is dumped verbatim (numbers as written)."""

    def __init__(self, token, routes):
        self.token, self.routes, self.requests, self.fail_next = token, dict(routes), [], 0
        remote = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                u = urlparse(self.path)
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                remote.requests.append((self.command, u.path, q, self.headers.get("Authorization")))
                if remote.fail_next:
                    remote.fail_next -= 1
                    return self._send(503, {"code": "not_ready"})
                if self.headers.get("Authorization") != f"Bearer {remote.token}":
                    return self._send(401, {"code": "unauthenticated"})
                fn = remote.routes.get(u.path)
                if fn is None:
                    return self._send(404, {"code": "not_found"})
                r = fn(q)
                status, body = r if isinstance(r, tuple) else (200, r)
                self._send(status, body)

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):          # the clients never write: a write is recorded and refused
                remote.requests.append((self.command, self.path, {}, None))
                self._send(405, {"code": "method_not_allowed"})

            do_PUT = do_DELETE = do_PATCH = do_POST

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def paged(rows, key, seq="seq"):
    """A paging handler like the real ones: `after` is the last seq of the previous page, `limit` caps the page."""
    def handler(q):
        after, limit = int(q.get("after", 0)), int(q.get("limit", 50))
        rest = [r for r in rows if r[seq] > after]
        page = rest[:limit]
        out = [{k: v for k, v in r.items() if k != seq} for r in page]
        return {key: out, "limit": limit, "next_after": str(page[-1][seq]) if len(rest) > limit else None}
    return handler


def thesis(n, ticker="AAA", plan_date="2026-01-05"):
    return {"seq": n, "thesis_id": f"t{n:04d}", "version": 1, "ticker": ticker, "origin": "system", "plan_date": plan_date,
            "state": "published", "published": True, "status": "analysis_not_advice", "plan": {}, "risk_reward": "2.0"}


def outcome(tid, excess, status="closed", ret=1.5, as_of="2026-01-20"):
    return {"outcome": {"thesis_id": tid, "as_of": as_of, "rule_version": "r1", "status": status,
                        "realized_return_pct": ret, "r_multiple": "0.8", "mfe_pct": "2.0", "mae_pct": "-1.0",
                        "excess_pct": excess, "window": {}}}


def idea(n, ticker="AAA", as_of="2026-01-02", ref="187.500000"):
    return {"seq": n, "idea_id": f"i_{n:016x}", "as_of": as_of, "ticker": ticker, "asset_class": "STOCK", "horizon_class": "SWING",
            "strategy": "s", "profile_hash": "a" * 64, "reference_price": ref, "created_at": "2026-01-02T22:00:00Z"}


def hub_server(theses, outcomes, stats=None):
    """theses: list of thesis dicts (with seq); outcomes: {thesis_id: outcome body | None (404 no_outcome)}."""
    routes = {"/v1/theses": paged(theses, "theses"), "/v1/stats": lambda q: stats if stats is not None else {"counts": {}}}

    def out_route(tid):
        def f(q):
            o = outcomes.get(tid)
            return (404, {"code": "no_outcome"}) if o is None else o
        return f
    for t in theses:
        routes[f"/v1/theses/{t['thesis_id']}/outcome"] = out_route(t["thesis_id"])
    return FakeRemote(HUB_TOKEN, routes)


def screener_server(ideas, grades=(), runs=()):
    return FakeRemote(SCR_TOKEN, {"/v1/ideas": paged(ideas, "ideas"), "/v1/grades": paged(list(grades), "grades"),
                                  "/v1/runs": lambda q: {"runs": list(runs)}})
