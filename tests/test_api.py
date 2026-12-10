import json
import threading
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from memstore import MemStore
from predictor import api
from predictor.api import ApiContext, PredictorApp, Session, make_server
from predictor.auth import TokenService
from predictor.clock import FakeClock
from predictor.errors import ConfigError, DatabaseError

T0 = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


class Env:
    def __init__(self, min_sample="10"):
        self.store, self.clock = MemStore(), FakeClock(T0)
        if min_sample:
            self.store.settings["min_sample_size"] = min_sample
        svc = TokenService(self.store.token_repo, self.clock)
        _, self.token = svc.create("alice.predictor", "read", "30d")
        self.app = PredictorApp(ApiContext(lambda: Session(TokenService(self.store.token_repo, self.clock), self.store), self.clock))

    def get(self, path, token="default", headers=None):
        h = {} if token is None else {"Authorization": f"Bearer {self.token if token == 'default' else token}"}
        return self.app.handle("GET", path, {**h, **(headers or {})})

    def model(self, v="m1", n=50):
        self.store.add_model({"version": v, "kind": "base_rate", "trained_from": date(2026, 1, 5), "trained_through": date(2026, 9, 1),
                              "sample_size": n, "params": {"hit_rate": "0.600000"}, "created_at": T0})
        self.store.add_evaluation({"model_version": v, "kind": "walkforward", "summary": {"n_oos": n, "windows": []}, "created_at": T0})

    def score(self, tid, v="m1", n=50):
        self.store.add_score({"thesis_id": tid, "model_version": v, "score": Decimal("0.600000"), "status": "ok",
                              "trained_from": date(2026, 1, 5), "trained_through": date(2026, 9, 1), "sample_size": n, "scored_at": T0})


@pytest.fixture
def e():
    return Env()


def test_routes_are_get_only_and_exactly_the_documented_ones():
    table = PredictorApp.route_table()
    assert {r["method"] for r in table} == {"GET"}
    assert sorted(r["path"] for r in table) == ["/v1/health", "/v1/models", "/v1/scores", "/v1/scores/{thesis_id}"]
    assert {r["path"]: r["scope"] for r in table}["/v1/health"] is None
    assert all(r["scope"] == "read" for r in table if r["path"] != "/v1/health")


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
@pytest.mark.parametrize("path", ["/v1/scores", "/v1/scores/t1", "/v1/models", "/v1/health"])
def test_no_route_writes(e, method, path):
    r = e.app.handle(method, path, {"Authorization": f"Bearer {e.token}"}, b"")
    assert r.status == 405 and r.headers["Allow"] == "GET"


def test_health_is_public_and_has_the_envelope(e):
    r = e.get("/v1/health", token=None)
    assert r.status == 200 and r.body["healthy"] is True and r.body["provider"] == "predictor"
    assert set(r.body) >= {"as_of", "provider", "quality", "status"} and r.headers["Cache-Control"] == "no-store"


def test_token_is_required_and_checked(e):
    assert e.get("/v1/scores", token=None).status == 401
    assert e.get("/v1/scores", token="pd_" + "0" * 16 + "_" + "0" * 64).status == 401
    assert e.get("/v1/models", token="garbage").status == 401


def test_every_call_is_audited_with_template_and_status(e):
    e.get("/v1/scores/t1")
    e.get("/v1/scores")
    rows = [a for a in e.store.token_repo.audit if a[1] == "call"]
    assert [(a[2], a[3]) for a in rows] == [("GET /v1/scores/{thesis_id}", 200), ("GET /v1/scores", 200)]
    assert e.token.split("_")[2] not in str(e.store.token_repo.audit)


def test_min_sample_size_unset_refuses_every_figure_route_and_names_it():
    e = Env(min_sample=None)
    for path in ("/v1/scores", "/v1/scores/t1", "/v1/models"):
        r = e.get(path)
        assert r.status == 503 and r.body["code"] == "not_configured" and r.body["missing"] == ["min_sample_size"], path
        assert "min_sample_size" in r.body["reason"]
    assert e.get("/v1/health", token=None).status == 200


def test_scores_unknown_thesis_without_a_model_says_no_model(e):
    r = e.get("/v1/scores/t404")
    assert r.status == 200
    b = r.body["score"]
    assert b == {"thesis_id": "t404", "score": None, "model_version": None, "trained_from": None, "trained_through": None,
                 "sample_size": None, "status": "no_model"}


def test_scores_unknown_thesis_with_a_model_is_404(e):
    e.model()
    assert e.get("/v1/scores/t404").status == 404
    assert e.get("/v1/scores/bad id!").status == 404


def test_score_shape_carries_version_window_sample_and_status(e):
    e.model()
    e.score("t1")
    b = e.get("/v1/scores/t1").body["score"]
    assert b == {"thesis_id": "t1", "score": "0.600000", "model_version": "m1", "trained_from": "2026-01-05",
                 "trained_through": "2026-09-01", "sample_size": 50, "status": "ok"}
    assert isinstance(b["score"], str)                       # a decimal string, never a JSON float


def test_a_score_whose_sample_is_below_the_owner_minimum_is_not_served():
    e = Env(min_sample="100")
    e.model(n=50)
    e.score("t1", n=50)
    b = e.get("/v1/scores/t1").body["score"]
    assert b["score"] is None and b["status"] == "below_minimum" and b["sample_size"] == 50 and b["model_version"] == "m1"
    lst = e.get("/v1/scores").body["scores"]
    assert lst[0]["score"] is None and lst[0]["status"] == "below_minimum"


def test_list_filter_and_paging(e):
    e.model()
    for i in range(1, 6):
        e.score(f"t{i}")
    r = e.get("/v1/scores?limit=2")
    assert [s["thesis_id"] for s in r.body["scores"]] == ["t1", "t2"] and r.body["next_after"] == "2"
    r2 = e.get("/v1/scores?limit=10&after=2")
    assert [s["thesis_id"] for s in r2.body["scores"]] == ["t3", "t4", "t5"] and r2.body["next_after"] is None
    assert [s["thesis_id"] for s in e.get("/v1/scores?thesis_id=t4").body["scores"]] == ["t4"]


def test_bad_parameters_are_422(e):
    for q in ("?limit=0", "?limit=abc", "?after=x", "?nope=1", "?thesis_id=a%20b"):
        assert e.get("/v1/scores" + q).status == 422, q
    assert e.get("/v1/models?x=1").status == 422
    assert e.get("/v1/scores?limit=9999").body["limit"] == api.MAX_LIMIT      # capped, as the sibling APIs


def test_models_list_versions_and_evaluation_summaries(e):
    e.model("m1", n=50)
    e.model("m2", n=70)
    b = e.get("/v1/models").body["models"]
    assert [m["version"] for m in b] == ["m1", "m2"]
    assert b[1]["sample_size"] == 70 and b[1]["trained_through"] == "2026-09-01" and b[1]["evaluation"] == {"n_oos": 70, "windows": []}


def test_models_hide_evaluation_below_the_minimum():
    e = Env(min_sample="60")
    e.model("m1", n=50)
    assert e.get("/v1/models").body["models"][0]["evaluation"] is None


def test_database_down_is_503_without_driver_text(e):
    e.store.down = True
    r = e.get("/v1/scores")
    assert r.status == 503 and r.body["code"] == "not_ready" and "psycopg" not in json.dumps(r.body)


def test_unexpected_errors_leak_nothing(e, monkeypatch):
    monkeypatch.setattr(e.store, "scores", lambda **k: 1 / 0)
    r = e.get("/v1/scores")
    assert r.status == 500 and "division" not in json.dumps(r.body) and r.body["code"] == "internal_error"


def test_make_server_refuses_non_loopback_hosts(e):
    with pytest.raises(ConfigError):
        make_server(e.app.ctx, "0.0.0.0", 0)


def test_real_socket_roundtrip(e):
    e.model()
    e.score("t1")
    srv = make_server(e.app.ctx, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        port = srv.server_address[1]
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/scores/t1", headers={"Authorization": f"Bearer {e.token}"})
        body = json.loads(op.open(req, timeout=5).read())
        assert body["score"]["score"] == "0.600000" and body["provider"] == "predictor"
        with pytest.raises(urllib.error.HTTPError) as err:
            op.open(urllib.request.Request(f"http://127.0.0.1:{port}/v1/scores/t1", data=b"{}", method="POST"), timeout=5)
        assert err.value.code == 405
    finally:
        srv.shutdown()
        srv.server_close()


def _limits(e, **kv):
    e.store.settings.update(kv)


def test_no_rate_limit_or_lockout_while_unset(e):
    for _ in range(30):
        assert e.get("/v1/models").status == 200
    for _ in range(30):
        assert e.get("/v1/models", token="pd_bad").status == 401


def test_rate_limit_per_token_when_set(e):
    _limits(e, rate_limit_per_min="3")
    assert [e.get("/v1/models").status for _ in range(4)] == [200, 200, 200, 429]
    e.clock.set(T0 + timedelta(seconds=61))
    assert e.get("/v1/models").status == 200


def test_lockout_after_failures_for_the_set_seconds(e):
    _limits(e, lockout_failures="2", lockout_seconds="300")
    assert [e.get("/v1/models", token="pd_bad").status for _ in range(3)] == [401, 401, 429]
    e.clock.set(T0 + timedelta(seconds=301))
    assert e.get("/v1/models", token="pd_bad").status == 401


def test_lockout_cannot_be_dodged_by_changing_the_token_text(e):
    _limits(e, lockout_failures="3", lockout_seconds="60")
    assert [e.get("/v1/models", token=f"guess{i:04d}").status for i in range(5)] == [401, 401, 401, 429, 429]


def test_lockout_lasts_lockout_seconds_from_the_moment_it_starts(e):
    _limits(e, lockout_failures="3", lockout_seconds="60")
    for at in (0, 58, 59):
        e.clock.set(T0 + timedelta(seconds=at))
        assert e.get("/v1/models", token="pd_bad").status == 401
    e.clock.set(T0 + timedelta(seconds=60))                          # the first failure aged out, the lock did not
    assert e.get("/v1/models", token="pd_bad").status == 429
    e.clock.set(T0 + timedelta(seconds=118))
    assert e.get("/v1/models", token="pd_bad").status == 429
    e.clock.set(T0 + timedelta(seconds=120))
    assert e.get("/v1/models", token="pd_bad").status == 401


def test_revoked_or_expired_token_replays_count_as_failures(e):
    from predictor.auth import TokenService
    _limits(e, lockout_failures="2", lockout_seconds="60")
    svc = TokenService(e.store.token_repo, e.clock)
    svc.revoke("alice.predictor")
    assert [e.get("/v1/models").status for _ in range(3)] == [401, 401, 429]


def test_rejected_requests_are_not_charged_to_the_rate_limit(e):
    _limits(e, rate_limit_per_min="1")
    assert e.get("/v1/models").status == 200
    e.clock.set(T0 + timedelta(seconds=30))
    assert e.get("/v1/models").status == 429
    e.clock.set(T0 + timedelta(seconds=61))
    assert e.get("/v1/models").status == 200


def test_limiter_memory_is_released_when_windows_expire(e):
    _limits(e, lockout_failures="5", lockout_seconds="60", rate_limit_per_min="5")
    for i in range(50):
        e.app.handle("GET", "/v1/models", {"Authorization": f"Bearer guess{i}"}, b"", client=f"10.0.0.{i}")
    e.get("/v1/models")
    e.clock.set(T0 + timedelta(seconds=500))
    e.app.handle("GET", "/v1/models", {"Authorization": "Bearer other"}, b"", client="10.9.9.9")
    e.get("/v1/models")
    assert e.app._failures.size() <= 1 and e.app._rate.size() <= 1


def test_lockout_needs_both_settings(e):
    _limits(e, lockout_failures="1")
    assert [e.get("/v1/models", token="pd_bad").status for _ in range(3)] == [401, 401, 401]
