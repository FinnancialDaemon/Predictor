import os
from decimal import Decimal

import pytest

from fake_remote import HUB_TOKEN, SCR_TOKEN, hub_server, idea, outcome, screener_server, thesis
from predictor import errors
from predictor.clients import HubClient, ScreenerClient


def tokfile(tmp, name, token, mode=0o600):
    p = tmp / name
    p.write_text(token + "\n")
    os.chmod(p, mode)
    return p


@pytest.fixture
def hub(tmp_path):
    ts = [thesis(n) for n in range(1, 8)]
    outs = {"t0001": outcome("t0001", 1.25, ret=1.5), "t0002": outcome("t0002", -0.5), "t0003": None}
    s = hub_server(ts, outs, stats={"counts": {"closed": 2}})
    yield s, HubClient(s.url, tokfile(tmp_path, "hub.tok", HUB_TOKEN), timeout_s=5, page_limit=3)
    s.close()


def test_theses_are_paged_and_complete(hub):
    srv, c = hub
    rows = list(c.theses())
    assert [t["thesis_id"] for t in rows] == [f"t{n:04d}" for n in range(1, 8)]
    pages = [r for r in srv.requests if r[1] == "/v1/theses"]
    assert len(pages) == 3 and pages[0][2]["limit"] == "3" and pages[1][2]["after"] == "3"


def test_only_get_and_bearer_with_own_token(hub):
    srv, c = hub
    list(c.theses())
    c.outcome("t0001")
    assert {r[0] for r in srv.requests} == {"GET"}
    assert {r[3] for r in srv.requests} == {f"Bearer {HUB_TOKEN}"}


def test_outcome_decimal_not_float(hub):
    _, c = hub
    o = c.outcome("t0001")
    assert o["excess_pct"] == Decimal("1.25") and isinstance(o["excess_pct"], Decimal)
    assert isinstance(o["realized_return_pct"], Decimal)


def test_no_outcome_is_none(hub):
    _, c = hub
    assert c.outcome("t0003") is None


def test_stats(hub):
    _, c = hub
    assert c.stats() == {"counts": {"closed": 2}}


def test_stats_not_configured_is_named(tmp_path):
    s = hub_server([], {}, stats=None)
    s.routes["/v1/stats"] = lambda q: (503, {"code": "not_configured", "missing": ["min_sample_size"]})
    try:
        with pytest.raises(errors.RemoteNotConfigured):
            HubClient(s.url, tokfile(tmp_path, "t", HUB_TOKEN), timeout_s=5).stats()
    finally:
        s.close()


def test_wrong_token_is_auth_error(tmp_path):
    s = hub_server([thesis(1)], {})
    try:
        c = HubClient(s.url, tokfile(tmp_path, "t", "rg_" + "0" * 16 + "_" + "0" * 64), timeout_s=5)
        with pytest.raises(errors.RemoteAuthError) as e:
            list(c.theses())
        assert "0" * 64 not in str(e.value)
    finally:
        s.close()


def test_token_file_must_be_mode_600_and_never_in_messages(hub, tmp_path):
    srv, _ = hub
    c = HubClient(srv.url, tokfile(tmp_path, "loose", HUB_TOKEN, 0o644), timeout_s=5)
    with pytest.raises(errors.RemoteConfigError, match="mode 600"):
        list(c.theses())
    assert HUB_TOKEN not in str(errors.RemoteConfigError("x"))
    with pytest.raises(errors.RemoteConfigError):
        list(HubClient(srv.url, tmp_path / "absent", timeout_s=5).theses())


def test_only_loopback_urls(tmp_path):
    f = tokfile(tmp_path, "t", HUB_TOKEN)
    for url in ("http://example.com", "https://127.0.0.1:1", "http://10.0.0.1:8707", "http://user:pw@127.0.0.1:1"):
        with pytest.raises(errors.RemoteConfigError):
            HubClient(url, f, timeout_s=5)


def test_unreachable_is_dependency(tmp_path):
    c = HubClient("http://127.0.0.1:9", tokfile(tmp_path, "t", HUB_TOKEN), timeout_s=1, retries=0)
    with pytest.raises(errors.RemoteError) as e:
        list(c.theses())
    assert e.value.dependency


def test_5xx_is_retried_then_succeeds(hub):
    srv, c = hub
    c.sleep = lambda s: None
    c.retries = 2
    srv.fail_next = 1
    assert len(list(c.theses())) == 7


def test_malformed_body(hub):
    srv, c = hub
    srv.routes["/v1/theses"] = lambda q: {"nope": 1}
    with pytest.raises(errors.RemoteMalformed):
        list(c.theses())


@pytest.fixture
def scr(tmp_path):
    ideas = [idea(n, ref=187.5) for n in range(1, 6)]
    grades = [{"seq": 1, "idea_id": ideas[0]["idea_id"], "horizon_days": 5, "as_of_end": "2026-01-09", "return_pct": 1.25,
               "benchmark_ticker": "SPY", "benchmark_return_pct": 0.5, "excess_pct": 0.75, "mfe_pct": 2.0, "mae_pct": -0.5,
               "graded_at": "2026-01-10T00:00:00Z"}]
    runs = [{"run_id": 1, "kind": "screen", "complete": True, "as_of": "2026-01-02"}]
    s = screener_server(ideas, grades, runs)
    yield s, ScreenerClient(s.url, tokfile(tmp_path, "scr.tok", SCR_TOKEN), timeout_s=5, page_limit=2)
    s.close()


def test_ideas_paged_and_decimal(scr):
    srv, c = scr
    rows = list(c.ideas())
    assert len(rows) == 5 and rows[0]["reference_price"] == Decimal("187.5") and isinstance(rows[0]["reference_price"], Decimal)
    assert {r[0] for r in srv.requests} == {"GET"}


def test_ideas_filters_are_passed(scr):
    srv, c = scr
    list(c.ideas(ticker="AAA", as_of="2026-01-02"))
    q = srv.requests[0][2]
    assert q["ticker"] == "AAA" and q["as_of"] == "2026-01-02"


def test_grades_and_runs(scr):
    _, c = scr
    g = list(c.grades())
    assert g[0]["excess_pct"] == Decimal("0.75") and isinstance(g[0]["excess_pct"], Decimal)
    assert c.runs(kind="screen")[0]["complete"] is True
