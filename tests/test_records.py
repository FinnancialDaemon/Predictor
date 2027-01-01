from datetime import date
from decimal import Decimal

import pytest

from fake_remote import HUB_TOKEN, SCR_TOKEN, hub_server, idea, outcome, screener_server, thesis
from predictor.clients import HubClient, ScreenerClient
from predictor.holdout import Seal
from predictor.records import build_records


@pytest.fixture
def world(tmp_path):
    def tok(n, v):
        p = tmp_path / n
        p.write_text(v)
        p.chmod(0o600)
        return p
    ts = [thesis(1, "AAA", "2026-01-05"), thesis(2, "BBB", "2026-01-06"), thesis(3, "AAA", "2026-01-07"), thesis(4, "AAA", "2026-02-02"),
          {**thesis(5, "CCC", "2026-01-08"), "published": False, "state": "filed"}, thesis(6, "DDD", "2026-01-09")]
    outs = {"t0001": outcome("t0001", 1.25), "t0002": outcome("t0002", -0.5), "t0003": outcome("t0003", None, status="open"),
            "t0004": outcome("t0004", 0.5), "t0005": outcome("t0005", 1.0), "t0006": None}
    ideas = [idea(1, "AAA", "2026-01-02", 10.5), idea(2, "AAA", "2026-01-06", 11.5), idea(3, "BBB", "2026-01-07", 20.0),
             idea(4, "AAA", "2026-03-01", 99.0)]
    h, s = hub_server(ts, outs), screener_server(ideas)
    yield (HubClient(h.url, tok("h", HUB_TOKEN), timeout_s=5), ScreenerClient(s.url, tok("s", SCR_TOKEN), timeout_s=5)), h
    h.close(), s.close()


def test_only_published_closed_filled_outcomes_become_records(world):
    (hub, scr), _ = world
    r = build_records(hub, scr)
    assert [x.thesis_id for x in r.records] == ["t0001", "t0002", "t0004"]
    assert r.counts == {"theses": 6, "unpublished": 1, "no_outcome": 1, "not_closed": 1, "sealed": 0, "no_feature": 1, "anchor_fallback": 3, "leak_guard": 0, "leak_guard_unparsed": 0, "records": 3}


def test_labels_are_decimal(world):
    (hub, scr), _ = world
    x = build_records(hub, scr).records[0]
    assert x.excess_pct == Decimal("1.25") and isinstance(x.excess_pct, Decimal)
    assert isinstance(x.realized_return_pct, Decimal) and x.anchor == date(2026, 1, 5)


def test_features_are_point_in_time(world):
    (hub, scr), _ = world
    recs = {x.thesis_id: x for x in build_records(hub, scr).records}
    assert recs["t0001"].features["idea_id"] == "i_0000000000000001"       # not the 01-06 idea (after plan_date 01-05)
    assert recs["t0001"].features["reference_price"] == Decimal("10.5")
    assert recs["t0002"].features is None                                  # the BBB idea is dated the day after the thesis
    assert recs["t0004"].features["idea_id"] == "i_0000000000000002"       # not the March idea
    for x in recs.values():
        if x.features:
            assert date.fromisoformat(x.features["as_of"]) <= x.anchor


def test_seal_keeps_sealed_theses_out(world):
    (hub, scr), _ = world
    r = build_records(hub, scr, seal=Seal(date(2026, 2, 1), date(2026, 3, 31)))
    assert [x.thesis_id for x in r.records] == ["t0001", "t0002"] and r.counts["sealed"] == 1


def test_reads_are_get_only(world):
    (hub, scr), h = world
    build_records(hub, scr)
    assert {q[0] for q in h.requests} == {"GET"}


def _one(tmp_path, th, ideas):
    def tok(n, v):
        p = tmp_path / n
        p.write_text(v)
        p.chmod(0o600)
        return p
    h, s = hub_server([th], {th["thesis_id"]: outcome(th["thesis_id"], 1.0)}), screener_server(ideas)
    try:
        return build_records(HubClient(h.url, tok("h", HUB_TOKEN), timeout_s=5), ScreenerClient(s.url, tok("s", SCR_TOKEN), timeout_s=5))
    finally:
        h.close(), s.close()


def test_anchor_is_the_hubs_received_at_when_present(tmp_path):
    th = {**thesis(1, "AAA", "2026-01-05"), "received_at": "2026-01-08T14:30:00Z"}
    r = _one(tmp_path, th, [idea(1, "AAA", "2026-01-02"), idea(2, "AAA", "2026-01-07"), idea(3, "AAA", "2026-01-09")])
    x = r.records[0]
    assert x.anchor == date(2026, 1, 8) and x.anchor_source == "received_at" and r.counts["anchor_fallback"] == 0
    assert x.features["idea_id"] == "i_0000000000000002"                    # visible on 01-08, though after the plan date


def test_anchor_falls_back_to_plan_date_and_says_so_when_received_at_is_absent(tmp_path):
    th = thesis(1, "AAA", "2026-01-05")
    r = _one(tmp_path, th, [idea(1, "AAA", "2026-01-02"), idea(2, "AAA", "2026-01-07")])
    x = r.records[0]
    assert x.anchor == date(2026, 1, 5) and x.anchor_source == "plan_date_fallback" and r.counts["anchor_fallback"] == 1
    assert x.features["idea_id"] == "i_0000000000000001"


def test_a_malformed_received_at_is_a_remote_error(tmp_path):
    from predictor.errors import RemoteMalformed
    with pytest.raises(RemoteMalformed):
        _one(tmp_path, {**thesis(1), "received_at": "yesterday"}, [])


def _one_out(tmp_path, th, ideas, as_of, seal=None):
    def tok(n, v):
        p = tmp_path / n
        p.write_text(v)
        p.chmod(0o600)
        return p
    h, s = hub_server([th], {th["thesis_id"]: outcome(th["thesis_id"], 1.0, as_of=as_of)}), screener_server(ideas)
    try:
        return build_records(HubClient(h.url, tok("h", HUB_TOKEN), timeout_s=5), ScreenerClient(s.url, tok("s", SCR_TOKEN), timeout_s=5), seal=seal)
    finally:
        h.close(), s.close()


def test_received_evening_in_new_york_anchors_on_the_session_day_not_the_next_utc_day(tmp_path):
    th = {**thesis(1, "AAA", "2026-01-09"), "received_at": "2026-01-11T01:00:00Z"}      # 20:00 on Jan 10 in New York
    r = _one(tmp_path, th, [idea(1, "AAA", "2026-01-09"), idea(2, "AAA", "2026-01-11")])
    assert r.records[0].anchor == date(2026, 1, 10) and r.records[0].features["idea_id"] == "i_0000000000000001"


@pytest.mark.parametrize("bad", ["", 0, False, "yesterday", "2026-01-08T10:00:00", "2026-01-08"])
def test_received_at_malformed_or_without_offset_is_refused_not_ignored(tmp_path, bad):
    from predictor.errors import RemoteMalformed
    with pytest.raises(RemoteMalformed):
        _one(tmp_path, {**thesis(1), "received_at": bad}, [idea(1)])


def test_a_null_received_at_counts_as_absent(tmp_path):
    r = _one(tmp_path, {**thesis(1, "AAA", "2026-01-05"), "received_at": None}, [idea(1, "AAA", "2026-01-02")])
    assert r.records[0].anchor_source == "plan_date_fallback"


SEAL = Seal(date(2026, 6, 1), date(2026, 6, 30))


def test_seal_also_applies_to_the_plan_date_when_received_earlier(tmp_path):
    th = {**thesis(1, "AAA", "2026-06-02"), "received_at": "2026-05-31T12:00:00Z"}
    r = _one_out(tmp_path, th, [idea(1, "AAA", "2026-05-01")], "2026-05-31", SEAL)
    assert r.records == [] and r.counts["sealed"] == 1


def test_seal_keeps_out_a_record_whose_outcome_became_known_inside_the_holdout(tmp_path):
    th = {**thesis(1, "AAA", "2026-05-20"), "received_at": "2026-05-25T12:00:00Z"}
    assert _one_out(tmp_path, th, [idea(1, "AAA", "2026-05-01")], "2026-06-20", SEAL).counts["sealed"] == 1
    assert len(_one_out(tmp_path, th, [idea(1, "AAA", "2026-05-01")], "2026-05-30", SEAL).records) == 1


@pytest.mark.parametrize("plan, known, kept", [
    ("2026-05-20", "2026-07-02", False),    # crosses the whole holdout
    ("2026-06-30", "2026-07-08", False),    # starts on its last day
    ("2026-07-01", "2026-07-08", True),     # starts the day after it
    ("2027-05-10", "2027-05-20", True),     # a year later
])
def test_the_holdout_ends_at_its_end_date(tmp_path, plan, known, kept):
    th = {**thesis(1, "AAA", plan), "received_at": plan + "T12:00:00Z"}
    r = _one_out(tmp_path, th, [], known, SEAL)
    assert len(r.records) == kept and r.counts["sealed"] == (not kept)


@pytest.mark.parametrize("feature_day, as_of, kept", [("2026-01-05", "2026-01-05", False),    # feature day == outcome as_of: dropped
                                                      ("2026-01-05", "2026-01-04", False),    # feature day after as_of: dropped
                                                      ("2026-01-02", "2026-01-05", True)])    # feature day before as_of: kept
def test_leak_guard_drops_a_record_whose_feature_day_is_not_before_the_outcome_as_of(tmp_path, feature_day, as_of, kept):
    r = _one_out(tmp_path, thesis(1, "AAA", "2026-01-05"), [idea(1, "AAA", feature_day)], as_of)
    assert len(r.records) == (1 if kept else 0)
    assert r.counts["leak_guard"] == (0 if kept else 1) and r.counts["records"] == (1 if kept else 0)


def test_leak_guard_does_not_touch_the_anchor_or_records_without_features(tmp_path):
    r = _one_out(tmp_path, thesis(1, "AAA", "2026-01-05"), [], "2026-01-01")          # no feature: nothing to compare
    assert len(r.records) == 1 and r.counts["leak_guard"] == 0 and r.counts["no_feature"] == 1
    th = {**thesis(1, "AAA", "2026-01-05"), "received_at": "2026-01-08T14:30:00Z"}      # anchor stays the received_at session day
    r = _one_out(tmp_path, th, [idea(1, "AAA", "2026-01-07")], "2026-01-20")
    assert r.records[0].anchor == date(2026, 1, 8) and r.counts["leak_guard"] == 0


@pytest.mark.parametrize("as_of", [None, "", "garbage", 20260105])
def test_unparseable_outcome_as_of_with_a_feature_is_dropped_and_counted_not_fatal(tmp_path, as_of):
    r = _one_out(tmp_path, thesis(1, "AAA", "2026-01-05"), [idea(1, "AAA", "2026-01-02")], as_of)
    assert r.records == [] and r.counts["leak_guard_unparsed"] == 1 and r.counts["leak_guard"] == 0


def test_an_iso_datetime_outcome_as_of_is_read_as_its_day(tmp_path):
    r = _one_out(tmp_path, thesis(1, "AAA", "2026-01-05"), [idea(1, "AAA", "2026-01-02")], "2026-01-05T21:00:00Z")
    assert len(r.records) == 1 and r.counts["leak_guard_unparsed"] == 0
    r = _one_out(tmp_path, thesis(1, "AAA", "2026-01-05"), [idea(1, "AAA", "2026-01-05")], "2026-01-05T21:00:00Z")
    assert r.records == [] and r.counts["leak_guard"] == 1


def test_leak_guard_unparsed_is_zero_in_the_ordinary_counts(world):
    (hub, scr), _ = world
    assert build_records(hub, scr).counts["leak_guard_unparsed"] == 0
