from datetime import date

import pytest

from predictor.holdout import HoldoutSealed, Seal
from predictor.pit import IdeaSource


def ideas():
    return [{"idea_id": f"i{n}", "ticker": t, "as_of": d, "reference_price": "10"} for n, (t, d) in enumerate(
        [("AAA", "2026-01-02"), ("AAA", "2026-01-09"), ("BBB", "2026-01-05"), ("AAA", "2026-02-01")])]


def test_seal_blocks_reads_inside_the_window_only():
    s = Seal(date(2026, 3, 1), date(2026, 3, 31))
    s.check(date(2026, 2, 28))
    s.check(date(2026, 4, 1))
    for d in (date(2026, 3, 1), date(2026, 3, 15), date(2026, 3, 31)):
        assert s.holds(d)
        with pytest.raises(HoldoutSealed):
            s.check(d)
    assert not s.holds(date(2026, 2, 28)) and not s.holds(date(2026, 4, 1))


def test_seal_overlap_catches_a_range_that_only_crosses_the_window():
    s = Seal(date(2026, 3, 1), date(2026, 3, 31))
    assert s.overlaps(date(2026, 2, 1), date(2026, 3, 1))
    assert s.overlaps(date(2026, 3, 31), date(2026, 5, 1))
    assert s.overlaps(date(2026, 2, 1), date(2026, 5, 1))
    assert not s.overlaps(date(2026, 1, 1), date(2026, 2, 28))
    assert not s.overlaps(date(2026, 4, 1), date(2026, 5, 1))
    with pytest.raises(HoldoutSealed):
        s.check_range(date(2026, 2, 1), date(2026, 5, 1))


def test_an_opened_seal_holds_nothing():
    s = Seal(date(2026, 3, 1), date(2026, 3, 31), opened=True)
    assert not s.holds(date(2026, 3, 15))
    assert not s.overlaps(date(2026, 1, 1), date(2026, 12, 31))


def test_asof_never_returns_a_later_idea():
    src = IdeaSource(ideas())
    assert src.asof("AAA", date(2026, 1, 1)) is None
    assert src.asof("AAA", date(2026, 1, 2))["idea_id"] == "i0"        # on the day counts
    assert src.asof("AAA", date(2026, 1, 8))["idea_id"] == "i0"
    assert src.asof("AAA", date(2026, 1, 9))["idea_id"] == "i1"
    assert src.asof("BBB", date(2026, 1, 4)) is None
    assert src.asof("CCC", date(2026, 1, 9)) is None


def test_point_in_time_property_every_day():
    src, rows = IdeaSource(ideas()), ideas()
    d = date(2025, 12, 25)
    from datetime import timedelta
    for k in range(80):
        day = d + timedelta(days=k)
        for t in ("AAA", "BBB"):
            got = src.asof(t, day)
            if got is not None:
                assert date.fromisoformat(got["as_of"]) <= day
                later = [r for r in rows if r["ticker"] == t and date.fromisoformat(got["as_of"]) < date.fromisoformat(r["as_of"]) <= day]
                assert not later, "a newer visible idea was skipped"
            else:
                assert not [r for r in rows if r["ticker"] == t and date.fromisoformat(r["as_of"]) <= day]


def test_sealed_source_refuses_and_never_holds_sealed_ideas():
    s = Seal(date(2026, 1, 8), date(2026, 3, 31))
    src = IdeaSource(ideas(), seal=s)
    assert src.asof("AAA", date(2026, 1, 7))["idea_id"] == "i0"
    with pytest.raises(HoldoutSealed):
        src.asof("AAA", date(2026, 1, 9))
    assert not any(s.holds(date.fromisoformat(r["as_of"]))
                   for r in src._rows())


def test_an_idea_from_before_the_window_is_not_reused_after_it():
    s = Seal(date(2026, 1, 8), date(2026, 1, 31))
    src = IdeaSource(ideas(), seal=s)
    assert src.asof("AAA", date(2026, 2, 1))["idea_id"] == "i3"
    # BBB's only idea is older than the holdout: a newer one could be
    # sealed, so nothing is trusted
    assert src.asof("BBB", date(2026, 2, 1)) is None
    assert src.asof("BBB", date(2026, 1, 7))["idea_id"] == "i2"
