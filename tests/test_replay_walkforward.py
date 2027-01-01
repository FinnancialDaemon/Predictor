from datetime import date
from decimal import Decimal

import pytest

from predictor import registry
from predictor.holdout import HoldoutSealed, Seal
from predictor.records import Record
from predictor.replay import replay, summarize
from predictor.walkforward import make_windows, walkforward

PLAN = {"entry_limit_pct": "-1", "target_pct": "3", "stop_pct": "2", "max_holding_days": 10, "entry_window_sessions": 3,
        "success_threshold_pct": "1", "success_window_sessions": 5}


def rec(n, day, excess, price="100"):
    return Record(f"t{n:03d}", "AAA", day, "closed", Decimal(excess), Decimal("1"), Decimal("0.5"), date(2026, 12, 1),
                  {"idea_id": "i", "as_of": "2025-01-01", "reference_price": Decimal(price)} if price else None)


def records(n=24):
    return [rec(i, date(2026, 1 + i // 4, 1 + (i % 4) * 7), "1.5" if i % 3 else "-1.0") for i in range(n)]


NULL1 = {**PLAN, "seed": 3, "p": "1"}
NULL0 = {**PLAN, "seed": 3, "p": "0"}


def test_replay_p1_takes_every_record_and_reports_realised_outcomes():
    r = replay(registry.get("null_random"), NULL1, records(), date(2026, 1, 1), date(2026, 12, 31))
    assert r.counts["fired"] == 24 and r.summary["n_predictions"] == 24
    assert r.summary["hit"] + r.summary["miss"] == 24 and isinstance(Decimal(r.summary["mean_excess_pct"]), Decimal)
    assert r.summary["hit"] == sum(1 for x in records() if x.excess_pct > 0)


def test_replay_p0_abstains_and_is_byte_identical_on_rerun():
    a = replay(registry.get("null_random"), NULL0, records(), date(2026, 1, 1), date(2026, 12, 31))
    b = replay(registry.get("null_random"), NULL0, records(), date(2026, 1, 1), date(2026, 12, 31))
    assert a.summary["n_predictions"] == 0 and a.summary["mean_excess_pct"] is None and a.to_json() == b.to_json()


def test_replay_window_is_inclusive_and_sealed_end_is_refused():
    r = replay(registry.get("null_random"), NULL1, records(), date(2026, 1, 1), date(2026, 1, 29))
    assert all("2026-01-01" <= p["event_time"] <= "2026-01-29" for p in r.predictions)
    with pytest.raises(HoldoutSealed):
        replay(registry.get("null_random"), NULL1, records(), date(2026, 1, 1), date(2026, 6, 1),
               seal=Seal(date(2026, 5, 1), date(2026, 12, 31)))
    with pytest.raises(ValueError):
        replay(registry.get("null_random"), NULL1, records(), date(2026, 3, 1), date(2026, 1, 1))


def test_summary_never_uses_float():
    s = summarize([])
    assert s["hit_rate"] is None and s["mean_excess_pct"] is None


def test_windows_do_not_overlap_in_test():
    w = make_windows(date(2026, 1, 1), date(2026, 12, 31), 3, 2, 2)
    assert w and all(a.test_end < b.test_start for a, b in zip(w, w[1:]))
    with pytest.raises(ValueError, match="overlapping"):
        make_windows(date(2026, 1, 1), date(2026, 12, 31), 3, 3, 1)
    with pytest.raises(ValueError):
        make_windows(date(2026, 1, 1), date(2026, 12, 31), 0, 1, 1)


def test_walkforward_chooses_on_train_only_and_scores_out_of_sample():
    grid = [NULL0, NULL1]
    res = walkforward(registry.get("null_random"), grid, records(), date(2026, 1, 1), date(2026, 12, 31), objective="hit_rate",
                      min_sample=1, train_months=3, test_months=2, step_months=2)
    assert res.windows
    for w in res.windows:
        assert w["train_end"] < w["test_start"]
    assert all(p["event_time"] >= res.windows[0]["test_start"] for p in res.oos_predictions)
    assert res.summary["n_predictions"] == len(res.oos_predictions)


def test_walkforward_requires_a_grid_and_known_objective_and_stays_out_of_the_seal():
    with pytest.raises(ValueError):
        walkforward(registry.get("null_random"), [], records(), date(2026, 1, 1), date(2026, 12, 31), objective="hit_rate",
                    min_sample=1, train_months=3, test_months=2, step_months=2)
    with pytest.raises(ValueError):
        walkforward(registry.get("null_random"), [NULL1], records(), date(2026, 1, 1), date(2026, 12, 31), objective="sharpe",
                    min_sample=1, train_months=3, test_months=2, step_months=2)
    seal = Seal(date(2026, 8, 1), date(2026, 12, 31))
    res = walkforward(registry.get("null_random"), [NULL1], records(), date(2026, 1, 1), date(2026, 12, 31), objective="hit_rate",
                      min_sample=1, train_months=3, test_months=2, step_months=2, seal=seal)
    assert all(w["test_end"] < "2026-08-01" for w in res.windows)


def test_walkforward_uses_the_windows_after_the_holdout_too():
    seal = Seal(date(2026, 4, 1), date(2026, 4, 30))
    res = walkforward(
        registry.get("null_random"), [NULL1], records(),
        date(2026, 1, 1), date(2026, 12, 31), objective="hit_rate",
        min_sample=1, train_months=2, test_months=1, step_months=1,
        seal=seal)
    spans = [(w["train_start"], w["test_end"]) for w in res.windows]
    assert ("2026-01-01", "2026-03-31") in spans
    assert ("2026-05-01", "2026-07-31") in spans
    assert all(b < "2026-04-01" or a > "2026-04-30" for a, b in spans)


def test_min_sample_suppresses_a_choice():
    res = walkforward(registry.get("null_random"), [NULL1], records(), date(2026, 1, 1), date(2026, 12, 31), objective="hit_rate",
                      min_sample=10_000, train_months=3, test_months=2, step_months=2)
    assert all(w["chosen_params_hash"] is None for w in res.windows) and res.oos_predictions == []
