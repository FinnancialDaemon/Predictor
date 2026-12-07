from decimal import Decimal

from predictor.report import suppress, wilson


def test_wilson_bounds_are_ordered_and_decimal():
    lo, hi = wilson(7, 10)
    assert isinstance(lo, Decimal) and Decimal(0) <= lo < Decimal("0.7") < hi <= Decimal(1)


def test_below_minimum_shows_counts_only():
    s = {"n_predictions": 5, "hit": 3, "miss": 2, "hit_rate": "0.600000", "mean_excess_pct": "0.5"}
    out = suppress(s, min_sample=10)
    assert out["suppressed"] is True and out["hit_rate"] is None and out["mean_excess_pct"] is None and out["n_predictions"] == 5
    assert out["min_sample_size"] == 10
    assert suppress(s, min_sample=5)["hit_rate"] == "0.600000"
