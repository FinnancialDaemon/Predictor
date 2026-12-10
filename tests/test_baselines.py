from datetime import date
from decimal import Decimal

import pytest

from predictor import null_random, plan, registry, rule_v0
from predictor.contract import Predictor

PLAN = {"entry_limit_pct": "-1", "target_pct": "3", "stop_pct": "2", "max_holding_days": 10, "entry_window_sessions": 3,
        "success_threshold_pct": "1", "success_window_sessions": 5}


def bundle(price="100", n=1, sym="AAA", day=date(2026, 1, 5)):
    return {"symbol": sym, "as_of": day, "bars": [{"close": Decimal(price), "volume": 1000}] * n}


def test_null_random_is_seeded_and_stateless():
    p = {**PLAN, "seed": 7, "p": "0.5"}
    got = [bool(null_random.predict(bundle(sym=s, day=date(2026, 1, 1 + d)), p)) for s in "ABCDEFGH" for d in range(20)]
    again = [bool(null_random.predict(bundle(sym=s, day=date(2026, 1, 1 + d)), p)) for s in "ABCDEFGH" for d in range(20)]
    assert got == again and 20 < sum(got) < 140                                  # about half fire
    assert null_random.predict(bundle(), {**p, "p": "0"}) == []
    assert null_random.predict(bundle(), {**p, "p": "1"})


def test_null_random_abstains_without_a_price():
    assert null_random.predict({"symbol": "A", "as_of": date(2026, 1, 5), "bars": []}, {**PLAN, "seed": 1, "p": "1"}) == []


def test_missing_parameters_are_named():
    with pytest.raises(ValueError, match="seed"):
        null_random.predict(bundle(), PLAN)
    with pytest.raises(ValueError, match="n_down"):
        rule_v0.predict(bundle(), PLAN)


def test_plan_thesis_uses_decimal():
    t = plan.thesis(bundle("100"), PLAN)
    assert t["ref_price"] == "100.000000" and t["plan"]["entry"][0]["level"] == "99.000000"
    assert t["plan"]["stop"]["pct"] == "2" and t["direction"] == "long"


def test_rule_v0_abstains_when_bars_are_missing():
    p = {**PLAN, "n_down": 2, "liquidity_lookback": 3, "min_avg_dollar_volume": "1"}
    assert rule_v0.predict(bundle(n=1), p) == []                                # one pseudo bar from a record: no history


def test_rule_v0_fires_on_consecutive_down_closes():
    p = {**PLAN, "n_down": 2, "liquidity_lookback": 3, "min_avg_dollar_volume": "1"}
    bars = [{"close": Decimal(c), "volume": 1000} for c in ("10", "9", "8")]
    assert rule_v0.predict({"symbol": "A", "as_of": date(2026, 1, 5), "bars": bars}, p)


def test_provenance_hashes_are_stable():
    pr = registry.get("null_random")
    p = {**PLAN, "seed": 1, "p": "1"}
    out = pr.predict(bundle(), p)
    assert out[0]["predictor_id"] == "null_random" and out[0]["params_hash"] == Predictor.params_hash(p)
    assert len(out[0]["code_hash"]) == 64 and out[0]["code_hash"] == pr.code_hash


def test_unknown_predictor():
    with pytest.raises(ValueError, match="unknown predictor"):
        registry.get("nope")
