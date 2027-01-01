from datetime import date
from decimal import Decimal

import pytest

from jobfix import World
from predictor import errors, jobs


@pytest.fixture
def w(tmp_path):
    w = World(tmp_path)
    yield w
    w.close()


def run_train(w):
    hub, scr = w.clients()
    return jobs.train(w.store, hub, scr, w.clock)


def run_score(w):
    hub, _ = w.clients()
    return jobs.score(w.store, hub, w.clock)


def test_train_refuses_when_min_sample_size_is_unset_and_names_it(w):
    w.configure(min_sample_size=None)
    with pytest.raises(errors.SettingMissing) as e:
        run_train(w)
    assert e.value.key == "min_sample_size" and "min_sample_size" in str(e.value)
    assert w.store.models() == [] and w.hub.requests == []          # refused before any read


@pytest.mark.parametrize("key", ["hub.url", "hub.token_file", "screener.url", "screener.token_file", "evaluation.train_months",
                                 "evaluation.test_months", "evaluation.step_months", "holdout.start", "holdout.end", "http.timeout_s"])
def test_train_refuses_on_every_other_unset_owner_setting(w, key):
    w.configure(**{key: None})
    with pytest.raises(errors.SettingMissing) as e:
        run_train(w)
    assert e.value.key == key and w.store.models() == []


def test_train_refuses_below_the_minimum_and_stores_nothing(w):
    w.configure(min_sample_size="1000")
    with pytest.raises(errors.BelowMinimum) as e:
        run_train(w)
    assert e.value.have > 0 and e.value.need == 1000
    assert w.store.models() == [] and w.store.evaluations() == []


def test_minimum_counts_closed_filled_records_outside_the_holdout(w):
    # holdout from 2026-10-01 takes the later theses out of the training record
    w.configure(min_sample_size="24")
    with pytest.raises(errors.BelowMinimum) as e:
        run_train(w)
    assert e.value.have < 24


def test_train_records_version_window_and_sample_size(w):
    w.configure()
    r = run_train(w)
    m = w.store.latest_model()
    assert m["version"] == r.version and m["kind"] == "base_rate"
    assert m["trained_from"] == date(2026, 1, 5) and m["trained_through"] < date(2026, 10, 1)
    assert m["sample_size"] == r.sample_size >= 10
    assert Decimal(m["params"]["hit_rate"]).as_tuple().exponent == -6
    ev = w.store.evaluations(m["version"])
    assert ev and ev[0]["kind"] == "walkforward" and ev[0]["summary"]["windows"]


def test_train_is_idempotent_on_the_same_record(w):
    w.configure()
    a = run_train(w)
    b = run_train(w)
    assert a.version == b.version and b.created is False and len(w.store.models()) == 1 and len(w.store.evaluations()) == 1


def test_walkforward_never_reads_the_sealed_holdout(w):
    w.configure(**{"holdout.start": "2026-06-01", "min_sample_size": "3", "evaluation.train_months": "2",
                   "evaluation.test_months": "1", "evaluation.step_months": "1"})
    run_train(w)
    ev = w.store.evaluations()[0]["summary"]
    assert all(x["test_end"] < "2026-06-01" for x in ev["windows"])
    assert w.store.latest_model()["trained_through"] < date(2026, 6, 1)


def test_training_resumes_after_the_holdout_ends(w):
    w.configure(**{"holdout.start": "2026-03-01",
                   "holdout.end": "2026-04-30", "min_sample_size": "3",
                   "evaluation.train_months": "2",
                   "evaluation.test_months": "1",
                   "evaluation.step_months": "1"})
    r = run_train(w)
    assert r.trained_from < date(2026, 3, 1)
    assert r.trained_through > date(2026, 4, 30)
    spans = [(x["train_start"], x["test_end"])
             for x in w.store.evaluations()[0]["summary"]["windows"]]
    assert spans and any(a > "2026-04-30" for a, _ in spans)
    assert all(b < "2026-03-01" or a > "2026-04-30" for a, b in spans)


def test_evaluation_figures_are_suppressed_below_the_minimum(w):
    w.configure(**{"min_sample_size": "10"})
    run_train(w)
    summary = w.store.evaluations()[0]["summary"]
    for x in summary["windows"]:
        if x["n_test"] < 10:
            assert x["realized_hit_rate"] is None and x["suppressed"] is True
        assert "n_train" in x and "n_test" in x            # the sample size is always shown


def test_no_window_fits_is_a_failure_not_an_empty_model(w):
    w.configure(**{"evaluation.train_months": "120"})
    with pytest.raises(errors.PredictorError, match="walk-forward"):
        run_train(w)
    assert w.store.models() == []


def test_train_dependency_down_stores_nothing(w):
    w.configure()
    w.hub.close()
    hub, scr = w.clients()
    hub.retries = 0
    with pytest.raises(errors.RemoteError) as e:
        jobs.train(w.store, hub, scr, w.clock)
    assert e.value.dependency and w.store.models() == []


def test_score_refuses_without_a_model(w):
    w.configure()
    with pytest.raises(errors.PredictorError) as e:
        run_score(w)
    assert getattr(e.value, "code", "") == "no_model"


def test_score_refuses_when_min_sample_size_unset(w):
    w.configure()
    run_train(w)
    w.configure(min_sample_size=None)
    with pytest.raises(errors.SettingMissing) as e:
        run_score(w)
    assert e.value.key == "min_sample_size"


def test_score_refuses_when_the_model_is_below_a_raised_minimum(w):
    w.configure()
    run_train(w)
    w.configure(min_sample_size="500")
    with pytest.raises(errors.BelowMinimum):
        run_score(w)
    assert w.store.scores()[0] == []


def test_score_writes_every_published_thesis_once_with_model_version(w):
    w.configure()
    t = run_train(w)
    r = run_score(w)
    rows, _ = w.store.scores(limit=200)
    assert r.scored == len(rows) == 26                       # all published theses, closed or open
    m = w.store.latest_model()
    for s in rows:
        assert (s["model_version"], s["trained_from"], s["trained_through"], s["sample_size"], s["status"]) == \
               (t.version, m["trained_from"], m["trained_through"], m["sample_size"], "ok")
        assert isinstance(s["score"], Decimal)
    assert run_score(w).scored == 0                           # rerun adds nothing


def test_scores_are_advisory_status_and_never_change_the_hub(w):
    w.configure()
    run_train(w)
    run_score(w)
    assert {q[0] for q in w.hub.requests + w.scr.requests} == {"GET"}


def test_walkforward_training_uses_only_outcomes_known_by_the_train_end():
    from predictor.jobs import evaluate_walkforward
    from predictor.records import Record
    seal = __import__("predictor.holdout", fromlist=["Seal"]).Seal(date(2030, 1, 1), date(2030, 2, 1))

    def rec(n, anchor, known, excess):
        return Record(f"t{n}", "AAA", anchor, "closed", Decimal(excess), None, None, known, None)
    train = [rec(i, date(2026, 1, 1 + i), date(2026, 1, 10 + i), "1") for i in range(5)]
    late = rec(9, date(2026, 3, 28), date(2026, 4, 20), "-1")            # anchored in the train window, known only in the test window
    test = [rec(20 + i, date(2026, 4, 5 + i), date(2026, 4, 15 + i), "1") for i in range(5)]
    ev = evaluate_walkforward(train + [late] + test, date(2026, 1, 1), date(2026, 4, 30), min_sample=1, train_months=3, test_months=1,
                              step_months=1, seal=seal)
    w = ev["windows"][0]
    assert w["n_train"] == 5 and str(w["predicted_hit_rate"]) == "1.000000"
    unknown = rec(30, date(2026, 2, 1), None, "1")
    ev = evaluate_walkforward(train + [unknown] + test, date(2026, 1, 1), date(2026, 4, 30), min_sample=1, train_months=3, test_months=1,
                              step_months=1, seal=seal)
    assert ev["windows"][0]["n_train"] == 5                              # an unknown outcome date is never trusted
