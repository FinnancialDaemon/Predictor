"""One contract over MemStore and PgStore."""
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from memstore import MemStore
from pgfix import pg  # noqa: F401
from predictor import schema
from predictor.store import PgStore

T0 = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(params=["memory", "pg"])
def store(request):
    if request.param == "memory":
        yield MemStore()
    else:
        conn = request.getfixturevalue("pg")
        schema.ensure_schema(conn)
        yield PgStore(conn)


def model(v="m1", n=50, through=date(2026, 10, 1)):
    return {"version": v, "kind": "base_rate", "trained_from": date(2026, 1, 5), "trained_through": through, "sample_size": n,
            "params": {"hit_rate": "0.600000"}, "created_at": T0}


def score(tid, v="m1", s=Decimal("0.600000"), n=50):
    return {"thesis_id": tid, "model_version": v, "score": s, "status": "ok", "trained_from": date(2026, 1, 5),
            "trained_through": date(2026, 10, 1), "sample_size": n, "scored_at": T0}


def test_settings_roundtrip_and_history(store):
    assert store.get_settings() == {}
    store.set_setting("min_sample_size", "40", "owner call", T0)
    store.set_setting("min_sample_size", "60", None, T0)
    store.unset_setting("min_sample_size", "undo", T0)
    assert store.get_settings() == {}
    h = store.settings_history()
    assert [(x["old"], x["new"]) for x in h] == [(None, "40"), ("40", "60"), ("60", None)]


def test_models_are_unique_by_version_and_ordered(store):
    assert store.latest_model() is None and store.models() == []
    assert store.add_model(model("m1")) is True
    assert store.add_model(model("m1")) is False
    assert store.add_model(model("m2", n=70)) is True
    assert [m["version"] for m in store.models()] == ["m1", "m2"] and store.latest_model()["version"] == "m2"
    m = store.models()[0]
    assert m["sample_size"] == 50 and m["trained_from"] == date(2026, 1, 5) and m["params"] == {"hit_rate": "0.600000"}


def test_evaluations(store):
    store.add_model(model("m1"))
    store.add_evaluation({"model_version": "m1", "kind": "walkforward", "summary": {"windows": 3}, "created_at": T0})
    assert store.evaluations("m1")[0]["summary"] == {"windows": 3} and store.evaluations("other") == []


def test_scores_unique_per_thesis_and_model_paged(store):
    store.add_model(model("m1"))
    assert store.add_score(score("t1")) and not store.add_score(score("t1"))
    for i in range(2, 6):
        store.add_score(score(f"t{i}"))
    assert store.scored_ids("m1") == {f"t{i}" for i in range(1, 6)}
    rows, nxt = store.scores(limit=2)
    assert [r["thesis_id"] for r in rows] == ["t1", "t2"] and nxt is not None
    rows2, _ = store.scores(after=nxt, limit=10)
    assert [r["thesis_id"] for r in rows2] == ["t3", "t4", "t5"]
    assert store.scores(thesis_id="t3")[0][0]["score"] == Decimal("0.600000")
    assert isinstance(store.latest_score("t3")["score"], Decimal) and store.latest_score("nope") is None


def test_score_keeps_model_version_window_and_sample(store):
    store.add_model(model("m1"))
    store.add_score(score("t1"))
    r = store.latest_score("t1")
    assert (r["model_version"], r["trained_from"], r["trained_through"], r["sample_size"]) == ("m1", date(2026, 1, 5), date(2026, 10, 1), 50)


def test_pg_tables_are_append_only(pg):
    import psycopg
    schema.ensure_schema(pg)
    s = PgStore(pg)
    s.add_model(model("m1"))
    s.add_score(score("t1"))
    s.add_evaluation({"model_version": "m1", "kind": "walkforward", "summary": {}, "created_at": T0})
    s.set_setting("min_sample_size", "40", None, T0)
    for table in ("models", "evaluations", "scores", "settings_history"):
        for stmt in (f"UPDATE {table} SET created_at = now()" if table != "scores" else "UPDATE scores SET status = 'x'",
                     f"DELETE FROM {table}", f"TRUNCATE {table}"):
            with pytest.raises(psycopg.Error):
                pg.execute(stmt)


def test_schema_is_idempotent_and_has_no_float_columns(pg):
    schema.ensure_schema(pg)
    schema.ensure_schema(pg)
    cols = pg.execute("SELECT table_name, column_name, data_type FROM information_schema.columns WHERE table_schema = current_schema()"
                      " AND data_type IN ('double precision', 'real')").fetchall()
    assert cols == []


def test_pg_down_is_a_fixed_error():
    from predictor import pgdb
    from predictor.errors import DatabaseError
    with pytest.raises(DatabaseError) as e:
        pgdb.connect("postgresql://u:secretpw@127.0.0.1:9/none")
    assert "secretpw" not in str(e.value) and str(e.value) == "database_unavailable"


def test_pg_settings_of_a_fresh_database_are_empty_not_an_error(pg):
    from predictor.store import PgStore
    assert PgStore(pg).get_settings() == {}
