"""End to end on a throwaway PostgreSQL schema (skips without PREDICTOR_TEST_PG_DSN): the real CLI path with DSN file, advisory
job locks, train, score, the daemon over a real socket, and the standalone token flow."""
import json
import os
import threading
import urllib.request
import uuid
from urllib.parse import quote

import pytest

from jobfix import World
from predictor import cli, config, daemon, pgdb
from predictor.clock import SystemClock
from predictor.errors import JobBusy

ENV = "PREDICTOR_TEST_PG_DSN"


@pytest.fixture
def home(tmp_path):
    dsn = os.environ.get(ENV)
    if not dsn:
        pytest.skip(f"{ENV} is not set")
    import psycopg
    from psycopg import sql
    schema = "predictor_e_" + uuid.uuid4().hex[:10]
    admin = psycopg.connect(dsn, autocommit=True)
    admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    h = tmp_path / "home"
    (h / "secrets").mkdir(parents=True, mode=0o700)
    f = h / "secrets" / "pg.dsn"
    sep = "&" if "?" in dsn else "?"
    f.write_text(f"{dsn}{sep}options={quote('-c search_path=' + schema)}\n")
    f.chmod(0o600)
    yield h, dsn, schema
    admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
    admin.close()


def test_full_flow(home, tmp_path):
    h, dsn, schema = home
    w = World(tmp_path)
    out = []
    inst = config.get_instance(None, h)
    try:
        def main(*a, **k):
            return cli.main(["--home", str(h), *a], out.append, client_factory=lambda i, have: w.clients(), **k)

        # the schema is created by the first command that writes; settings go in through the store (no CLI command exists for it)
        from predictor.store import open_pg_store
        st = open_pg_store(inst, create=True)
        for k, v in {"min_sample_size": "10", "hub.url": w.hub.url, "hub.token_file": str(w.hub_tok), "screener.url": w.scr.url,
                     "screener.token_file": str(w.scr_tok), "evaluation.train_months": "3", "evaluation.test_months": "2",
                     "evaluation.step_months": "2", "holdout.start": "2026-10-01", "holdout.end": "2026-12-31",
                     "http.timeout_s": "5"}.items():
            st.set_setting(k, v, "test", SystemClock().now())
        st.close()
        assert main("doctor") == 0, out
        assert main("train") == 0 and main("score") == 0, out
        assert main("tokens", "create", "alice.predictor", "--ttl", "1d", "--file", str(tmp_path / "pd.tok")) == 0
        tok = (tmp_path / "pd.tok").read_text().strip()

        ready = threading.Event()
        stop = threading.Event()
        box = {}
        threading.Thread(target=daemon.run, args=(inst,), kwargs=dict(port=0, stop=stop, on_ready=lambda p: (box.update(p=p), ready.set()),
                                                                       handle_signals=False), daemon=True).start()
        assert ready.wait(10)
        try:
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = lambda path: op.open(urllib.request.Request(f"http://127.0.0.1:{box['p']}{path}", headers={"Authorization": f"Bearer {tok}"}), timeout=5)
            body = json.loads(req("/v1/scores/t0001").read())
            s = body["score"]
            assert s["status"] == "ok" and s["model_version"].startswith("base_rate-") and s["sample_size"] >= 10 and s["trained_from"]
            assert isinstance(s["score"], str)
            assert json.loads(req("/v1/models").read())["models"][0]["evaluation"]["windows"]
            assert len(json.loads(req("/v1/scores?limit=200").read())["scores"]) == 26
        finally:
            stop.set()
    finally:
        w.close()


def test_job_lock_is_exclusive_per_kind(home):
    h, dsn, schema = home
    inst = config.get_instance(None, h)
    from predictor import dbconfig
    real = dbconfig.load_dsn(inst)
    with pgdb.job_lock(real, "train"):
        with pytest.raises(JobBusy):
            with pgdb.job_lock(real, "train"):
                pass
        with pgdb.job_lock(real, "score"):          # another kind is free
            pass
    with pgdb.job_lock(real, "train"):              # released on exit
        pass


def test_cli_job_busy_exits_3(home, tmp_path):
    h, dsn, schema = home
    from predictor import dbconfig
    inst = config.get_instance(None, h)
    out = []
    with pgdb.job_lock(dbconfig.load_dsn(inst), "score"):
        assert cli.main(["--home", str(h), "score"], out.append) == 3 and "busy" in out[-1]
