"""The Predictor's own store over one psycopg connection (autocommit; `conn.transaction()` for atomic units): settings and their
history, models, evaluations, scores. Money and figures are `Decimal` (numeric columns), never float. Opens no other database."""
from __future__ import annotations

from decimal import Decimal

from psycopg.errors import UndefinedTable
from psycopg.types.json import Jsonb


class PgStore:
    def __init__(self, conn):
        self.conn = conn

    def close(self) -> None:
        self.conn.close()

    def ping(self) -> None:
        self.conn.execute("SELECT 1")

    def schema_version(self):
        try:
            r = self.conn.execute("SELECT max(version) FROM schema_version").fetchone()
        except Exception:                                  # table missing
            return None
        return r[0]

    @property
    def token_repo(self):
        from .auth import PgTokenRepo
        return PgTokenRepo(self.conn)

    # settings -----------------------------------------------------------------------------------------------
    def get_settings(self) -> dict[str, str]:
        try:
            return self._settings()
        except UndefinedTable:                              # a fresh database: nothing is set yet
            return {}

    def _settings(self) -> dict[str, str]:
        return {k: v for k, v in self.conn.execute("SELECT key, value FROM settings ORDER BY key")}

    def set_setting(self, key, value, reason, at, actor="owner") -> None:
        with self.conn.transaction():
            old = self.conn.execute("SELECT value FROM settings WHERE key = %s", (key,)).fetchone()
            self.conn.execute("INSERT INTO settings (key, value, updated_at) VALUES (%s, %s, %s) "
                              "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at", (key, value, at))
            self.conn.execute("INSERT INTO settings_history (at, key, old, new, actor, reason) VALUES (%s,%s,%s,%s,%s,%s)",
                              (at, key, old[0] if old else None, value, actor, reason))

    def unset_setting(self, key, reason, at, actor="owner") -> None:
        with self.conn.transaction():
            old = self.conn.execute("SELECT value FROM settings WHERE key = %s", (key,)).fetchone()
            self.conn.execute("DELETE FROM settings WHERE key = %s", (key,))
            self.conn.execute("INSERT INTO settings_history (at, key, old, new, actor, reason) VALUES (%s,%s,%s,NULL,%s,%s)",
                              (at, key, old[0] if old else None, actor, reason))

    def settings_history(self) -> list[dict]:
        rows = self.conn.execute("SELECT at, key, old, new, actor, reason FROM settings_history ORDER BY id").fetchall()
        return [dict(zip(("at", "key", "old", "new", "actor", "reason"), r)) for r in rows]

    # models, evaluations ------------------------------------------------------------------------------------
    _MODEL = "version, kind, trained_from, trained_through, sample_size, params, created_at"

    def add_model(self, m: dict) -> bool:
        r = self.conn.execute(f"INSERT INTO models ({self._MODEL}) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (version) DO NOTHING RETURNING id",
                              (m["version"], m["kind"], m["trained_from"], m["trained_through"], m["sample_size"],
                               Jsonb(m["params"]), m["created_at"])).fetchone()
        return r is not None

    def _model(self, r) -> dict:
        return dict(zip(("version", "kind", "trained_from", "trained_through", "sample_size", "params", "created_at"), r))

    def models(self) -> list[dict]:
        return [self._model(r) for r in self.conn.execute(f"SELECT {self._MODEL} FROM models ORDER BY id")]

    def latest_model(self):
        r = self.conn.execute(f"SELECT {self._MODEL} FROM models ORDER BY id DESC LIMIT 1").fetchone()
        return self._model(r) if r else None

    def add_evaluation(self, e: dict) -> None:
        self.conn.execute("INSERT INTO evaluations (model_version, kind, summary, created_at) VALUES (%s,%s,%s,%s)",
                          (e["model_version"], e["kind"], Jsonb(e["summary"]), e["created_at"]))

    def evaluations(self, model_version=None) -> list[dict]:
        rows = self.conn.execute("SELECT model_version, kind, summary, created_at FROM evaluations "
                                 "WHERE (%s::text IS NULL OR model_version = %s) ORDER BY id", (model_version, model_version)).fetchall()
        return [dict(zip(("model_version", "kind", "summary", "created_at"), r)) for r in rows]

    # scores -------------------------------------------------------------------------------------------------
    _SCORE = "seq, thesis_id, model_version, score, status, trained_from, trained_through, sample_size, scored_at"

    def _s(self, r) -> dict:
        d = dict(zip(("seq", "thesis_id", "model_version", "score", "status", "trained_from", "trained_through", "sample_size",
                      "scored_at"), r))
        if d["score"] is not None:
            d["score"] = Decimal(d["score"])
        return d

    def add_score(self, s: dict) -> bool:
        r = self.conn.execute("INSERT INTO scores (thesis_id, model_version, score, status, trained_from, trained_through, sample_size,"
                              " scored_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (thesis_id, model_version) DO NOTHING RETURNING seq",
                              (s["thesis_id"], s["model_version"], s["score"], s["status"], s["trained_from"], s["trained_through"],
                               s["sample_size"], s["scored_at"])).fetchone()
        return r is not None

    def scored_ids(self, model_version) -> set:
        return {r[0] for r in self.conn.execute("SELECT thesis_id FROM scores WHERE model_version = %s", (model_version,))}

    def scores(self, *, thesis_id=None, after=0, limit=50):
        rows = self.conn.execute(f"SELECT {self._SCORE} FROM scores WHERE seq > %s AND (%s::text IS NULL OR thesis_id = %s) "
                                 "ORDER BY seq LIMIT %s", (after, thesis_id, thesis_id, limit + 1)).fetchall()
        more = len(rows) > limit
        rows = [self._s(r) for r in rows[:limit]]
        return rows, (rows[-1]["seq"] if more else None)

    def latest_score(self, thesis_id):
        r = self.conn.execute(f"SELECT {self._SCORE} FROM scores WHERE thesis_id = %s ORDER BY seq DESC LIMIT 1", (thesis_id,)).fetchone()
        return self._s(r) if r else None


def open_pg_store(instance, *, create: bool) -> PgStore:
    """Open the store of `instance` (DSN from <home>/secrets/pg.dsn). `create=True` ensures the schema (writes DDL)."""
    from . import dbconfig, pgdb, schema
    conn = pgdb.connect(dbconfig.load_dsn(instance))
    try:
        if create:
            schema.ensure_schema(conn)
    except BaseException:
        conn.close()
        raise
    return PgStore(conn)
