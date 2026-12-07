"""The database schema (predictor.md section 2: append-only tables `models`, `evaluations`, `scores`, `token_audit`,
`settings_history`; plus `settings`, `tokens`, `schema_version`). Nothing else reads this database (R2), so the extra tables are
internal. No float column anywhere: figures are `numeric`. Table names are unqualified; a caller chooses the schema with
search_path (the tests use a throwaway schema per test)."""
from __future__ import annotations

SCHEMA_VERSION = 1
APPEND_ONLY = ("models", "evaluations", "scores", "settings_history", "token_audit")
TABLES = ("settings", "settings_history", "models", "evaluations", "scores", "tokens", "token_audit", "schema_version")
LOCK_KEY = (0x50524544, 0x5343484D)

DDL = """
CREATE TABLE IF NOT EXISTS settings (key text PRIMARY KEY, value text NOT NULL, updated_at timestamptz NOT NULL);
CREATE TABLE IF NOT EXISTS settings_history (id bigserial PRIMARY KEY, at timestamptz NOT NULL, key text NOT NULL, old text,
  new text, actor text NOT NULL, reason text);

CREATE TABLE IF NOT EXISTS models (
  id             bigserial   PRIMARY KEY,
  version        text        NOT NULL UNIQUE,
  kind           text        NOT NULL,
  trained_from   date        NOT NULL,
  trained_through date       NOT NULL,
  sample_size    integer     NOT NULL CHECK (sample_size >= 0),
  params         jsonb       NOT NULL,
  created_at     timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
  id            bigserial   PRIMARY KEY,
  model_version text        NOT NULL REFERENCES models(version),
  kind          text        NOT NULL,
  summary       jsonb       NOT NULL,
  created_at    timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS scores (
  seq             bigserial   PRIMARY KEY,
  thesis_id       text        NOT NULL,
  model_version   text        NOT NULL REFERENCES models(version),
  score           numeric(12,6),
  status          text        NOT NULL CHECK (status IN ('ok', 'below_minimum', 'no_model')),
  trained_from    date        NOT NULL,
  trained_through date        NOT NULL,
  sample_size     integer     NOT NULL,
  scored_at       timestamptz NOT NULL,
  UNIQUE (thesis_id, model_version)
);
CREATE INDEX IF NOT EXISTS scores_thesis ON scores (thesis_id, seq);

CREATE TABLE IF NOT EXISTS tokens (id char(16) PRIMARY KEY, name text UNIQUE NOT NULL, scopes text NOT NULL,
                     secret_sha256 char(64) NOT NULL, prev_sha256 char(64), prev_valid_until timestamptz,
                     created_at timestamptz NOT NULL, expires_at timestamptz NOT NULL, revoked_at timestamptz);
CREATE TABLE IF NOT EXISTS token_audit (id bigserial PRIMARY KEY, at timestamptz NOT NULL, token_id char(16),
                          action text NOT NULL, endpoint text, status integer);
CREATE TABLE IF NOT EXISTS schema_version (version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now());
"""

TRIGGER_FUNCTION = """
CREATE OR REPLACE FUNCTION predictor_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION '% is append-only', TG_TABLE_NAME;
END;
$$;
"""


def trigger_name(table: str) -> str:
    return f"{table}_append_only"


def trigger_ddl(table: str) -> str:
    return (f"CREATE OR REPLACE TRIGGER {trigger_name(table)} BEFORE UPDATE OR DELETE ON {table} "
            f"FOR EACH ROW EXECUTE FUNCTION predictor_append_only();")


def truncate_trigger_ddl(table: str) -> str:
    """TRUNCATE does not fire row triggers, so each append-only table also gets a statement-level one."""
    return (f"CREATE OR REPLACE TRIGGER {trigger_name(table)}_truncate BEFORE TRUNCATE ON {table} "
            f"FOR EACH STATEMENT EXECUTE FUNCTION predictor_append_only();")


def full_sql() -> str:
    return DDL + TRIGGER_FUNCTION + "\n".join(trigger_ddl(t) + "\n" + truncate_trigger_ddl(t) for t in APPEND_ONLY)


def ensure_schema(conn) -> None:
    """Create what is missing (idempotent; concurrent callers take turns) and record the schema version."""
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s, %s)", LOCK_KEY)
        conn.execute(full_sql())
        conn.execute("INSERT INTO schema_version (version) VALUES (%s) ON CONFLICT DO NOTHING", (SCHEMA_VERSION,))
