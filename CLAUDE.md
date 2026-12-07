# Predictor

Server component S14 (port 8708, second instance 8808): advisory scores for published theses, trained only on the public record. Reads Registrar-Hub (`GET /v1/theses`, `/theses/{id}/outcome`, `/stats`; IF-S31) and the Screener (`GET /v1/ideas`, `/v1/grades`, `/v1/runs`; IF-S32) with its own `read` tokens; stores models, evaluations and scores in its own database `predictor` (IF-S33); serves `GET /v1/health`, `/v1/scores`, `/v1/scores/{thesis_id}`, `/v1/models` (token prefix `pd_`, scope `read`, Proxy path `/predictor`); jobs `predictor train` and `predictor score` (IF-S34). Blueprint: `~/FinnancialDaemon/Blueprints/design.md` v2.1, section 4.6 S14, spec `Blueprints/docs/server/predictor.md`. It wins over this file; on any conflict stop and report. Interfaces are changed only with the owner's approval (R13): no new route, flag, command, file format or schema read by another component.

## Layout
`src/predictor/`: `config` (home, ports), `dbconfig` + `pgdb` (DSN from `secrets/pg.dsn`, job advisory locks), `schema` (DDL, append-only triggers), `settings` (owner keys, no defaults), `store` (PgStore), `auth` (tokens), `clients` (the only network code: GET-only readers of the Hub and the Screener), `records` + `pit` (training record, point in time), `holdout`, `replay`, `walkforward`, `report` (moved from the Registrar's `predictor` package), `plan`, `contract`, `registry`, `null_random`, `rule_v0` (baselines), `jobs` (train, score), `api`, `daemon`, `doctor`, `cli`. `tests/`: pytest, offline; fake loopback servers in `fake_remote.py`; PG tests read `PREDICTOR_TEST_PG_DSN` (skip when unset).

## Rules (do not weaken without asking)
- **Refuse without the owner's numbers.** `train`, `score` and every figure route refuse (exit 4, 503) while `min_sample_size` or another needed setting is unset, naming it, and while the usable record is below it. Never invent a number.
- **Every score records** model version, training window (`trained_from`, `trained_through`) and sample size. Scores are advisory only: never filter, triage or reorder anyone's candidates; never write to another component.
- **Standalone:** import no sibling component (Registrar, Screener, ...), `labelling` included; a test enforces it. Other components only through REST, GET, with the caller's own token read from a mode-600 file.
- **Decimal, never float,** for money and percentages; JSON floats are parsed with `parse_float=Decimal`; a test forbids `float(` in the figure modules.
- **Point in time:** a Screener idea is a feature only if its `as_of` is on or before the thesis's anchor day: the Hub's `received_at` (UTC date) from the thesis summary when present; `plan_date` only as a labelled fallback when the field is absent (`Record.anchor_source`, counted as `anchor_fallback`). The sealed holdout is never read and nothing opens it.
- **Settings command (approved 2026-12-07):** `predictor config set KEY VALUE [--reason]`, `unset KEY [--reason]`, `show`, with `settings_history`. Keys are exactly: `min_sample_size`, `hub.url`, `hub.token_file`, `screener.url`, `screener.token_file`, `evaluation.train_months|test_months|step_months`, `holdout.start|end`, `http.timeout_s`, `rate_limit_per_min`, `lockout_failures`, `lockout_seconds`. Unknown keys are refused, values validated, no defaults. The last three are optional: unset = no rate limit / no lockout (the lockout needs both its keys) and `doctor` says so. Do not add keys without approval.
- **Baselines:** `score` is the share of closed, filled outcomes with excess return above zero (the hit-share `base_rate`); it stays that way. `rule_v0` stays inert (a documented placeholder rule that nothing calls or promotes); do not wire it in.
- Secrets stay outside the repo; tokens never in argv, logs or errors; `--ttl` is required on token creation; dependencies pinned, ask before adding one; every change ships with tests, failing first, no network.

## Environment
Python 3.12 in `.venv` (`./install.sh --with-tests`). Data outside the repo: `PREDICTOR_HOME` (default `$FINNDAEMON_HOME/predictor`, else `~/.predictor`). Tests: `.venv/bin/pytest`; with PostgreSQL: `PREDICTOR_TEST_PG_DSN=postgresql://... .venv/bin/pytest`.

## Working style
English only. Short, decision-oriented answers with a recommended option; say what was not verified. Commit and push only when asked.
