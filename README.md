# Predictor

Server component S14 (port 8708): advisory scores for published theses, trained only on the public record (Registrar-Hub outcomes and Screener ideas, read through their REST APIs). Design: `Blueprints/docs/server/predictor.md`, bound by `design.md` v2.1 section 4.6 S14. Rules and layout: `CLAUDE.md`.

```
./install.sh --with-tests      # .venv from requirements.lock (exact pins), editable install
./setup.sh                     # creates the data home and secrets/ (mode 700); PRINTS the commands for the DSN and tokens
.venv/bin/pytest               # offline; PostgreSQL tests need PREDICTOR_TEST_PG_DSN and skip without it
predictor train | score | status | doctor | serve | tokens create|list|revoke|rotate|audit
```

`train` and `score` refuse (exit 4) until the owner has set `min_sample_size` and the other settings, and while the record is below it. Scores are advisory only. Status: first build, branch `build-predictor`; see the build report for open questions.
