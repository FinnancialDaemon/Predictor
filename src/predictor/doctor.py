"""`predictor doctor`: read-only checks, one line each: `ok`, `warn`, `FAIL` or `not checked`.

Nothing is written, no DSN, token or path is printed (only setting names and fixed words). The remotes are probed only through the
routes the Blueprint gives the Predictor (IF-S31 `/v1/theses`, IF-S32 `/v1/runs`), which also proves the token works.
Exit code: 0 when nothing failed (warnings and unchecked items allowed); 3 when the database or a remote cannot be reached;
otherwise 1 when a check failed.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import config, schema, settings
from .errors import (EXIT_FAILED, EXIT_OK, EXIT_UNAVAILABLE, DatabaseError, RemoteConfigError, RemoteError)

PROXY_ENV = "FINNDAEMON_PROXY_INSTALLED"      # InfraSetup sets it to 1 when the Proxy is installed (the Predictor imports no component)
STATE_WORD = {"missing": "missing", "bad_mode": "mode is not 600", "not_file": "not a regular file"}


def doctor(instance, store_factory, client_factory, out) -> int:
    failed, down = False, False

    def say(name, level, detail=""):
        nonlocal failed
        failed = failed or level == "FAIL"
        out(f"{name:16}: {level}" + (f" ({detail})" if detail else ""))

    try:
        store = store_factory(instance, create=False)
        store.ping()
    except Exception:                       # never driver text: it can hold a DSN
        say("database", "FAIL", "unreachable")
        return EXIT_UNAVAILABLE
    try:
        say("database", "ok", "reachable")
        have: dict = {}
        try:
            have = store.get_settings()
        except DatabaseError:
            say("settings", "FAIL", "unreadable")
        try:
            v = store.schema_version()
            if v is None:
                say("schema", "FAIL", "not created (the first job or `predictor serve` creates it)")
            elif v < schema.SCHEMA_VERSION:
                say("schema", "FAIL", f"version {v}, expected {schema.SCHEMA_VERSION}")
            else:
                say("schema", "ok", f"version {v}")
        except Exception:
            say("schema", "FAIL", "unreadable")

        unset = [k for k in settings.REQUIRED_FOR_TRAIN if k not in have]
        say("settings", "warn" if unset else "ok", ("unset: " + ", ".join(unset) + "; train and score refuse until the owner sets them")
            if unset else "every setting train and score need is set")

        if "rate_limit_per_min" in have:
            say("rate limit", "ok", f"{have['rate_limit_per_min']} requests per minute per token")
        else:
            say("rate limit", "warn", "no rate limit: rate_limit_per_min is unset")
        lk = [k for k in ("lockout_failures", "lockout_seconds") if k not in have]
        if lk and os.environ.get(PROXY_ENV) == "1":
            say("lockout", "ok", "unset: the Proxy's per-client limits apply")
        elif lk:
            say("lockout", "warn", "no lockout: " + ", ".join(lk) + (" is" if len(lk) == 1 else " are") + " unset (both are needed)")
        else:
            if os.environ.get(PROXY_ENV) == "1":
                say("lockout", "warn", f"set while the Proxy is installed: the lockout is per address and a locked address blocks every token "
                                       f"from it, so behind the Proxy leave it unset and use the Proxy's per-client limits ({PROXY_ENV}=1)")
            else:
                say("lockout", "ok", f"{have['lockout_failures']} failures lock an address for {have['lockout_seconds']} s")

        try:
            runs = [e["summary"]["counts"] for e in store.evaluations() if e["kind"] == "walkforward" and "counts" in e["summary"]]
        except Exception as e:                  # not "no train": the check itself failed; only a fixed word or the reason, never driver text
            runs = None
            conn = getattr(store, "conn", None)
            try:
                if conn is not None and conn.info.transaction_status != 0:
                    conn.rollback()             # never leave an aborted transaction behind
            except Exception:
                pass
            say("leak_guard", "warn", "cannot read evaluations: " + (e.reason if isinstance(e, DatabaseError) else type(e).__name__))
        if runs is not None:
            if not runs:
                say("leak_guard", "not checked", "no train has run yet")
            elif "leak_guard" not in runs[-1]:
                say("leak_guard", "not checked", "the last train ran before the guard existed")
            else:
                n, bad_n = runs[-1]["leak_guard"], runs[-1].get("leak_guard_unparsed", 0)
                extra = f"; {bad_n} could not be checked (leak_guard_unparsed)" if bad_n else ""
                say("leak_guard", "warn" if (n or bad_n) else "ok",
                    f"{n} record(s) dropped in the last train: feature day on or after the outcome as_of{extra}")

        bad = []
        for key in settings.FILE_KEYS:
            if key in have:
                s = config.secret_file_state(Path(have[key]))
                if s != "ok":
                    bad.append(f"{key}: {STATE_WORD[s]}")
        named = [k for k in settings.FILE_KEYS if k in have]
        if bad:
            say("token files", "FAIL", "; ".join(bad))
        elif named:
            say("token files", "ok", ", ".join(named) + " mode 600")
        else:
            say("token files", "not checked", "no token file setting is set")

        have_remote = have if all(k in have for k in ("hub.url", "hub.token_file", "screener.url", "screener.token_file", settings.HTTP_TIMEOUT_KEY)) else None
        hub = scr = None
        if have_remote is not None and not bad:
            try:
                hub, scr = client_factory(instance, have)
            except RemoteConfigError as e:
                say("clients", "FAIL", e.reason)
        for label, client, probe, keys in (("registrar-hub", hub, lambda c: next(iter(c.theses()), None), ("hub.url", "hub.token_file")),
                                           ("screener", scr, lambda c: c.runs(limit=1), ("screener.url", "screener.token_file"))):
            if client is None:
                miss = [k for k in keys + (settings.HTTP_TIMEOUT_KEY,) if k not in have]
                say(label, "not checked", ("settings unset: " + ", ".join(miss)) if miss else "token file or client not usable")
                continue
            try:
                client.retries = 0
                probe(client)
                say(label, "ok", "answers with the token")
            except RemoteConfigError as e:
                say(label, "FAIL", e.reason)
            except RemoteError as e:
                if e.dependency:
                    down = True
                    say(label, "FAIL", "unreachable or unavailable")
                else:
                    say(label, "FAIL", e.reason)

        try:
            m = store.latest_model()
            say("model", "ok" if m else "not checked", f"{m['version']}, sample_size {m['sample_size']}" if m else "none trained yet")
        except Exception:
            say("model", "not checked", "table missing")
    finally:
        store.close()
    if down:
        return EXIT_UNAVAILABLE
    return EXIT_FAILED if failed else EXIT_OK
