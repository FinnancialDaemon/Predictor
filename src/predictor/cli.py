"""`predictor ...`: the command line (design.md S14, predictor.md section 2).

  predictor [--home DIR] [--instance NAME] [--port N] COMMAND
    train                     refuses below the owner's min_sample_size or while a needed setting is unset
    score                     the same refusals; scores every published thesis once per model version
    status                    database, settings still unset, latest model, daemon
    doctor                    read-only checks; 0 ok, 3 database or a remote unreachable, else 1 when a check failed
    serve                     the REST daemon in the foreground (loopback)
    token|tokens create NAME --ttl 30d [--file PATH] | list | revoke NAME | rotate NAME [--grace 1h] | audit [--failed] [--limit N]

    config set KEY VALUE [--reason TEXT] | unset KEY [--reason TEXT] | show     the owner's settings (approved 2026-12-07)

Settings live in the database (`settings`, `settings_history`); only the approved keys exist, values are validated, nothing has a
default, and while one is unset `train` and `score` refuse and name it. No command takes a secret as an argument. All output goes through `out`.
Exit codes: 0 done, 1 refused or failed, 2 usage, 3 database or dependency unavailable or job busy, 4 a setting unset or the
record below min_sample_size (nothing was done).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

from . import config, daemon, dbconfig, doctor, jobs, pgdb, settings
from .auth import AuthError, PgTokenRepo, TokenService, write_token_file
from .clients import HubClient, ScreenerClient
from .clock import SystemClock
from .errors import (EXIT_FAILED, EXIT_NO_POLICY, EXIT_OK, EXIT_UNAVAILABLE, EXIT_USAGE, BelowMinimum, ConfigError, DatabaseError,
                     JobBusy, NoModel, PredictorError, RemoteError, SettingMissing, TrainError)
from .store import open_pg_store


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="predictor", description="Predictor (S14)")
    p.add_argument("--home", help="data directory (default: PREDICTOR_HOME, else $FINDAEMON_HOME/predictor, else ~/.predictor)")
    p.add_argument("--instance", help="data set name (default: PREDICTOR_INSTANCE or 'default')")
    p.add_argument("--port", type=int, help="API port (default: PREDICTOR_PORT, else 8708; 8808 for instance 'live')")
    fs = p.add_subparsers(dest="cmd", required=True)
    fs.add_parser("train", help="train the baseline model on the public record (refuses below min_sample_size)")
    fs.add_parser("score", help="score published theses with the latest model (refuses below min_sample_size)")
    fs.add_parser("status", help="database, unset settings, latest model, daemon")
    fs.add_parser("doctor", help="read-only checks of the database, token files and both remotes")
    c = fs.add_parser("config", help="the owner's settings (set, unset, show); history is kept")
    cs = c.add_subparsers(dest="config_cmd", required=True)
    cset = cs.add_parser("set")
    cset.add_argument("key")
    cset.add_argument("value")
    cset.add_argument("--reason")
    cun = cs.add_parser("unset")
    cun.add_argument("key")
    cun.add_argument("--reason")
    cs.add_parser("show")
    fs.add_parser("serve", help="run the REST daemon in the foreground (loopback)")
    t = fs.add_parser("tokens", aliases=["token"], help="API tokens (created only here, at the local CLI)")
    ts = t.add_subparsers(dest="tokens_cmd", required=True)
    tc = ts.add_parser("create", help="create a read token (shown once)")
    tc.add_argument("name")
    tc.add_argument("--ttl", help="REQUIRED, for example 30d (maximum 90d); there is no default")
    tc.add_argument("--file", help="write the token to this new file (mode 600) instead of printing it")
    ts.add_parser("list")
    ts.add_parser("revoke").add_argument("name")
    tr = ts.add_parser("rotate", help="new secret for a token (shown once); the old one lives on for --grace (at most 1d)")
    tr.add_argument("name")
    tr.add_argument("--grace", help="for example 1h (default none, maximum 1d)")
    tr.add_argument("--file", help="write the new token to this new file (mode 600) instead of printing it; prints only the path")
    ta = ts.add_parser("audit", help="token audit rows: endpoint templates and statuses, never a secret")
    ta.add_argument("--failed", action="store_true", help="refusals only")
    ta.add_argument("--limit", type=int, help="the newest N rows")
    ta.add_argument("--user", help="with --json: that user's tokens (names NAME.<service>): status, expiry, calls, last use")
    ta.add_argument("--json", action="store_true", help="with --user: print a JSON list, never a secret or hash")
    return p


def default_clients(instance, have):
    timeout = int(have[settings.HTTP_TIMEOUT_KEY])
    return (HubClient(have["hub.url"], have["hub.token_file"], timeout), ScreenerClient(have["screener.url"], have["screener.token_file"], timeout))


def default_locker(instance, kind):
    return pgdb.job_lock(dbconfig.load_dsn(instance), kind)


def _tokens(args, instance, factory, clock, out) -> int:
    cmd = args.tokens_cmd
    path = None
    if cmd == "audit" and bool(args.user is not None) != bool(args.json):
        raise AuthError("--user and --json go together")
    if cmd in ("create", "rotate") and args.file is not None:
        if not args.file.strip():
            raise AuthError("--file needs a path")
        path = Path(args.file).expanduser()
        if os.path.lexists(path):               # also true for any symlink, dangling or not
            raise AuthError(f"{path} already exists; remove it first")
    store = factory(instance, create=(cmd != "list"))
    try:
        svc = TokenService(store.token_repo, clock)
        if cmd == "create":
            token_id, token = svc.create(args.name, "read", args.ttl)
            if path:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    write_token_file(path, token)
                except OSError:
                    svc.revoke(token_id)            # a token nobody holds must not stay active
                    raise AuthError(f"cannot write the token file {path}; the token was revoked") from None
                out(f"token {args.name} written to {path} (mode 600); it is not shown")
            else:
                out(token)
                out("this is the only time the token is shown; give it to its holder as a Bearer token")
        elif cmd == "rotate":
            if path:
                made = []

                def deliver(token):
                    try:
                        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                        write_token_file(path, token)       # exclusive create: it only succeeds for a file this call made
                        made.append(path)
                    except OSError:
                        raise AuthError(f"cannot write the token file {path}; the token was not rotated") from None
                try:
                    svc.rotate(args.name, args.grace, deliver)
                except BaseException:
                    for f in made:                          # the commit failed after delivery: no file may outlive the old secret
                        f.unlink(missing_ok=True)
                    raise
                out(str(path))
            else:
                _, token = svc.rotate(args.name, args.grace)
                out(token)
                out("this is the only time the token is shown; redirect it to the holder's file (the old secret ends after the grace)")
        elif cmd == "audit":
            if args.limit is not None and args.limit < 1:
                raise AuthError("--limit must be 1 or more")
            if args.user is not None:
                out(json.dumps(svc.user_tokens(args.user), indent=2))
                return EXIT_OK
            for at, tid, action, endpoint, status in svc.audit(args.failed, args.limit):
                out(f"{at:%Y-%m-%dT%H:%M:%SZ} {tid or '-':16} {action:14} {endpoint or '-'} {status if status is not None else '-'}")
        elif cmd == "list":
            now = clock.now()
            for t in svc.list():
                out(f"{t.name:20} {t.id} {t.status(now):8} scopes={','.join(t.scopes)} expires={t.expires_at:%Y-%m-%d}")
        else:
            out(f"revoked {svc.revoke(args.name)}")
    finally:
        store.close()
    return EXIT_OK


def _file_note(value: str) -> str:
    state = config.secret_file_state(Path(value))
    return {"ok": "file present, mode 600", "missing": "file missing", "bad_mode": "file mode is not 600 (it will be refused)",
            "not_file": "not a regular file"}[state]


def _config(args, instance, factory, clock, out) -> int:
    cmd = args.config_cmd
    if cmd == "set":                                    # validate before anything is opened or created
        value = settings.validate_setting(args.key, args.value)
    elif cmd == "unset" and args.key not in settings.KEYS:
        raise ConfigError(f"unknown key {args.key!r}; keys: {', '.join(settings.KEYS)}")
    store = factory(instance, create=cmd != "show")
    try:
        if cmd == "set":
            have = store.get_settings()
            lo, hi = {"holdout.start": (None, "holdout.end"), "holdout.end": ("holdout.start", None)}.get(args.key, (None, None))
            if lo and lo in have and have[lo] > value or hi and hi in have and value > have[hi]:
                raise ConfigError(f"{args.key}: the holdout start must not be after its end")
            changed = have.get(args.key) != value
            if changed:
                store.set_setting(args.key, value, args.reason, clock.now())
            out(f"{'set' if changed else 'unchanged'}: {args.key} = {value}")
            pair = {"lockout_failures": "lockout_seconds", "lockout_seconds": "lockout_failures"}.get(args.key)
            if pair and pair not in have:
                out(f"note: the lockout is inactive until {pair} is set")
        elif cmd == "unset":
            changed = args.key in store.get_settings()
            if changed:
                store.unset_setting(args.key, args.reason, clock.now())
            out(f"{'unset' if changed else 'already unset'}: {args.key}")
        else:
            have = store.get_settings()
            for k in settings.KEYS:
                v = have.get(k)
                out(f"{k:24} " + ("unset" if v is None else v + (f"  [{_file_note(v)}]" if k in settings.FILE_KEYS else "")))
    finally:
        store.close()
    return EXIT_OK


def _status(instance, factory, out) -> int:
    try:
        store = factory(instance, create=False)
    except Exception:
        out("database: unavailable")
        store = None
    if store is not None:
        try:
            have = store.get_settings()
            out("database: ok")
            unset = [k for k in settings.REQUIRED_FOR_TRAIN if k not in have]
            out("settings unset: " + (", ".join(unset) if unset else "none"))
            m = store.latest_model()
            out("model: " + (f"{m['version']} sample_size {m['sample_size']} trained {m['trained_from']}..{m['trained_through']}"
                             if m else "none trained"))
            out(f"scores: {len(store.scores(limit=1)[0])} or more" if store.scores(limit=1)[0] else "scores: none")
        except Exception:
            out("database: unavailable")
        finally:
            store.close()
    pid = daemon.read_pid(instance)
    if pid is None:
        out("daemon: not running (predictor serve)")
    else:
        out(f"daemon: running (pid {pid}, port {instance.port}, health {'ok' if daemon.health(instance.port) else 'NOT ANSWERING'})")
    return EXIT_OK


def _job(name, instance, factory, client_factory, locker, clock, out) -> int:
    with locker(instance, name):
        store = factory(instance, create=True)
        try:
            have = settings.require(store.get_settings(), settings.REQUIRED_FOR_TRAIN if name == "train" else settings.REQUIRED_FOR_SCORE)
            hub, scr = client_factory(instance, have)
            if name == "train":
                r = jobs.train(store, hub, scr, clock)
                out(f"{'trained' if r.created else 'unchanged'}: model {r.version}, sample_size {r.sample_size}, "
                    f"training window {r.trained_from}..{r.trained_through}")
            else:
                r = jobs.score(store, hub, clock)
                out(f"scored {r.scored} thesis(es) with model {r.version} ({r.already} already scored); scores are advisory only")
        finally:
            store.close()
    return EXIT_OK


def run(args, instance, *, out, clock, factory, client_factory, locker) -> int:
    if args.cmd in ("train", "score"):
        return _job(args.cmd, instance, factory, client_factory or default_clients, locker or default_locker, clock, out)
    if args.cmd == "config":
        return _config(args, instance, factory, clock, out)
    if args.cmd == "status":
        return _status(instance, factory, out)
    if args.cmd == "doctor":
        return doctor.doctor(instance, factory, client_factory or default_clients, out)
    if args.cmd == "serve":
        return daemon.run_with_pidfile(instance, None)
    return _tokens(args, instance, factory, clock, out)


def main(argv=None, out=print, *, clock=None, store_factory=None, client_factory=None, locker=None) -> int:
    try:
        args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as e:
        return EXIT_USAGE if e.code else EXIT_OK
    clock = clock or SystemClock()
    try:
        instance = config.get_instance(args.instance, args.home, args.port)
        return run(args, instance, out=out, clock=clock, factory=store_factory or open_pg_store, client_factory=client_factory,
                   locker=(locker or (lambda i, k: nullcontext())) if store_factory else locker)
    except SettingMissing as e:
        out(f"refused: {e.reason}. Nothing was done.")
        return EXIT_NO_POLICY
    except BelowMinimum as e:
        out(f"refused: {e.reason}; nothing is trained, scored or served below the owner's minimum.")
        return EXIT_NO_POLICY
    except NoModel as e:
        out(f"refused: {e.reason}.")
        return EXIT_NO_POLICY
    except JobBusy as e:
        out(f"busy: {e.reason}")
        return EXIT_UNAVAILABLE
    except DatabaseError:
        out("error: the database is not available")
        return EXIT_UNAVAILABLE
    except RemoteError as e:
        out(f"error: {e.reason}")
        return EXIT_UNAVAILABLE if e.dependency else EXIT_FAILED
    except (AuthError, ConfigError, TrainError, PredictorError) as e:
        out(f"error: {e.reason}")
        return EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
