import stat
from contextlib import nullcontext

import pytest

from jobfix import World
from predictor import cli, errors
from predictor.clients import HubClient, ScreenerClient


class H:
    def __init__(self, tmp, **kw):
        self.w, self.out, self.tmp = World(tmp, **kw), [], tmp
        self.w.store.close = lambda: None
        self.locks = []

    def run(self, *argv, clients=True):
        def locker(inst, kind):
            self.locks.append(kind)
            return nullcontext()
        return cli.main(["--home", str(self.tmp / "home"), *argv], self.out.append, clock=self.w.clock,
                        store_factory=lambda inst, create: self.w.store,
                        client_factory=(lambda inst, have: self.w.clients()) if clients else None, locker=locker)

    @property
    def text(self):
        return "\n".join(self.out)


@pytest.fixture
def h(tmp_path):
    h = H(tmp_path)
    yield h
    h.w.close()


def test_train_unset_min_sample_exits_4_and_names_it(h):
    h.w.configure(min_sample_size=None)
    assert h.run("train") == 4
    assert "min_sample_size" in h.text and "not set" in h.text and h.w.store.models() == []


def test_train_below_minimum_exits_4(h):
    h.w.configure(min_sample_size="1000")
    assert h.run("train") == 4 and "min_sample_size is 1000" in h.text


def test_train_then_score_then_status(h):
    h.w.configure()
    assert h.run("train") == 0 and "model base_rate-" in h.text
    assert h.run("score") == 0 and "scored 26" in " ".join(h.out)
    assert h.locks == ["train", "score"]
    h.out.clear()
    assert h.run("status") == 0 and "base_rate-" in h.text and "sample 19" in h.text.replace("sample_size ", "sample ")


def test_score_without_model_exits_4(h):
    h.w.configure()
    assert h.run("score") == 4 and "predictor train" in h.text


def test_score_unset_min_sample_exits_4(h):
    h.w.configure(min_sample_size=None)
    assert h.run("score") == 4 and "min_sample_size" in h.text


def test_dependency_down_exits_3(h):
    h.w.configure()
    h.w.hub.close()
    def clients():
        hub, scr = h.w.clients()
        hub.retries = 0
        return hub, scr
    out = cli.main(["--home", str(h.tmp / "home"), "train"], h.out.append, clock=h.w.clock, store_factory=lambda i, create=False: h.w.store,
                   client_factory=lambda i, have: clients(), locker=lambda i, k: nullcontext())
    assert out == 3


def test_json_never_shows_a_token(h):
    h.w.configure()
    h.run("train")
    from fake_remote import HUB_TOKEN, SCR_TOKEN
    assert HUB_TOKEN not in h.text and SCR_TOKEN not in h.text


def test_usage_errors_exit_2(h):
    assert h.run("nonsense") == 2
    assert h.run() == 2


def test_token_create_requires_ttl_and_never_prints_it_twice(h):
    assert h.run("token", "create", "alice.predictor") == 1 and "ttl" in h.text
    h.out.clear()
    assert h.run("token", "create", "alice.predictor", "--ttl", "30d") == 0
    assert h.out[0].startswith("pd_") and "only time" in h.out[1]
    h.out.clear()
    assert h.run("tokens", "list") == 0 and "alice.predictor" in h.text and "scopes=read" in h.text


def test_token_file_is_mode_600_and_not_shown(h):
    f = h.tmp / "sec" / "a.token"
    assert h.run("token", "create", "bob.predictor", "--ttl", "7d", "--file", str(f)) == 0
    assert stat.S_IMODE(f.stat().st_mode) == 0o600 and f.read_text().startswith("pd_")
    assert f.read_text().strip() not in h.text
    assert h.run("token", "create", "bob2.predictor", "--ttl", "7d", "--file", str(f)) == 1       # never overwrites


def test_token_revoke_rotate_audit_and_limits(h):
    assert h.run("token", "create", "a", "--ttl", "5d") == 0
    assert h.run("token", "create", "b", "--ttl", "91d") == 1
    assert h.run("token", "rotate", "a", "--grace", "2d") == 1
    assert h.run("token", "rotate", "a", "--grace", "1h") == 0
    assert h.run("token", "revoke", "a") == 0 and h.run("token", "revoke", "a") == 1
    h.out.clear()
    assert h.run("token", "audit") == 0 and "create" in h.text and "revoke" in h.text
    assert "scopes" not in h.text


def test_token_has_no_scope_option(h):
    assert h.run("token", "create", "a", "--ttl", "5d", "--scopes", "read") == 2


def test_doctor_unset_settings_are_warnings_that_name_them(h):
    h.w.configure(**{"hub.token_file": None, "min_sample_size": None})
    assert h.run("doctor") == 0
    assert "unset" in h.text and "hub.token_file" in h.text and "min_sample_size" in h.text
    assert "registrar-hub" in h.text and "not checked" in h.text


def test_doctor_all_ok(h):
    h.w.configure()
    assert h.run("doctor") == 0 and "FAIL" not in h.text and "registrar-hub   : ok" in h.text and "screener        : ok" in h.text


def test_doctor_bad_token_file_mode_fails(h):
    h.w.configure()
    h.w.hub_tok.chmod(0o644)
    assert h.run("doctor") == 1 and "FAIL" in h.text and "mode is not 600" in h.text


def test_doctor_remote_down_exits_3(h):
    h.w.configure()
    h.w.scr.close()
    assert h.run("doctor") == 3 and "unreachable" in h.text


def test_doctor_database_down_exits_3(h):
    h.w.store.down = True
    assert h.run("doctor") == 3 and "database" in h.text


def test_config_set_unset_show_with_history(h):
    assert h.run("config", "set", "min_sample_size", "30", "--reason", "owner choice") == 0 and "set: min_sample_size = 30" in h.text
    assert h.w.store.settings["min_sample_size"] == "30"
    h.out.clear()
    assert h.run("config", "set", "min_sample_size", "30") == 0 and "unchanged" in h.text
    assert h.run("config", "set", "min_sample_size", "40") == 0
    assert h.run("config", "unset", "min_sample_size", "--reason", "redo") == 0 and "min_sample_size" not in h.w.store.settings
    h.out.clear()
    assert h.run("config", "unset", "min_sample_size") == 0 and "already unset" in h.text
    hist = [(x["old"], x["new"], x["reason"]) for x in h.w.store.history if x["key"] == "min_sample_size"]
    assert hist == [(None, "30", "owner choice"), ("30", "40", None), ("40", None, "redo")]


@pytest.mark.parametrize("key,value", [("min_sample_size", "0"), ("hub.url", "http://example.com"), ("holdout.start", "2026-13-01"),
                                       ("rate_limit_per_min", "0"), ("lockout_failures", "x"), ("lockout_seconds", "-1"), ("nope", "1")])
def test_config_refuses_bad_values_and_unknown_keys_and_writes_nothing(h, key, value):
    h.w.store.settings.clear()
    assert h.run("config", "set", key, value) == 1 and h.w.store.settings == {} and h.w.store.history == []


def test_config_unset_unknown_key(h):
    assert h.run("config", "unset", "nope") == 1


def test_config_show_lists_every_key_unset_by_default_and_notes_token_files(h, tmp_path):
    h.w.store.settings.clear()
    assert h.run("config", "show") == 0
    from predictor import settings
    for k in settings.KEYS:
        assert f"{k} " in h.text and h.text.count("unset") == len(settings.KEYS)
    h.out.clear()
    h.run("config", "set", "hub.token_file", str(h.w.hub_tok))
    h.run("config", "show")
    from fake_remote import HUB_TOKEN
    assert HUB_TOKEN not in h.text and "mode 600" in h.text


def test_the_owner_keys_are_exactly_the_approved_list():
    from predictor import settings
    assert set(settings.KEYS) == {"min_sample_size", "hub.url", "hub.token_file", "screener.url", "screener.token_file",
                                  "evaluation.train_months", "evaluation.test_months", "evaluation.step_months", "holdout.start",
                                  "holdout.end", "http.timeout_s", "rate_limit_per_min", "lockout_failures", "lockout_seconds"}
    assert not set(settings.REQUIRED_FOR_TRAIN) & {"rate_limit_per_min", "lockout_failures", "lockout_seconds"}


def test_doctor_says_when_rate_limit_and_lockout_are_unset(h):
    h.w.configure()
    assert h.run("doctor") == 0
    assert "rate limit" in h.text and "no rate limit" in h.text and "no lockout" in h.text
    h.out.clear()
    for k, v in (("rate_limit_per_min", "60"), ("lockout_failures", "5"), ("lockout_seconds", "300")):
        h.w.store.settings[k] = v
    assert h.run("doctor") == 0 and "no rate limit" not in h.text and "no lockout" not in h.text
    h.out.clear()
    h.w.store.settings.pop("lockout_seconds")
    h.run("doctor")
    assert "no lockout" in h.text and "lockout_seconds" in h.text


def test_config_validates_before_the_database_is_opened(h):
    opened = []
    orig = h.w.store

    def factory(inst, create):
        opened.append(create)
        return orig
    for args in (("config", "set", "nope", "1"), ("config", "set", "min_sample_size", "0"), ("config", "unset", "nope")):
        assert cli.main(["--home", str(h.tmp / "home"), *args], h.out.append, clock=h.w.clock, store_factory=factory) == 1
    assert opened == []


def test_config_show_with_the_database_down_exits_3(h):
    h.w.store.down = True
    assert h.run("config", "show") == 3


def test_holdout_range_cannot_be_inverted(h):
    assert h.run("config", "set", "holdout.end", "2026-01-01") == 0
    assert h.run("config", "set", "holdout.start", "2026-12-01") == 1 and "holdout.start" not in h.w.store.settings
    assert h.run("config", "set", "holdout.start", "2026-01-01") == 0


def test_setting_one_lockout_key_says_the_lockout_is_still_off(h):
    h.w.store.settings.clear()
    assert h.run("config", "set", "lockout_failures", "3") == 0 and "lockout is inactive until lockout_seconds is set" in h.text


def test_doctor_shows_leak_guard_count_from_the_last_train(h):
    h.w.configure()
    h.w.store.add_evaluation({"model_version": "m1", "kind": "walkforward", "summary": {"counts": {"leak_guard": 2}}, "created_at": h.w.clock.now()})
    assert h.run("doctor") == 0 and "leak_guard" in h.text and "2" in [l for l in h.out if "leak_guard" in l][0]
    h.out.clear()
    h.run("train")
    h.out.clear()
    assert h.run("doctor") == 0 and ": ok" in [l for l in h.out if l.startswith("leak_guard")][0]


def test_doctor_leak_guard_levels(h):
    h.w.configure()
    ev = lambda counts: h.w.store.add_evaluation({"model_version": "m", "kind": "walkforward", "summary": {"counts": counts}, "created_at": h.w.clock.now()})
    ev({"records": 3})                                                # a run from before the guard
    h.run("doctor")
    line = [l for l in h.out if l.startswith("leak_guard")][0]
    assert "not checked" in line and ": ok" not in line
    h.out.clear()
    ev({"leak_guard": 0})
    h.run("doctor")
    assert ": ok" in [l for l in h.out if l.startswith("leak_guard")][0]


def test_doctor_leak_guard_database_error_is_a_warn_not_no_train(h):
    h.w.configure()
    def boom(model_version=None):
        raise errors.DatabaseError("database_unavailable")
    h.w.store.evaluations = boom
    assert h.run("doctor") == 0
    line = [l for l in h.out if l.startswith("leak_guard")][0]
    assert "warn" in line and "database_unavailable" in line and "no train" not in line


LOCK = (("rate_limit_per_min", "60"), ("lockout_failures", "5"), ("lockout_seconds", "300"))


def _lock(h):
    for k, v in LOCK:
        h.w.store.settings[k] = v


def _marker(h):
    d = h.tmp / "home" / "etc"
    d.mkdir(parents=True, exist_ok=True)
    (d / "proxy.installed").write_text("")


def test_doctor_warns_never_fails_on_lockout_behind_the_proxy(h, monkeypatch):
    monkeypatch.delenv("FINNDAEMON_HOME", raising=False)
    monkeypatch.delenv("FINDAEMON_HOME", raising=False)
    h.w.configure()
    _lock(h)
    _marker(h)
    assert h.run("doctor") == 0
    line = [l for l in h.out if l.startswith("lockout")][0]
    assert "warn" in line and "Proxy" in line and "FAIL" not in h.text
    h.out.clear()
    (h.tmp / "home" / "etc" / "proxy.installed").unlink()
    assert h.run("doctor") == 0 and "Proxy" not in h.text
    h.out.clear()
    monkeypatch.setenv("FINNDAEMON_PROXY_INSTALLED", "1")      # the old env var is no longer supported
    assert h.run("doctor") == 0 and "Proxy" not in h.text


def test_doctor_marker_under_finndaemon_home(h, monkeypatch, tmp_path):
    h.w.configure()
    _lock(h)
    prefix = tmp_path / "prefix"                              # real install: FINNDAEMON_HOME=<prefix>/var, marker in <prefix>/etc
    (prefix / "etc").mkdir(parents=True)
    (prefix / "var" / "etc").mkdir(parents=True)
    (prefix / "etc" / "proxy.installed").write_text("")
    monkeypatch.delenv("FINDAEMON_HOME", raising=False)
    monkeypatch.setenv("FINNDAEMON_HOME", str(prefix / "var"))
    assert h.run("doctor") == 0
    assert "warn" in [l for l in h.out if l.startswith("lockout")][0]
    (prefix / "etc" / "proxy.installed").unlink()
    (prefix / "var" / "etc" / "proxy.installed").write_text("")   # the old (wrong) spot no longer counts
    h.out.clear()
    assert h.run("doctor") == 0 and "Proxy" not in h.text


def test_doctor_marker_under_old_findaemon_home(h, monkeypatch, tmp_path):
    h.w.configure()
    _lock(h)
    (tmp_path / "etc").mkdir()
    (tmp_path / "var").mkdir()
    (tmp_path / "etc" / "proxy.installed").write_text("")
    monkeypatch.delenv("FINNDAEMON_HOME", raising=False)
    monkeypatch.setenv("FINDAEMON_HOME", str(tmp_path / "var"))
    assert h.run("doctor") == 0
    assert "warn" in [l for l in h.out if l.startswith("lockout")][0]


def test_doctor_lockout_unset_behind_the_proxy_is_ok(h, monkeypatch):
    monkeypatch.delenv("FINNDAEMON_HOME", raising=False)
    monkeypatch.delenv("FINDAEMON_HOME", raising=False)
    h.w.configure()
    _marker(h)
    for partial in ((), ("lockout_failures",)):               # unset, and half set: both are "no lockout"
        h.out.clear()
        h.w.store.settings.pop("lockout_failures", None)
        for k in partial:
            h.w.store.settings[k] = "5"
        assert h.run("doctor") == 0
        line = [l for l in h.out if l.startswith("lockout")][0]
        assert ": ok" in line and "per-client limits apply" in line and "warn" not in line


def test_doctor_lockout_unset_without_the_proxy_still_warns(h, monkeypatch):
    monkeypatch.delenv("FINNDAEMON_HOME", raising=False)
    monkeypatch.delenv("FINDAEMON_HOME", raising=False)
    h.w.configure()
    h.run("doctor")
    assert "warn" in [l for l in h.out if l.startswith("lockout")][0]


def _tok(h, name="a"):
    assert h.run("token", "create", name, "--ttl", "5d") == 0
    h.out.clear()


def test_rotate_file_writes_only_to_the_file_and_prints_only_the_path(h):
    _tok(h)
    f = h.tmp / "sec" / "n.token"
    assert h.run("token", "rotate", "a", "--grace", "1h", "--file", str(f)) == 0
    secret = f.read_text().strip()
    assert stat.S_IMODE(f.stat().st_mode) == 0o600 and secret.startswith("pd_")
    assert h.text.strip() == str(f) and secret not in h.text and secret.split("_")[2] not in h.text


def test_rotate_file_refuses_existing_symlink_empty_and_changes_nothing(h):
    _tok(h)
    row = h.w.store.token_repo.find("a")
    ex = h.tmp / "exists"
    ex.write_text("x")
    link = h.tmp / "link"
    link.symlink_to(h.tmp / "elsewhere")
    for bad in (str(ex), str(link), ""):
        assert h.run("token", "rotate", "a", "--file", bad) == 1
    assert ex.read_text() == "x" and not (h.tmp / "elsewhere").exists()
    assert h.w.store.token_repo.find("a") == row and not any(a[1] == "rotate" for a in h.w.store.token_repo.audit)


def test_rotate_file_failed_write_commits_nothing(h):
    _tok(h)
    row = h.w.store.token_repo.find("a")
    blocker = h.tmp / "blocker"
    blocker.write_text("x")
    assert h.run("token", "rotate", "a", "--grace", "1h", "--file", str(blocker / "n.token")) == 1
    assert h.w.store.token_repo.find("a") == row and not any(a[1] == "rotate" for a in h.w.store.token_repo.audit)


def test_rotate_grace_over_one_day_with_file_writes_no_file(h):
    _tok(h)
    f = h.tmp / "n.token"
    assert h.run("token", "rotate", "a", "--grace", "2d", "--file", str(f)) == 1 and not f.exists()


def test_create_refuses_an_empty_file_path(h):
    assert h.run("token", "create", "a", "--ttl", "5d", "--file", "") == 1 and "pd_" not in h.text


def test_audit_user_json_lists_that_users_tokens_without_secrets(h):
    import json
    assert h.run("token", "create", "alice.predictor", "--ttl", "5d") == 0
    token = h.out[0]
    assert h.run("token", "create", "bob.predictor", "--ttl", "5d") == 0
    tid = token.split("_")[1]
    svc = cli.TokenService(h.w.store.token_repo, h.w.clock)
    svc.audit_call(tid, "GET /v1/scores", 200)
    svc.audit_call(tid, "GET /v1/scores", 200)
    h.out.clear()
    assert h.run("token", "audit", "--user", "alice", "--json") == 0
    data = json.loads(h.text)
    assert [d["name"] for d in data] == ["alice.predictor"]
    d = data[0]
    assert d["status"] == "active" and d["calls"] == 2 and d["last_used"] and d["expires_at"]
    assert token not in h.text and token.split("_")[2] not in h.text and "sha" not in h.text
    h.out.clear()
    assert h.run("token", "audit", "--user", "carol", "--json") == 0 and json.loads(h.text) == []


@pytest.mark.parametrize("name", ["Alice", "1a", "a.b", "", "a" * 25, "a b"])
def test_audit_user_name_must_match_the_user_pattern(h, name):
    assert h.run("token", "audit", "--user", name, "--json") == 1


def test_audit_user_and_json_go_together(h):
    assert h.run("token", "audit", "--user", "alice") == 1
    assert h.run("token", "audit", "--json") == 1


def test_rotate_file_is_removed_when_the_commit_fails_after_delivery(h):
    _tok(h)
    row = h.w.store.token_repo.find("a")
    repo = h.w.store.token_repo
    orig = repo.atomic
    from contextlib import contextmanager

    @contextmanager
    def failing_commit():
        with orig():
            yield
        raise errors.DatabaseError("commit failed")
    repo.atomic = failing_commit
    f = h.tmp / "n.token"
    assert h.run("token", "rotate", "a", "--file", str(f)) == 3
    assert not f.exists()


def test_rotate_file_never_unlinks_a_file_it_did_not_create(h):
    _tok(h)
    f = h.tmp / "pre"
    f.write_text("mine")
    assert h.run("token", "rotate", "a", "--file", str(f)) == 1 and f.read_text() == "mine"


@pytest.mark.parametrize("cmd", ["create", "rotate"])
def test_token_file_refuses_dotdot_and_symlinked_ancestors(h, cmd):
    if cmd == "rotate":
        _tok(h)
    base = [("token", "rotate", "a") if cmd == "rotate" else ("token", "create", "a", "--ttl", "5d")][0]
    real = h.tmp / "real"
    real.mkdir()
    (h.tmp / "lnk").symlink_to(real)
    (real / "sub").mkdir()
    for bad in (f"{h.tmp}/lnk/n.token", f"{h.tmp}/lnk/sub/n.token", f"{h.tmp}/real/../n.token", f"{h.tmp}/real/sub/../../n.token"):
        h.out.clear()
        assert h.run(*base, "--file", bad) == 1, bad
    assert list(real.iterdir()) == [real / "sub"] and not (h.tmp / "n.token").exists()
    if cmd == "rotate":
        assert not any(a[1] == "rotate" for a in h.w.store.token_repo.audit)
    else:
        assert h.w.store.token_repo.list() == []                 # refused before anything was created


@pytest.mark.parametrize("cmd", ["create", "rotate"])
def test_token_file_creates_missing_parents_with_mode_700(h, cmd):
    if cmd == "rotate":
        _tok(h)
    base = ("token", "rotate", "a") if cmd == "rotate" else ("token", "create", "a", "--ttl", "5d")
    f = h.tmp / "x" / "y" / "n.token"
    assert h.run(*base, "--file", str(f)) == 0
    assert stat.S_IMODE((h.tmp / "x").stat().st_mode) == 0o700 and stat.S_IMODE((h.tmp / "x" / "y").stat().st_mode) == 0o700
