"""In-memory store and token repo for offline tests: the same contract as predictor.store.PgStore and auth.PgTokenRepo
(tests/test_store.py runs one contract over both)."""
from contextlib import contextmanager, nullcontext
from dataclasses import replace


class MemTokenRepo:
    def __init__(self):
        self.rows, self.audit, self.audit_at = {}, [], []

    @contextmanager
    def atomic(self):
        snap = (dict(self.rows), list(self.audit), list(self.audit_at))
        try:
            yield
        except BaseException:
            self.rows, self.audit, self.audit_at = snap
            raise

    def call_stats(self):
        out = {}
        for at, (tid, action, *_rest) in zip(self.audit_at, self.audit):
            if action == "call" and tid:
                n, last = out.get(tid, (0, None))
                out[tid] = (n + 1, at if last is None or at > last else last)
        return out
    def get(self, i): return self.rows.get(i)
    def find(self, s): return next((r for r in self.rows.values() if s in (r.id, r.name)), None)
    def name_taken(self, n): return any(r.name == n for r in self.rows.values())
    def insert(self, row): self.rows[row.id] = row
    def set_revoked(self, i, at): self.rows[i] = replace(self.rows[i], revoked_at=at)
    def list(self): return sorted(self.rows.values(), key=lambda r: (r.created_at, r.name))

    def add_audit(self, at, token_id, action, endpoint, status):
        self.audit.append((token_id, action, endpoint, status))
        self.audit_at.append(at)

    def set_rotated(self, token_id, secret_sha256, prev_sha256, prev_valid_until, expires_at):
        self.rows[token_id] = replace(self.rows[token_id], secret_sha256=secret_sha256, prev_sha256=prev_sha256,
                                      prev_valid_until=prev_valid_until, expires_at=expires_at)

    def audit_rows(self, failed_only, limit):
        rows = [(at, *a) for at, a in zip(self.audit_at, self.audit)]
        rows = [r for r in rows if not failed_only or r[2].startswith("denied") or (r[4] or 0) >= 400]
        return rows[-limit:] if limit else rows


class MemStore:
    """Same method contract as PgStore."""

    def __init__(self):
        self.settings, self.history, self._models, self._evals, self._scores = {}, [], [], [], []
        self.token_repo = MemTokenRepo()
        self.down = False

    def _chk(self):
        if self.down:
            from predictor.errors import DatabaseError
            raise DatabaseError("database_unavailable")

    def close(self): pass
    def ping(self): self._chk()
    def schema_version(self): return 1

    def get_settings(self):
        self._chk()
        return dict(sorted(self.settings.items()))

    def set_setting(self, key, value, reason, at, actor="owner"):
        self.history.append({"at": at, "key": key, "old": self.settings.get(key), "new": value, "actor": actor, "reason": reason})
        self.settings[key] = value

    def unset_setting(self, key, reason, at, actor="owner"):
        self.history.append({"at": at, "key": key, "old": self.settings.pop(key, None), "new": None, "actor": actor, "reason": reason})

    def settings_history(self): return list(self.history)

    def add_model(self, m):
        self._chk()
        if any(x["version"] == m["version"] for x in self._models):
            return False
        self._models.append(dict(m))
        return True

    def models(self):
        self._chk()
        return [dict(m) for m in self._models]

    def latest_model(self):
        return dict(self._models[-1]) if self._models else None

    def add_evaluation(self, e):
        self._evals.append(dict(e))

    def evaluations(self, model_version=None):
        return [dict(e) for e in self._evals if model_version in (None, e["model_version"])]

    def add_score(self, s):
        self._chk()
        if any((x["thesis_id"], x["model_version"]) == (s["thesis_id"], s["model_version"]) for x in self._scores):
            return False
        self._scores.append({**s, "seq": len(self._scores) + 1})
        return True

    def scored_ids(self, model_version):
        return {s["thesis_id"] for s in self._scores if s["model_version"] == model_version}

    def scores(self, *, thesis_id=None, after=0, limit=50):
        self._chk()
        rows = [s for s in self._scores if s["seq"] > after and thesis_id in (None, s["thesis_id"])]
        more = len(rows) > limit
        rows = rows[:limit]
        return [dict(r) for r in rows], (rows[-1]["seq"] if more else None)

    def latest_score(self, thesis_id):
        rows = [s for s in self._scores if s["thesis_id"] == thesis_id]
        return dict(rows[-1]) if rows else None
