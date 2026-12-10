"""A world for the job and CLI tests: fake Registrar-Hub and Screener on loopback, an in-memory store with the owner's settings."""
import os
from datetime import datetime, timezone

from fake_remote import HUB_TOKEN, SCR_TOKEN, hub_server, idea, outcome, screener_server, thesis
from memstore import MemStore
from predictor.clients import HubClient, ScreenerClient
from predictor.clock import FakeClock

T0 = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


def tokfile(tmp, name, token):
    p = tmp / name
    p.write_text(token + "\n")
    os.chmod(p, 0o600)
    return p


class World:
    """24 closed theses, one every 2 weeks from 2026-01-05 (excess alternates), plus 2 open ones; ideas the day before each."""

    def __init__(self, tmp, n_closed=24, extra_open=2):
        from datetime import date, timedelta
        self.tmp, self.clock, self.store = tmp, FakeClock(T0), MemStore()
        ts, outs, ideas = [], {}, []
        d0 = date(2026, 1, 5)
        for i in range(n_closed + extra_open):
            day = d0 + timedelta(days=14 * i)
            t = thesis(i + 1, "AAA" if i % 2 else "BBB", day.isoformat())
            ts.append(t)
            if i < n_closed:
                outs[t["thesis_id"]] = outcome(t["thesis_id"], 1.5 if i % 3 else -1.0, as_of=(day + timedelta(days=7)).isoformat())
            else:
                outs[t["thesis_id"]] = outcome(t["thesis_id"], None, status="open")
            ideas.append(idea(i + 1, t["ticker"], (day - timedelta(days=1)).isoformat(), 100.0 + i))
        self.hub, self.scr = hub_server(ts, outs), screener_server(ideas)
        self.hub_tok = tokfile(tmp, "hub.tok", HUB_TOKEN)
        self.scr_tok = tokfile(tmp, "scr.tok", SCR_TOKEN)
        self.hits = sum(1 for i in range(n_closed) if i % 3)
        self.n_closed = n_closed

    def configure(self, **over):
        s = {"min_sample_size": "10", "hub.url": self.hub.url, "hub.token_file": str(self.hub_tok), "screener.url": self.scr.url,
             "screener.token_file": str(self.scr_tok), "evaluation.train_months": "3", "evaluation.test_months": "2",
             "evaluation.step_months": "2", "holdout.start": "2026-10-01", "holdout.end": "2026-12-31", "http.timeout_s": "5"}
        s.update(over)
        for k, v in s.items():
            if v is None:
                self.store.settings.pop(k, None)
            else:
                self.store.settings[k] = v
        return self

    def clients(self):
        return HubClient(self.hub.url, self.hub_tok, timeout_s=5), ScreenerClient(self.scr.url, self.scr_tok, timeout_s=5)

    def close(self):
        self.hub.close(), self.scr.close()
