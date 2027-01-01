"""Point-in-time access to the Screener's ideas (IF-S32). The one rule: a feature is used only when its `as_of` is on or before
the day of the thesis (predictor.md section 3). A sealed holdout is never even held in memory."""
from __future__ import annotations

from bisect import bisect_right
from datetime import date

from .holdout import Seal


class PitError(Exception):
    pass


def _day(x) -> date:
    return x if isinstance(x, date) else date.fromisoformat(str(x)[:10])


class IdeaSource:
    def __init__(self, ideas: list[dict], seal: Seal | None = None):
        self.seal = seal
        by: dict[str, list] = {}
        for r in ideas:
            d = _day(r["as_of"])
            if seal is not None and seal.holds(d):
                continue
            by.setdefault(r["ticker"], []).append((d, r["idea_id"], r))
        self._by = {t: sorted(v, key=lambda x: (x[0], x[1])) for t, v in by.items()}
        self._keys = {t: [x[0] for x in v] for t, v in self._by.items()}

    def _rows(self) -> list[dict]:
        return [x[2] for v in self._by.values() for x in v]

    def asof(self, ticker: str, day) -> dict | None:
        """The latest idea of `ticker` with as_of <= day, or None. After
        the holdout an idea from before it is not returned: a newer one
        may be sealed, so the older one could be stale."""
        day = _day(day)
        if self.seal:
            self.seal.check(day, f"read of {ticker}")
        i = bisect_right(self._keys.get(ticker, []), day)
        if not i:
            return None
        found, _, row = self._by[ticker][i - 1]
        if self.seal and self.seal.overlaps(found, day):
            return None
        return row
