"""The training record: one row per published thesis whose Registrar-Hub outcome is closed and filled, with the Screener idea
that was visible on the thesis's plan date (point in time). Read only through the two REST clients (IF-S31, IF-S32).

The anchor day of a thesis is the Hub's `received_at` (the America/New_York session day, as the Hub counts sessions) from the thesis summary when the Hub serves it; only when the field is
absent (or null) does `plan_date` stand in, and the record says so (`anchor_source`, counted as `anchor_fallback`).

Leak guard: a record whose feature day (the idea's `as_of`) is on or after its outcome's `as_of` is dropped and counted as `leak_guard`; one whose feature day or outcome `as_of` cannot be read is dropped and counted as `leak_guard_unparsed`.
The anchor is not changed by it."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo
from decimal import Decimal

from .errors import RemoteMalformed
from .holdout import Seal
from .model import dec
from .pit import IdeaSource


@dataclass(frozen=True)
class Record:
    thesis_id: str
    ticker: str
    anchor: date
    state: str
    excess_pct: Decimal
    realized_return_pct: Decimal | None
    r_multiple: Decimal | None
    outcome_as_of: date | None
    features: dict | None
    anchor_source: str = "received_at"


@dataclass
class BuildResult:
    records: list
    counts: dict


def _features(idea: dict | None) -> dict | None:
    if idea is None:
        return None
    return {"idea_id": idea["idea_id"], "as_of": str(idea["as_of"])[:10], "strategy": idea.get("strategy"),
            "horizon_class": idea.get("horizon_class"), "reference_price": dec(idea.get("reference_price"))}


SESSION_ZONE = ZoneInfo("America/New_York")


def _day(v) -> date | None:
    """A date, a datetime or an ISO date / datetime string as a day; None for anything else (never raises)."""
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    if isinstance(v, str):
        try:
            return date.fromisoformat(v[:10]) if len(v) >= 10 else None
        except ValueError:
            return None
    return None


def _anchor(t: dict) -> tuple[date, str]:
    """(day, source): the session day (New York) of `received_at`, else the plan date labelled as the fallback. A `received_at` that
    is present but not an ISO timestamp with an offset is malformed (never silently replaced by the plan date)."""
    if t.get("received_at") is None:
        return date.fromisoformat(str(t["plan_date"])[:10]), "plan_date_fallback"
    r = t["received_at"]
    if not isinstance(r, str):
        raise ValueError("received_at")
    dt = datetime.fromisoformat(r.replace("Z", "+00:00"))
    if dt.tzinfo is None or "T" not in r:
        raise ValueError("received_at")
    return dt.astimezone(SESSION_ZONE).date(), "received_at"


def build_records(hub, screener, *, seal: Seal | None = None) -> BuildResult:
    counts = dict.fromkeys(("theses", "unpublished", "no_outcome", "not_closed", "sealed", "no_feature", "anchor_fallback", "leak_guard", "leak_guard_unparsed", "records"), 0)
    ideas = IdeaSource(list(screener.ideas()), seal=seal)
    out = []
    try:
        for t in hub.theses():
            counts["theses"] += 1
            if not t.get("published"):
                counts["unpublished"] += 1
                continue
            anchor, source = _anchor(t)
            plan = date.fromisoformat(str(t["plan_date"])[:10])
            if seal is not None and (seal.holds(anchor) or seal.holds(plan)):
                counts["sealed"] += 1
                continue
            o = hub.outcome(t["thesis_id"])
            if o is None:
                counts["no_outcome"] += 1
                continue
            excess = dec(o.get("excess_pct"))
            if o.get("status") != "closed" or excess is None:
                counts["not_closed"] += 1
                continue
            oa = o.get("as_of")
            known = _day(oa)
            if seal is not None and known is not None and seal.overlaps(min(anchor, plan), known):
                counts["sealed"] += 1               # lived through, or first known inside, the holdout: holdout information
                continue
            feats = _features(ideas.asof(t["ticker"], anchor))
            if feats is not None:
                fday = _day(feats["as_of"])
                if fday is None or known is None:
                    counts["leak_guard_unparsed"] += 1      # cannot be checked (missing or unparseable day): dropped, not fatal
                    continue
                if fday >= known:
                    counts["leak_guard"] += 1       # the feature day is not before the day the outcome became known: dropped
                    continue
            counts["no_feature"] += feats is None
            counts["anchor_fallback"] += source != "received_at"
            out.append(Record(t["thesis_id"], t["ticker"], anchor, str(t.get("state")), excess, dec(o.get("realized_return_pct")),
                              dec(o.get("r_multiple")), known, feats, source))
    except (KeyError, ValueError, TypeError):
        raise RemoteMalformed("a thesis or outcome row does not have the documented shape") from None
    out.sort(key=lambda r: (r.anchor, r.thesis_id))
    counts["records"] = len(out)
    return BuildResult(out, counts)
