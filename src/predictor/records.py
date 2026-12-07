"""The training record: one row per published thesis whose Registrar-Hub outcome is closed and filled, with the Screener idea
that was visible on the thesis's plan date (point in time). Read only through the two REST clients (IF-S31, IF-S32).

`plan_date` is the anchor day because the Hub's list route does not serve `received_at` (QUESTION in the report)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .errors import RemoteMalformed
from .holdout import Seal
from .model import dec
from .pit import IdeaSource


@dataclass(frozen=True)
class Record:
    thesis_id: str
    ticker: str
    plan_date: date
    state: str
    excess_pct: Decimal
    realized_return_pct: Decimal | None
    r_multiple: Decimal | None
    outcome_as_of: date | None
    features: dict | None


@dataclass
class BuildResult:
    records: list
    counts: dict


def _features(idea: dict | None) -> dict | None:
    if idea is None:
        return None
    return {"idea_id": idea["idea_id"], "as_of": str(idea["as_of"])[:10], "strategy": idea.get("strategy"),
            "horizon_class": idea.get("horizon_class"), "reference_price": dec(idea.get("reference_price"))}


def build_records(hub, screener, *, seal: Seal | None = None) -> BuildResult:
    counts = dict.fromkeys(("theses", "unpublished", "no_outcome", "not_closed", "sealed", "no_feature", "records"), 0)
    ideas = IdeaSource(list(screener.ideas()), seal=seal)
    out = []
    try:
        for t in hub.theses():
            counts["theses"] += 1
            if not t.get("published"):
                counts["unpublished"] += 1
                continue
            plan_date = date.fromisoformat(str(t["plan_date"])[:10])
            if seal is not None and seal.closed and plan_date >= seal.start:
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
            feats = _features(ideas.asof(t["ticker"], plan_date))
            counts["no_feature"] += feats is None
            oa = o.get("as_of")
            out.append(Record(t["thesis_id"], t["ticker"], plan_date, str(t.get("state")), excess, dec(o.get("realized_return_pct")),
                              dec(o.get("r_multiple")), date.fromisoformat(str(oa)[:10]) if oa else None, feats))
    except (KeyError, ValueError, TypeError):
        raise RemoteMalformed("a thesis or outcome row does not have the documented shape") from None
    out.sort(key=lambda r: (r.plan_date, r.thesis_id))
    counts["records"] = len(out)
    return BuildResult(out, counts)
