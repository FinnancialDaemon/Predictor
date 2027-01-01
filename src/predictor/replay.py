"""Replay of a baseline over the public record (adapted from the Registrar's replay). Deterministic: no clock, no randomness
outside the predictor's own seeded draw; `to_json()` is canonical and byte-identical on rerun.

The label of a prediction is the Registrar-Hub outcome already on the record (closed, filled, excess return versus the
benchmark). A baseline "fires" when it proposes a thesis for a record; the replay reports what those records realised. It
simulates nothing: Predictor has no bar source (the Blueprint gives it none), so `rule_v0`, which needs bars, abstains."""
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .holdout import Seal
from .model import q6

WEAKNESSES = ("labels are the Hub's tracked outcomes: only published, closed, filled theses exist, so abstentions cannot be graded",
              "the only price a baseline sees is the Screener idea's reference price: no bars, so rule_v0 abstains",
              "the plan date, not the receipt time, anchors point-in-time (the Hub's list route does not serve received_at)")


def summarize(preds: list[dict]) -> dict:
    ex = [Decimal(p["excess_pct"]) for p in preds]
    hit = sum(1 for e in ex if e > 0)
    miss = len(ex) - hit
    return {"n_predictions": len(preds), "hit": hit, "miss": miss,
            "hit_rate": q6(Decimal(hit) / len(ex)) if ex else None,
            "mean_excess_pct": q6(sum(ex) / len(ex)) if ex else None}


def bundle_of(r) -> dict:
    price = (r.features or {}).get("reference_price")
    return {"symbol": r.ticker, "as_of": r.anchor, "mode": "record", "data_quality": "n/a",
            "bars": [{"close": price, "volume": 0}] if price is not None else []}


@dataclass
class ReplayResult:
    meta: dict
    predictions: list
    counts: dict
    summary: dict

    def to_json(self) -> str:
        return json.dumps({**self.meta, "counts": self.counts, "summary": self.summary, "predictions": self.predictions},
                          sort_keys=True, separators=(",", ":"))


def replay(predictor, params: dict, records: list, start: date, end: date, *, seal: Seal | None = None) -> ReplayResult:
    if seal:
        seal.check_range(start, end, "replay window")
    if start > end:
        raise ValueError("bad window")
    preds, counts = [], {"records": 0, "fired": 0, "abstained": 0}
    for r in sorted(records, key=lambda r: (r.anchor, r.thesis_id)):
        if not start <= r.anchor <= end:
            continue
        counts["records"] += 1
        out = predictor.predict(bundle_of(r), params)
        if not out:
            counts["abstained"] += 1
            continue
        counts["fired"] += 1
        th = out[0]
        preds.append({"thesis_id": r.thesis_id, "symbol": r.ticker, "event_time": r.anchor.isoformat(),
                      "predictor_id": th["predictor_id"], "version": th["version"], "params_hash": th["params_hash"],
                      "code_hash": th["code_hash"], "thesis": th, "excess_pct": str(r.excess_pct),
                      "realized_return_pct": None if r.realized_return_pct is None else str(r.realized_return_pct),
                      "label": "hit" if r.excess_pct > 0 else "miss"})
    meta = {"mode": "record", "predictor_id": predictor.id, "version": predictor.version,
            "params_hash": predictor.params_hash(params), "code_hash": predictor.code_hash,
            "window": [start.isoformat(), end.isoformat()], "weaknesses": list(WEAKNESSES)}
    return ReplayResult(meta, preds, counts, summarize(preds))
