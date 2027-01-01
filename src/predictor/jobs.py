"""The two jobs, `predictor train` and `predictor score` (design.md S14, predictor.md section 4).

Hard rules, tested: both refuse while an owner setting they need is unset (`SettingMissing` names it, nothing is read or written)
and while the usable record is below `min_sample_size` (`BelowMinimum`; never a number invented here). Every model and every
score records its version, its training window and its sample size. A score is advisory only: nothing here writes to, filters
or reorders any other component, and the clients are GET-only.

The model family is the baseline `base_rate` (the share of closed, filled outcomes whose excess return over the benchmark was
above zero): predictor.md section 8 leaves the feature set and model family to the owner, so no learned model is built.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from . import settings
from .errors import BelowMinimum, NoModel, TrainError
from .holdout import Seal
from .model import q6
from .records import build_records
from .walkforward import make_windows, open_windows

MODEL_KIND = "base_rate"


def _min_sample(have: dict) -> int:
    return int(have["min_sample_size"])


def _seal(have: dict) -> Seal:
    start, end = date.fromisoformat(have["holdout.start"]), date.fromisoformat(have["holdout.end"])
    if start > end:
        raise TrainError("holdout.start is after holdout.end")
    return Seal(start, end)


def hit(record) -> bool:
    return record.excess_pct > 0


def model_version(trained_from: date, trained_through: date, n: int, hits: int) -> str:
    key = json.dumps([MODEL_KIND, trained_from.isoformat(), trained_through.isoformat(), n, hits], separators=(",", ":"))
    return f"{MODEL_KIND}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def evaluate_walkforward(records: list, start: date, end: date, *, min_sample: int, train_months: int, test_months: int,
                         step_months: int, seal: Seal) -> dict:
    """For each window the base rate of the train window predicts the hit rate of the next window (out of sample). Every
    window shows n_train and n_test; a figure whose sample is below `min_sample` is withheld."""
    wins = open_windows(make_windows(start, end, train_months, test_months,
                                     step_months), seal)
    out, oos_n, err_sum = [], 0, Decimal(0)
    for w in wins:
        tr = [r for r in records if w.train_start <= r.anchor <= w.train_end and r.outcome_as_of is not None and r.outcome_as_of <= w.train_end]
        te = [r for r in records if w.test_start <= r.anchor <= w.test_end]
        low = len(tr) < min_sample or len(te) < min_sample
        row = {"idx": w.idx, "train_start": w.train_start.isoformat(), "train_end": w.train_end.isoformat(),
               "test_start": w.test_start.isoformat(), "test_end": w.test_end.isoformat(), "n_train": len(tr), "n_test": len(te),
               "suppressed": low, "predicted_hit_rate": None, "realized_hit_rate": None, "abs_error": None}
        if not low:
            pred, real = Decimal(sum(map(hit, tr))) / len(tr), Decimal(sum(map(hit, te))) / len(te)
            row.update(predicted_hit_rate=q6(pred), realized_hit_rate=q6(real), abs_error=q6(abs(pred - real)))
            oos_n += len(te)
            err_sum += abs(pred - real) * len(te)
        out.append(row)
    pooled_ok = oos_n >= min_sample and oos_n > 0
    return {"windows": out, "n_oos": oos_n, "suppressed": not pooled_ok,
            "weighted_abs_error": q6(err_sum / oos_n) if pooled_ok else None, "min_sample_size": min_sample,
            "window_months": [train_months, test_months, step_months], "holdout": [seal.start.isoformat(), seal.end.isoformat()]}


@dataclass
class TrainResult:
    version: str
    sample_size: int
    trained_from: date
    trained_through: date
    created: bool
    counts: dict


def train(store, hub, screener, clock) -> TrainResult:
    have = settings.require(store.get_settings(), settings.REQUIRED_FOR_TRAIN)
    min_sample, seal = _min_sample(have), _seal(have)
    built = build_records(hub, screener, seal=seal)
    records = built.records
    if len(records) < min_sample:
        raise BelowMinimum(len(records), min_sample)
    hits = sum(map(hit, records))
    frm, thr = records[0].anchor, records[-1].anchor
    ev = evaluate_walkforward(records, frm, thr, min_sample=min_sample,
                              train_months=int(have["evaluation.train_months"]), test_months=int(have["evaluation.test_months"]),
                              step_months=int(have["evaluation.step_months"]), seal=seal)
    if not ev["windows"]:
        raise TrainError("no walk-forward window fits the record span; nothing was stored")
    version = model_version(frm, thr, len(records), hits)
    now = clock.now()
    created = store.add_model({"version": version, "kind": MODEL_KIND, "trained_from": frm, "trained_through": thr,
                               "sample_size": len(records), "created_at": now,
                               "params": {"hit_rate": q6(Decimal(hits) / len(records)), "hits": hits, "n": len(records)}})
    if created:
        store.add_evaluation({"model_version": version, "kind": "walkforward", "summary": {**ev, "counts": built.counts}, "created_at": now})
    return TrainResult(version, len(records), frm, thr, created, built.counts)


@dataclass
class ScoreResult:
    version: str
    scored: int
    already: int


def score(store, hub, clock) -> ScoreResult:
    have = settings.require(store.get_settings(), settings.REQUIRED_FOR_SCORE)
    min_sample = _min_sample(have)
    m = store.latest_model()
    if m is None:
        raise NoModel("no model has been trained; run `predictor train` first")
    if m["sample_size"] < min_sample:
        raise BelowMinimum(m["sample_size"], min_sample)
    done = store.scored_ids(m["version"])
    value = Decimal(m["params"]["hit_rate"])
    scored = already = 0
    for t in hub.theses():
        if not t.get("published"):
            continue
        if t["thesis_id"] in done:
            already += 1
            continue
        ok = store.add_score({"thesis_id": t["thesis_id"], "model_version": m["version"], "score": value, "status": "ok",
                              "trained_from": m["trained_from"], "trained_through": m["trained_through"],
                              "sample_size": m["sample_size"], "scored_at": clock.now()})
        scored += ok
        already += not ok
    return ScoreResult(m["version"], scored, already)
