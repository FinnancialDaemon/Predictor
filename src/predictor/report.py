"""Figures are shown only with their sample size, and suppressed below the owner's `min_sample_size` (design.md S14 rules).
Pure: no database, no network, no clock; every politics value is an argument."""
from decimal import Decimal

Z_DEFAULT = Decimal("1.959964")           # two-sided 95% normal quantile: a constant of the Wilson formula, not a threshold


def wilson(hits: int, n: int, z: Decimal = Z_DEFAULT):
    p = Decimal(hits) / n
    z2 = z * z
    d = 1 + z2 / n
    c = (p + z2 / (2 * n)) / d
    m = z * (p * (1 - p) / n + z2 / (4 * n * n)).sqrt() / d
    return max(Decimal(0), c - m), min(Decimal(1), c + m)


def suppress(summary: dict, min_sample: int) -> dict:
    """A summary with its rates removed when its sample is below `min_sample`; the counts always stay."""
    out = {**summary, "min_sample_size": min_sample, "suppressed": False}
    if summary["n_predictions"] < min_sample:
        out.update({"hit_rate": None, "mean_excess_pct": None, "suppressed": True})
    return out
