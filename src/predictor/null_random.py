"""null_random: the base rate. Fires on a seeded random subset of the same records, same plan parameters as rule_v0.
Seeded and stateless: the draw for (seed, symbol, date) is a hash, so reruns and any iteration order agree.
`p` is compared as a Decimal against an exact integer ratio: no float anywhere."""
import hashlib
from decimal import Decimal

from . import plan

REQUIRED = ("seed", "p") + plan.PLAN_KEYS


def _fires(seed, symbol, as_of, p) -> bool:
    h = hashlib.sha256(f"{seed}|{symbol}|{as_of.isoformat()}".encode()).digest()
    return Decimal(int.from_bytes(h[:8], "big")) < Decimal(str(p)) * (1 << 64)


def predict(bundle: dict, params: dict) -> list[dict]:
    plan.need(params, REQUIRED)
    if not bundle["bars"] or not _fires(params["seed"], bundle["symbol"], bundle["as_of"], params["p"]):
        return []
    return [plan.thesis(bundle, params)]
