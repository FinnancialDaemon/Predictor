"""Small number helpers. Money and percentages are `Decimal`, rounded half-even to 6 places, written as strings (never float)."""
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation

Q6 = Decimal("0.000001")


def q6(x: Decimal | None) -> str | None:
    """`x` rounded half-even to 6 places as a string; negative zero is written as zero."""
    if x is None:
        return None
    v = x.quantize(Q6, rounding=ROUND_HALF_EVEN)
    return str(abs(v) if v == 0 else v)


def dec(x) -> Decimal | None:
    """A Decimal from a JSON number, a Decimal or a numeric string; None stays None; anything else raises ValueError."""
    if x is None or isinstance(x, Decimal):
        return x
    if isinstance(x, bool) or not isinstance(x, (int, str)):
        raise ValueError("not a number")
    try:
        v = Decimal(x)
    except InvalidOperation:
        raise ValueError("not a number") from None
    if not v.is_finite():
        raise ValueError("not a finite number")
    return v
