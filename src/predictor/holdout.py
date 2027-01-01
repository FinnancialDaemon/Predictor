"""The sealed holdout window. Its dates are the owner's politics (settings `holdout.start`, `holdout.end`); this is mechanism.
No code path opens the window: the Predictor has no `holdout open` command (it is not in the Blueprint), so the seal stays closed."""
from dataclasses import dataclass
from datetime import date


class HoldoutSealed(Exception):
    """A read touches the sealed holdout window."""


@dataclass(frozen=True)
class Seal:
    start: date
    end: date
    opened: bool = False

    @property
    def closed(self) -> bool:
        return not self.opened

    def holds(self, t: date) -> bool:
        """True when the day `t` is inside the sealed window (both ends
        included). Days after `end` are open again."""
        return self.closed and self.start <= t <= self.end

    def overlaps(self, a: date, b: date) -> bool:
        """True when any day of the range a..b is inside the window."""
        return self.closed and a <= self.end and b >= self.start

    def check(self, t: date, what: str = "query") -> None:
        if self.holds(t):
            raise HoldoutSealed(
                f"{what} reaches {t}, inside the sealed holdout "
                f"{self.start}..{self.end}")

    def check_range(self, a: date, b: date, what: str = "query") -> None:
        if self.overlaps(a, b):
            raise HoldoutSealed(
                f"{what} {a}..{b} touches the sealed holdout "
                f"{self.start}..{self.end}")
