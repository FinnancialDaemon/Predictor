"""The sealed holdout window. Its dates are the owner's politics (settings `holdout.start`, `holdout.end`); this is mechanism.
No code path opens the window: the Predictor has no `holdout open` command (it is not in the Blueprint), so the seal stays closed."""
from dataclasses import dataclass
from datetime import date, timedelta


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

    def last_open_day(self) -> date | None:
        """Last date readable while sealed (the day before the window), or None when opened."""
        return None if self.opened else self.start - timedelta(days=1)

    def check(self, t: date, what: str = "query") -> None:
        if self.closed and t >= self.start:
            raise HoldoutSealed(f"{what} reaches {t}, inside the sealed holdout {self.start}..{self.end}")
