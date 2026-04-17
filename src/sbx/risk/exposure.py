from __future__ import annotations

from sbx.core.config import get_settings


class ExposureTracker:
    def __init__(self, max_daily: float | None = None, max_per_game: float | None = None) -> None:
        s = get_settings()
        self.max_daily = max_daily if max_daily is not None else s.max_daily_units
        self.max_per_game = max_per_game if max_per_game is not None else s.max_per_game_units
        self._daily_total: float = 0.0
        self._by_game: dict[str, float] = {}

    def can_add(self, units: float) -> bool:
        return self._daily_total + units <= self.max_daily

    def can_add_for_game(self, game_key: str, units: float) -> bool:
        existing = self._by_game.get(game_key, 0.0)
        return (existing + units) <= self.max_per_game and self.can_add(units)

    def add(self, game_key: str, units: float) -> None:
        self._daily_total += units
        self._by_game[game_key] = self._by_game.get(game_key, 0.0) + units

    @property
    def daily_total(self) -> float:
        return self._daily_total
