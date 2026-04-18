from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from sbx.core.config import get_settings
from sbx.core.errors import ProviderError
from sbx.schemas import GameDTO, GameResultDTO, OddsQuoteDTO, PlayerStatDTO, WeatherDTO


@runtime_checkable
class ScheduleProvider(Protocol):
    def fetch_schedule(self, on_date: date) -> list[GameDTO]: ...


@runtime_checkable
class OddsProvider(Protocol):
    def fetch_odds(self, games: list[GameDTO]) -> dict[str, list[OddsQuoteDTO]]: ...


@runtime_checkable
class WeatherProvider(Protocol):
    def fetch_weather(self, game: GameDTO) -> WeatherDTO | None: ...


@runtime_checkable
class PlayerStatsProvider(Protocol):
    def fetch_recent(self, team_code: str, as_of: date) -> list[PlayerStatDTO]: ...


@runtime_checkable
class ResultsProvider(Protocol):
    def fetch_results(self, on_date: date) -> list["GameResultDTO"]: ...


class _Registry:
    def __init__(self) -> None:
        self._map: dict[tuple[str, str], object] = {}

    def register(self, kind: str, sport: str, provider: object) -> None:
        self._map[(kind, sport)] = provider

    def get(self, kind: str, sport: str) -> object:
        try:
            return self._map[(kind, sport)]
        except KeyError as e:
            raise ProviderError(f"no provider registered for kind={kind} sport={sport}") from e

    def clear(self) -> None:
        self._map.clear()


provider_registry = _Registry()


def register_default_providers() -> None:
    provider_registry.clear()
    s = get_settings()
    if s.use_mocks:
        from sbx.providers.mock.mock_odds import MockOddsProvider
        from sbx.providers.mock.mock_players import MockPlayerStatsProvider
        from sbx.providers.mock.mock_schedule import MockScheduleProvider
        from sbx.providers.mock.mock_weather import MockWeatherProvider
        from sbx.providers.mock.mock_results import MockResultsProvider
        provider_registry.register("schedule", "MLB", MockScheduleProvider())
        provider_registry.register("odds", "MLB", MockOddsProvider())
        provider_registry.register("weather", "MLB", MockWeatherProvider())
        provider_registry.register("players", "MLB", MockPlayerStatsProvider())
        provider_registry.register("results", "MLB", MockResultsProvider())
        return
    from sbx.providers.mock.mock_schedule import MockScheduleProvider
    from sbx.providers.mock.mock_odds import MockOddsProvider
    from sbx.providers.mock.mock_weather import MockWeatherProvider
    from sbx.providers.mock.mock_players import MockPlayerStatsProvider
    from sbx.providers.mock.mock_results import MockResultsProvider
    provider_registry.register("schedule", "MLB", MockScheduleProvider())
    provider_registry.register("odds", "MLB", MockOddsProvider())
    provider_registry.register("weather", "MLB", MockWeatherProvider())
    provider_registry.register("players", "MLB", MockPlayerStatsProvider())
    provider_registry.register("results", "MLB", MockResultsProvider())
