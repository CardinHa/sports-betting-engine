from __future__ import annotations

from datetime import date, datetime, timezone

from sbx.features.mlb_context import context_features
from sbx.features.mlb_lineup import lineup_features
from sbx.features.mlb_market import market_features
from sbx.features.mlb_pitching import pitching_features
from sbx.providers.base import PlayerStatsProvider, WeatherProvider, provider_registry
from sbx.schemas import FeatureSetDTO, GameDTO, OddsQuoteDTO


def build_features(
    game: GameDTO,
    odds_map: dict[str, list[OddsQuoteDTO]],
    as_of: date | None = None,
    game_db_id: int = 0,
) -> FeatureSetDTO:
    as_of = as_of or game.start_time_utc.date()

    weather_prov = provider_registry.get("weather", game.sport)
    assert isinstance(weather_prov, WeatherProvider)
    weather = weather_prov.fetch_weather(game)

    player_prov = provider_registry.get("players", game.sport)
    assert isinstance(player_prov, PlayerStatsProvider)
    home_players = player_prov.fetch_recent(game.home_team, as_of)
    away_players = player_prov.fetch_recent(game.away_team, as_of)

    odds = odds_map.get(game.ext_id or "", [])

    feats: dict[str, float] = {}
    feats.update(pitching_features(home_players, prefix="home_"))
    feats.update(pitching_features(away_players, prefix="away_"))
    feats.update(lineup_features(home_players, prefix="home_"))
    feats.update(lineup_features(away_players, prefix="away_"))
    feats.update(context_features(game, weather))
    feats.update(market_features(odds))

    return FeatureSetDTO(
        game_id=game_db_id,
        sport=game.sport,
        features=feats,
        computed_at_utc=datetime.now(tz=timezone.utc),
    )
