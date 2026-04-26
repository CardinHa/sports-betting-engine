from datetime import date, datetime, timezone

from sbx.features.pipeline import build_features
from sbx.providers.base import register_default_providers
from sbx.schemas import GameDTO, OddsQuoteDTO


def test_build_features_returns_complete_dict():
    register_default_providers()
    game = GameDTO(
        sport="MLB", ext_id="MOCK-2026-04-17-NYY-BOS",
        home_team="NYY", away_team="BOS",
        start_time_utc=datetime(2026, 4, 17, 23, tzinfo=timezone.utc),
        venue="Yankee Stadium", source="mock",
    )
    now = datetime.now(tz=timezone.utc)
    odds_map = {
        "MOCK-2026-04-17-NYY-BOS": [
            OddsQuoteDTO(market="moneyline", side="home", price_american=-140, book="mock", captured_at_utc=now),
            OddsQuoteDTO(market="moneyline", side="away", price_american=+120, book="mock", captured_at_utc=now),
        ]
    }
    feats = build_features(game, odds_map, as_of=date(2026, 4, 17))
    assert "home_sp_era" in feats.features
    assert "away_sp_era" in feats.features
    assert "home_lineup_woba" in feats.features
    assert "ml_home_implied" in feats.features
    assert "temp_f" in feats.features
    assert feats.game_id == 0
