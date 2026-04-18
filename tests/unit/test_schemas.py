from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from sbx.schemas import GameDTO, OddsQuoteDTO, WeatherDTO


def test_game_dto_valid():
    g = GameDTO(
        sport="MLB",
        ext_id="MLB-X",
        home_team="NYY",
        away_team="BOS",
        start_time_utc=datetime(2026, 4, 17, 23, tzinfo=timezone.utc),
        source="mock",
    )
    assert g.home_team == "NYY"


def test_game_dto_rejects_naive_datetime():
    with pytest.raises(ValidationError):
        GameDTO(
            sport="MLB", ext_id=None, home_team="NYY", away_team="BOS",
            start_time_utc=datetime(2026, 4, 17, 23),
            source="mock",
        )


def test_odds_quote_dto():
    q = OddsQuoteDTO(
        market="moneyline", side="home", price_american=-140, book="mock",
        captured_at_utc=datetime.now(tz=timezone.utc),
    )
    assert q.price_american == -140
    assert q.line is None


def test_weather_dto_optionals_ok():
    w = WeatherDTO(source="mock", captured_at_utc=datetime.now(tz=timezone.utc))
    assert w.temperature_f is None


def test_game_result_dto():
    from sbx.schemas import GameResultDTO
    r = GameResultDTO(ext_id="TEST-1", home_score=5, away_score=3, status="final", source="mock")
    assert r.home_score == 5
    assert r.status == "final"
