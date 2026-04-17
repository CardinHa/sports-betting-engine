from datetime import date, datetime, timezone

from sbx.features.mlb_pitching import pitching_features
from sbx.features.mlb_lineup import lineup_features
from sbx.features.mlb_context import context_features
from sbx.features.mlb_market import market_features
from sbx.schemas import GameDTO, OddsQuoteDTO, PlayerStatDTO, WeatherDTO


def _make_players(team: str) -> list[PlayerStatDTO]:
    now = datetime(2026, 4, 17, tzinfo=timezone.utc)
    out = []
    for i in range(9):
        out.append(PlayerStatDTO(
            name=f"{team}-B{i}", team_code=team, position="B",
            stat_date=now, source="mock",
            stats={"woba_30d": 0.320 + i * 0.005, "iso_30d": 0.150, "k_pct_30d": 0.22},
        ))
    out.append(PlayerStatDTO(
        name=f"{team}-SP", team_code=team, position="SP",
        stat_date=now, source="mock",
        stats={"era_30d": 3.50, "fip_30d": 3.60, "k_per_9_30d": 9.0, "bb_per_9_30d": 2.5, "ip_per_start": 5.5},
    ))
    out.append(PlayerStatDTO(
        name=f"{team}-Bullpen", team_code=team, position="RP",
        stat_date=now, source="mock",
        stats={"bullpen_era_30d": 3.80, "bullpen_fip_30d": 3.90},
    ))
    return out


def test_pitching_features_keys():
    feats = pitching_features(_make_players("NYY"), prefix="home_")
    assert "home_sp_era" in feats
    assert "home_sp_fip" in feats
    assert "home_bp_era" in feats


def test_lineup_features_keys():
    feats = lineup_features(_make_players("NYY"), prefix="home_")
    assert "home_lineup_woba" in feats
    assert "home_lineup_iso" in feats


def test_context_features_keys():
    game = GameDTO(
        sport="MLB", ext_id="X", home_team="NYY", away_team="BOS",
        start_time_utc=datetime(2026, 4, 17, 23, tzinfo=timezone.utc),
        venue="Yankee Stadium", source="mock",
    )
    weather = WeatherDTO(
        temperature_f=72, wind_mph=8, wind_dir_deg=180,
        precip_prob=0.05, humidity=55, source="mock",
        captured_at_utc=datetime.now(tz=timezone.utc),
    )
    feats = context_features(game, weather)
    assert "temp_f" in feats
    assert "wind_mph" in feats


def test_market_features_keys():
    now = datetime.now(tz=timezone.utc)
    odds = [
        OddsQuoteDTO(market="moneyline", side="home", price_american=-140, book="mock", captured_at_utc=now),
        OddsQuoteDTO(market="moneyline", side="away", price_american=+120, book="mock", captured_at_utc=now),
    ]
    feats = market_features(odds)
    assert "ml_home_implied" in feats
    assert "ml_away_implied" in feats
    assert "ml_vig" in feats
