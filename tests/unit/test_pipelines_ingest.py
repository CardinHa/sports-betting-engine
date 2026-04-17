from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import Game, Odds, Team
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.providers.base import register_default_providers


def test_ingest_mlb_day_stores_games_and_odds():
    migrate()
    register_default_providers()
    result = ingest_mlb_day(date(2026, 4, 17))
    assert result.games_stored >= 1
    assert result.odds_stored >= 1
    with session_scope() as s:
        assert s.query(Game).count() == result.games_stored
        assert s.query(Odds).count() == result.odds_stored
        assert s.query(Team).count() >= 2


def test_ingest_mlb_day_idempotent():
    migrate()
    register_default_providers()
    r1 = ingest_mlb_day(date(2026, 4, 17))
    r2 = ingest_mlb_day(date(2026, 4, 17))
    assert r2.games_stored == r1.games_stored
