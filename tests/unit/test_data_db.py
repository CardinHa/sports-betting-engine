from datetime import datetime, timezone

from sbx.data.db import get_engine, migrate, session_scope
from sbx.data.schema import Game, Odds, Team


def test_migrate_creates_tables():
    eng = get_engine()
    migrate(eng)
    with session_scope() as s:
        s.add(Team(code="NYY", league="MLB", name="New York Yankees"))
        s.add(Team(code="BOS", league="MLB", name="Boston Red Sox"))
        s.flush()
        g = Game(
            sport="MLB",
            home_team="NYY",
            away_team="BOS",
            start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc),
            status="scheduled",
            source="mock",
        )
        s.add(g)
        s.flush()
        o = Odds(
            game_id=g.id,
            market="moneyline",
            side="home",
            price_american=-140,
            book="mock",
            captured_at_utc=datetime.now(tz=timezone.utc),
        )
        s.add(o)
    with session_scope() as s:
        assert s.query(Game).count() == 1
        assert s.query(Odds).count() == 1
