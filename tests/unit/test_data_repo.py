from datetime import datetime, timedelta, timezone

from sbx.data.db import migrate, session_scope
from sbx.data.repo import (
    get_game_by_ext_id,
    list_games_for_date,
    upsert_game,
    upsert_odds,
    upsert_team,
)


def test_upsert_team_idempotent():
    migrate()
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
    with session_scope() as s:
        from sbx.data.schema import Team
        assert s.query(Team).filter_by(code="NYY").count() == 1


def test_upsert_game_and_lookup():
    migrate()
    start = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        upsert_game(
            s,
            sport="MLB",
            ext_id="MLB-2026-001",
            home_team="NYY",
            away_team="BOS",
            start_time_utc=start,
            source="mock",
        )
    with session_scope() as s:
        g = get_game_by_ext_id(s, "MLB-2026-001")
        assert g is not None
        assert g.home_team == "NYY"
        games = list_games_for_date(s, start.date())
        assert len(games) == 1


def test_upsert_odds_appends_history():
    migrate()
    start = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        g = upsert_game(
            s, sport="MLB", ext_id="MLB-2026-001", home_team="NYY", away_team="BOS",
            start_time_utc=start, source="mock",
        )
        upsert_odds(s, game_id=g.id, market="moneyline", side="home",
                    price_american=-140, book="mock",
                    captured_at_utc=start - timedelta(hours=3))
        upsert_odds(s, game_id=g.id, market="moneyline", side="home",
                    price_american=-135, book="mock",
                    captured_at_utc=start - timedelta(hours=1))
    with session_scope() as s:
        from sbx.data.schema import Odds
        assert s.query(Odds).count() == 2
