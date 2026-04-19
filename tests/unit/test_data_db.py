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


def test_migrate_creates_evaluation_tables():
    from sbx.data.db import get_engine, migrate
    migrate()
    engine = get_engine()
    from sqlalchemy import inspect
    insp = inspect(engine)
    tables = insp.get_table_names()
    assert "evaluation_runs" in tables
    assert "calibration_points" in tables
    assert "parlays" in tables
    assert "parlay_legs" in tables
    # Check grading columns on recommendations
    cols = {c["name"] for c in insp.get_columns("recommendations")}
    assert "result" in cols
    assert "realized_units" in cols
    assert "graded_at_utc" in cols


def test_migrate_adds_missing_columns_to_existing_table(tmp_path, monkeypatch):
    """migrate() must ALTER existing tables when schema gains new columns."""
    from sqlalchemy import create_engine, inspect, text

    db_file = tmp_path / "old.db"
    eng = create_engine(f"sqlite:///{db_file}", future=True)
    with eng.begin() as conn:
        conn.execute(text(
            "CREATE TABLE recommendations ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "game_id INTEGER NOT NULL,"
            "sport VARCHAR(8) NOT NULL,"
            "market VARCHAR(16) NOT NULL,"
            "side VARCHAR(16) NOT NULL,"
            "price_american INTEGER NOT NULL,"
            "model_prob FLOAT NOT NULL,"
            "market_prob FLOAT NOT NULL,"
            "edge FLOAT NOT NULL,"
            "ev FLOAT NOT NULL,"
            "kelly_fraction FLOAT NOT NULL,"
            "suggested_units FLOAT NOT NULL,"
            "suggested_stake FLOAT NOT NULL,"
            "confidence FLOAT NOT NULL,"
            "tier VARCHAR(16) NOT NULL,"
            "risk_score FLOAT NOT NULL,"
            "status VARCHAR(16) NOT NULL,"
            "model_version VARCHAR(32) NOT NULL,"
            "created_at_utc DATETIME NOT NULL"
            ")"
        ))

    from sbx.data.db import migrate
    migrate(eng)

    cols = {c["name"] for c in inspect(eng).get_columns("recommendations")}
    assert {"result", "realized_units", "graded_at_utc", "rationale_json", "line"}.issubset(cols)
