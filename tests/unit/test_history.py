from datetime import datetime, timedelta, timezone

from sbx.data.db import migrate, session_scope
from sbx.data.repo import upsert_game, upsert_team
from sbx.data.schema import ActualResult, Recommendation
from sbx.history import hit_rate_for_market


def test_hit_rate_basic():
    migrate()
    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        for i in range(10):
            g = upsert_game(
                s, sport="MLB", ext_id=f"HR-{i}",
                home_team="NYY", away_team="BOS",
                start_time_utc=now, source="mock",
            )
            s.add(Recommendation(
                game_id=g.id, sport="MLB", market="moneyline", side="home",
                price_american=-140, model_prob=0.60, market_prob=0.55,
                edge=0.05, ev=0.05, kelly_fraction=0.10,
                suggested_units=1.0, suggested_stake=10.0,
                confidence=70, tier="High", risk_score=0.3,
                status="settled", result="hit" if i < 7 else "miss",
                model_version="v1", rationale_json={}, created_at_utc=now,
            ))
            s.add(ActualResult(
                game_id=g.id, home_score=5 if i < 7 else 2,
                away_score=3 if i < 7 else 5,
                status="final", settled_at_utc=now, source="mock",
            ))
    rate = hit_rate_for_market("moneyline", "home")
    assert rate.total == 10
    assert rate.hits == 7
    # Bayesian shrinkage with k=10 pseudo-count: (7 + 5) / (10 + 10) = 0.60
    expected_shrunk = (7 + 10 * 0.5) / (10 + 10)
    assert abs(rate.rate - expected_shrunk) < 1e-9


def test_hit_rate_last_n_orders_by_graded_at_desc():
    """`last_n` must mean "last N *graded*" (ORDER BY graded_at_utc DESC),
    not an arbitrary DB-order slice."""
    migrate()
    now = datetime.now(tz=timezone.utc)
    # Oldest-graded row is a miss; the three most-recently-graded are hits.
    results = ["miss", "hit", "hit", "hit"]
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        for i, result in enumerate(results):
            g = upsert_game(
                s, sport="MLB", ext_id=f"HRN-{i}",
                home_team="NYY", away_team="BOS",
                start_time_utc=now, source="mock",
            )
            s.add(Recommendation(
                game_id=g.id, sport="MLB", market="moneyline", side="home",
                price_american=-140, model_prob=0.60, market_prob=0.55,
                edge=0.05, ev=0.05, kelly_fraction=0.10,
                suggested_units=1.0, suggested_stake=10.0,
                confidence=70, tier="High", risk_score=0.3,
                status="settled", result=result,
                model_version="v1", rationale_json={}, created_at_utc=now,
                graded_at_utc=now - timedelta(days=(len(results) - i)),
            ))
    rate = hit_rate_for_market("moneyline", "home", last_n=3)
    assert rate.total == 3
    assert rate.hits == 3


def test_hit_rate_accepts_caller_session():
    """Passing an existing session must reuse it rather than opening a new one."""
    migrate()
    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        g = upsert_game(
            s, sport="MLB", ext_id="HR-SESSION",
            home_team="NYY", away_team="BOS",
            start_time_utc=now, source="mock",
        )
        s.add(Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=-140, model_prob=0.60, market_prob=0.55,
            edge=0.05, ev=0.05, kelly_fraction=0.10,
            suggested_units=1.0, suggested_stake=10.0,
            confidence=70, tier="High", risk_score=0.3,
            status="settled", result="hit",
            model_version="v1", rationale_json={}, created_at_utc=now,
            graded_at_utc=now,
        ))
        s.flush()
        rate = hit_rate_for_market("moneyline", "home", session=s)
        assert rate.total == 1
        assert rate.hits == 1
