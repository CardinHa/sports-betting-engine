from datetime import datetime, timezone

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
