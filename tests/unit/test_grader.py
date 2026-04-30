from datetime import date, datetime, timedelta, timezone

from sbx.data.db import migrate, session_scope
from sbx.data.repo import upsert_actual_result, upsert_game, upsert_team
from sbx.data.schema import Recommendation
from sbx.evaluation.grader import grade_recommendations


def _today_utc() -> date:
    return datetime.now(tz=timezone.utc).date()


def _setup_graded_scenario():
    migrate()
    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        g = upsert_game(s, sport="MLB", ext_id="GRADE-1", home_team="NYY", away_team="BOS",
                        start_time_utc=now, source="mock")
        s.add(Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=-140, model_prob=0.60, market_prob=0.55,
            edge=0.05, ev=0.05, kelly_fraction=0.10,
            suggested_units=1.5, suggested_stake=15.0,
            confidence=70, tier="High", risk_score=0.3,
            status="proposed", model_version="v1",
            rationale_json={}, created_at_utc=now,
        ))
        s.add(Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=-140, model_prob=0.60, market_prob=0.55,
            edge=0.05, ev=0.05, kelly_fraction=0.10,
            suggested_units=0.0, suggested_stake=0.0,
            confidence=30, tier="Pass", risk_score=0.8,
            status="rejected", model_version="v1",
            rationale_json={}, created_at_utc=now,
        ))
        upsert_actual_result(s, game_id=g.id, home_score=5, away_score=3,
                             status="final", settled_at_utc=now, source="mock")


def test_grade_proposed_becomes_settled():
    _setup_graded_scenario()
    today = _today_utc()
    result = grade_recommendations(today, today + timedelta(days=1))
    assert result.total >= 1
    assert result.hits >= 1
    with session_scope() as s:
        settled = s.query(Recommendation).filter(Recommendation.status == "settled").all()
        assert len(settled) >= 1
        for r in settled:
            assert r.result == "hit"
            # 1.5u at -140 (decimal ≈ 1.7143) → profit ≈ 1.5 * 0.7143 ≈ 1.0714u
            assert r.realized_units == round(1.5 * (1.0 + 100.0/140.0 - 1.0), 4)
            assert r.graded_at_utc is not None


def test_grade_rejected_stays_rejected():
    _setup_graded_scenario()
    today = _today_utc()
    grade_recommendations(today, today + timedelta(days=1))
    with session_scope() as s:
        rejected = s.query(Recommendation).filter(Recommendation.status == "rejected").all()
        for r in rejected:
            assert r.result == "hit"
            assert r.realized_units == 0.0


def test_grade_idempotent():
    _setup_graded_scenario()
    today = _today_utc()
    r1 = grade_recommendations(today, today + timedelta(days=1))
    r2 = grade_recommendations(today, today + timedelta(days=1))
    assert r2.total == 0
