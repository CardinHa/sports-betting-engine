import pytest
from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import Game, Odds, Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_day_summary


@pytest.mark.integration
def test_full_pipeline_mock_no_keys():
    """End-to-end: ingest -> recommend -> format, using only mocks, zero API keys."""
    migrate()
    register_default_providers()
    d = date(2026, 4, 17)

    ir = ingest_mlb_day(d)
    assert ir.games_stored >= 3
    assert ir.odds_stored >= 6

    rr = recommend_mlb_day(d)
    assert rr.total_evaluated >= 3

    with session_scope() as s:
        games = s.query(Game).count()
        odds = s.query(Odds).count()
        recs = s.query(Recommendation).all()
        assert games >= 3
        assert odds >= 6
        assert len(recs) >= 1

        for r in recs:
            assert r.sport == "MLB"
            assert r.market in ("moneyline", "runline", "total")
            assert r.tier in ("Very High", "High", "Moderate", "Low", "Pass")
            assert r.suggested_units >= 0
            assert 0 < r.model_prob < 1
            assert r.confidence > 0
            assert r.model_version.startswith("wave1")

        game_map = {g.id: g for g in s.query(Game).all()}
        rec_dicts = []
        for r in recs:
            g = game_map.get(r.game_id)
            rec_dicts.append({
                "game": f"{g.home_team} vs {g.away_team}" if g else "?",
                "market": r.market,
                "side": r.side,
                "price_american": r.price_american,
                "model_prob": r.model_prob,
                "market_prob": r.market_prob,
                "edge": r.edge,
                "ev": r.ev,
                "confidence": r.confidence,
                "tier": r.tier,
                "suggested_units": r.suggested_units,
                "suggested_stake": r.suggested_stake,
                "risk_score": r.risk_score,
                "status": r.status,
                "rationale": r.rationale_json or {},
                "hit_rate": (r.rationale_json or {}).get("hit_rate"),
            })
    report = format_day_summary(rec_dicts)
    assert "DAILY SUMMARY" in report or "No recommendations" not in report
    assert len(report) > 50
