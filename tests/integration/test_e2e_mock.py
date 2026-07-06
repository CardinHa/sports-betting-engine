import pytest
from datetime import date

from freezegun import freeze_time

from sbx.data.db import migrate, session_scope
from sbx.data.schema import Game, Odds, Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import _MODEL_VERSION, recommend_mlb_day
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_day_summary


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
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
            # The real Wave 3 LightGBM artifact (mlb-lgbm-v3-20260511) ships
            # in the repo and is found by default, so this test exercises the
            # real-model path, not the wave1 synthetic fallback.
            assert r.model_version == _MODEL_VERSION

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


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
def test_full_evaluation_pipeline_mock():
    """End-to-end: ingest → recommend → results → evaluate, using only mocks."""
    migrate()
    register_default_providers()
    d = date(2026, 4, 17)

    from sbx.pipelines.results_mlb import ingest_results_mlb
    from sbx.evaluation.report import build_evaluation_report
    from sbx.reporting.formatter import format_evaluation_text

    ingest_mlb_day(d)
    recommend_mlb_day(d)
    ingest_results_mlb(d)

    report = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))
    assert report.grade_result.total >= 1
    assert 0.0 <= report.brier <= 1.0
    assert len(report.hit_rates) >= 1
    assert report.roi_flat.total_staked > 0

    text = format_evaluation_text(report)
    assert "EVALUATION REPORT" in text
    assert "Brier" in text
    assert len(text) > 100

    from sbx.data.schema import EvaluationRun, CalibrationPoint
    with session_scope() as s:
        runs = s.query(EvaluationRun).all()
        assert len(runs) >= 1
        pts = s.query(CalibrationPoint).all()
        assert len(pts) >= 1

        settled = s.query(Recommendation).filter(Recommendation.status == "settled").all()
        assert len(settled) >= 1
        for r in settled:
            assert r.result in ("hit", "miss", "push", "void")
            assert r.realized_units is not None
