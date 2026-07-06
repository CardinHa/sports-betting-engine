from datetime import date

import pytest
from freezegun import freeze_time

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Parlay, Recommendation
from sbx.evaluation.grader import grade_recommendations
from sbx.evaluation.parlay_grader import grade_parlays
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_evaluation_text


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
def test_parlay_grading_full_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'e2e2c.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    monkeypatch.setenv("SBX_PARLAY_MAX_MODEL_MARKET_GAP", "1.0")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    build_parlays_for_date(d)
    ingest_results_mlb(d)
    grade_recommendations(d, d)
    gr = grade_parlays(d, d)
    assert gr.total > 0

    with session_scope() as s:
        total = s.query(Parlay).count()
        settled = s.query(Parlay).filter(Parlay.status == "settled").count()
        # Every graded parlay has realized_units set
        graded = s.query(Parlay).filter(Parlay.result.isnot(None)).all()
        for p in graded:
            assert p.realized_units is not None
            assert p.realized_payout is not None
            assert p.graded_at_utc is not None
            # Sanity check math against leg results
            leg_recs = [s.get(Recommendation, leg.recommendation_id) for leg in p.legs]
            outcomes = [r.result for r in leg_recs]
            if "miss" in outcomes:
                assert p.result == "miss"
                assert p.realized_units == -p.suggested_units
            elif all(o == "hit" for o in outcomes):
                assert p.result == "hit"
                assert p.realized_units == round(
                    p.suggested_units * (p.payout_decimal - 1.0), 4
                )

    assert settled == total  # every parlay should be graded since results are in

    report = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))
    assert len(report.parlay_hit_rates) > 0

    text = format_evaluation_text(report)
    assert "PARLAY HIT RATE" in text
    assert "PARLAY PAYOUT" in text
