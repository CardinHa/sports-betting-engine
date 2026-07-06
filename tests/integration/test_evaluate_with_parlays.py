from datetime import date

import pytest
from freezegun import freeze_time

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Parlay
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
def test_evaluate_populates_parlay_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'ev.db'}")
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

    report = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))

    # Parlay metrics should be non-empty now that parlays are graded
    assert len(report.parlay_hit_rates) >= 1
    assert len(report.parlay_payouts) >= 1
    assert len(report.parlay_probs) >= 1

    with session_scope() as s:
        settled_parlays = s.query(Parlay).filter(Parlay.status == "settled").count()
        total_parlays = s.query(Parlay).count()
    assert total_parlays > 0
    assert settled_parlays > 0
