from datetime import date

import pytest
from freezegun import freeze_time

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import EvaluationRun
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_evaluation_text


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
def test_parlay_calibration_roi_full_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'e2e2d.db'}")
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

    # Report fields populated
    assert len(report.parlay_calibration) == 10
    assert sum(b.count for b in report.parlay_calibration) > 0
    assert report.parlay_roi_flat.total_staked > 0
    assert report.parlay_roi_tiered.total_staked > 0

    # Persisted to metrics_json
    with session_scope() as s:
        run = s.query(EvaluationRun).order_by(EvaluationRun.id.desc()).first()
        assert run.metrics_json["parlay_roi_flat"]["total_staked"] > 0
        assert len(run.metrics_json["parlay_calibration"]) == 10

    # Rendered in text
    text = format_evaluation_text(report)
    assert "PARLAY ROI" in text
    assert "PARLAY RELIABILITY" in text
    assert "PARLAY HIT RATE" in text
