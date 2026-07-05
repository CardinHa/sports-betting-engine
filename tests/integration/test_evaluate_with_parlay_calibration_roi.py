from datetime import date

import pytest
from freezegun import freeze_time

from sbx.data.db import migrate, reset_engine_for_tests
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
def test_report_includes_parlay_calibration_and_roi(tmp_path, monkeypatch):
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

    # Calibration — should be 10 bins, at least one with count > 0
    assert len(report.parlay_calibration) == 10
    assert sum(b.count for b in report.parlay_calibration) > 0

    # ROI — both flavors populated
    assert report.parlay_roi_flat.total_staked > 0
    assert report.parlay_roi_tiered.total_staked > 0
