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


@pytest.mark.integration
@freeze_time("2026-04-17 12:00:00")
def test_evaluation_run_persists_parlay_metrics(tmp_path, monkeypatch):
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

    build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))

    with session_scope() as s:
        run = s.query(EvaluationRun).order_by(EvaluationRun.id.desc()).first()
        assert run is not None
        mj = run.metrics_json
        assert "parlay_roi_flat" in mj
        assert "parlay_roi_tiered" in mj
        assert "parlay_calibration" in mj
        assert mj["parlay_roi_flat"]["total_staked"] > 0
        # Calibration — list of bins, each with the four standard keys
        cal = mj["parlay_calibration"]
        assert len(cal) == 10
        first_populated = next((b for b in cal if b["count"] > 0), None)
        assert first_populated is not None
        assert set(first_populated.keys()) == {"bin_lower", "bin_upper", "mean_predicted", "mean_observed", "count"}
