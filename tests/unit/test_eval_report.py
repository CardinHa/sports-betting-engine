from datetime import date, timedelta

from freezegun import freeze_time

from sbx.data.db import migrate, session_scope
from sbx.data.schema import EvaluationRun, CalibrationPoint
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


def _today():
    """Use a recent date that the mock schedule provider will accept."""
    return date(2026, 4, 17)


@freeze_time("2026-04-17 12:00:00")
def test_build_evaluation_report_end_to_end():
    migrate()
    register_default_providers()
    d = _today()
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    ingest_results_mlb(d)

    # Use a wide date range to capture games regardless of timezone
    report = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))

    assert report.grade_result.total >= 1
    assert 0.0 <= report.brier <= 1.0
    assert len(report.hit_rates) >= 1
    assert report.roi_flat.total_staked > 0
    assert len(report.calibration) >= 1

    with session_scope() as s:
        runs = s.query(EvaluationRun).all()
        assert len(runs) == 1
        assert runs[0].brier_score is not None
        pts = s.query(CalibrationPoint).all()
        assert len(pts) == 10


@freeze_time("2026-04-17 12:00:00")
def test_grade_result_reflects_full_history_on_rerun():
    """Re-running evaluation should report all graded recs in the date range,
    not just the ones newly graded by this call (which would be 0 on rerun)."""
    migrate()
    register_default_providers()
    d = _today()
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    ingest_results_mlb(d)

    first = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))
    assert first.grade_result.total >= 1
    expected_total = first.grade_result.total
    expected_hits = first.grade_result.hits
    expected_misses = first.grade_result.misses

    second = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))
    assert second.grade_result.total == expected_total
    assert second.grade_result.hits == expected_hits
    assert second.grade_result.misses == expected_misses
