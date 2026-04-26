from datetime import date

from sbx.evaluation.grader import GradeResult
from sbx.evaluation.metrics import CalibrationBin, RoiResult
from sbx.evaluation.parlay_metrics import ParlayHitRateRow
from sbx.evaluation.report import EvaluationReport
from sbx.reporting.formatter import format_evaluation_text


def _report_with_parlay_roi_and_cal() -> EvaluationReport:
    cal = [
        CalibrationBin(bin_lower=0.0, bin_upper=0.1, mean_predicted=0.05, mean_observed=0.20, count=5),
        CalibrationBin(bin_lower=0.1, bin_upper=0.2, mean_predicted=0.0, mean_observed=0.0, count=0),
        CalibrationBin(bin_lower=0.9, bin_upper=1.0, mean_predicted=0.95, mean_observed=0.80, count=3),
    ]
    return EvaluationReport(
        date_from=date(2026, 4, 17),
        date_to=date(2026, 4, 17),
        grade_result=GradeResult(total=10, hits=5, misses=5, pushes=0, voids=0),
        brier=0.24,
        hit_rates=[],
        roi_flat=RoiResult(total_staked=10.0, total_returned=11.0, roi_pct=10.0),
        roi_tiered=RoiResult(total_staked=10.0, total_returned=10.5, roi_pct=5.0),
        calibration=[],
        parlay_hit_rates=[ParlayHitRateRow(num_legs=2, total=10, hits=3, rate=0.30)],
        parlay_calibration=cal,
        parlay_roi_flat=RoiResult(total_staked=8.0, total_returned=12.5, roi_pct=56.25),
        parlay_roi_tiered=RoiResult(total_staked=6.0, total_returned=7.2, roi_pct=20.0),
    )


def test_formatter_renders_parlay_roi_block():
    out = format_evaluation_text(_report_with_parlay_roi_and_cal())
    assert "PARLAY ROI" in out
    assert "+56.25" in out or "+56.2" in out   # flat
    assert "+20.0" in out                       # tiered


def test_formatter_renders_parlay_calibration_block():
    out = format_evaluation_text(_report_with_parlay_roi_and_cal())
    assert "PARLAY RELIABILITY" in out
    # Should skip empty bin (count=0) and render populated bins
    assert "5%" in out or "0.05" in out
    assert "95%" in out or "0.95" in out


def test_formatter_hides_parlay_roi_when_no_stake():
    report = _report_with_parlay_roi_and_cal()
    report.parlay_roi_flat = RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    report.parlay_roi_tiered = RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    out = format_evaluation_text(report)
    assert "PARLAY ROI" not in out


def test_formatter_hides_parlay_calibration_when_all_empty():
    report = _report_with_parlay_roi_and_cal()
    report.parlay_calibration = [
        CalibrationBin(bin_lower=i / 10, bin_upper=(i + 1) / 10,
                       mean_predicted=0.0, mean_observed=0.0, count=0)
        for i in range(10)
    ]
    out = format_evaluation_text(report)
    assert "PARLAY RELIABILITY" not in out
