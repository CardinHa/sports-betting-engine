from datetime import date

from sbx.evaluation.grader import GradeResult
from sbx.evaluation.metrics import RoiResult
from sbx.evaluation.parlay_metrics import (
    CorrFlag,
    ParlayHitRateRow,
    ParlayPayoutRow,
    ParlayProbRow,
)
from sbx.evaluation.report import EvaluationReport
from sbx.reporting.formatter import format_evaluation_text


def _report_with_parlays() -> EvaluationReport:
    return EvaluationReport(
        date_from=date(2026, 4, 17),
        date_to=date(2026, 4, 17),
        grade_result=GradeResult(total=10, hits=5, misses=5, pushes=0, voids=0),
        brier=0.24,
        hit_rates=[],
        roi_flat=RoiResult(total_staked=100.0, total_returned=110.0, roi_pct=10.0),
        roi_tiered=RoiResult(total_staked=100.0, total_returned=105.0, roi_pct=5.0),
        calibration=[],
        parlay_hit_rates=[ParlayHitRateRow(num_legs=2, total=10, hits=3, rate=0.30)],
        parlay_payouts=[ParlayPayoutRow(template="conservative", total=10,
                                         expected_payout_avg=29.25,
                                         realized_payout_avg=22.50,
                                         edge_realized=-23.08)],
        parlay_probs=[ParlayProbRow(template="conservative", num_legs=2,
                                     avg_model_prob=0.37, avg_market_prob=0.35,
                                     prob_gap=0.02)],
        parlay_corr_flags=[CorrFlag(parlay_id=42, corr_adjustment=0.18,
                                     result="miss", note="test note")],
    )


def test_formatter_renders_parlay_payout_table():
    out = format_evaluation_text(_report_with_parlays())
    assert "PARLAY PAYOUT" in out
    assert "conservative" in out
    assert "29.25" in out  # expected payout avg
    assert "22.50" in out  # realized payout avg


def test_formatter_renders_parlay_prob_table():
    out = format_evaluation_text(_report_with_parlays())
    assert "PARLAY PROB" in out
    assert "0.37" in out  # model prob
    assert "0.35" in out  # market prob


def test_formatter_renders_correlation_flags():
    out = format_evaluation_text(_report_with_parlays())
    assert "CORRELATION FLAG" in out
    assert "#42" in out
    assert "test note" in out


def test_formatter_omits_parlay_sections_when_empty():
    report = _report_with_parlays()
    report.parlay_payouts = []
    report.parlay_probs = []
    report.parlay_corr_flags = []
    out = format_evaluation_text(report)
    assert "PARLAY PAYOUT" not in out
    assert "PARLAY PROB" not in out
    assert "CORRELATION FLAG" not in out
