from sbx.reporting.formatter import format_recommendation_json, format_recommendation_text


def _make_rec_dict():
    return {
        "game": "NYY vs BOS",
        "market": "moneyline",
        "side": "home",
        "price_american": -140,
        "model_prob": 0.58,
        "market_prob": 0.52,
        "edge": 0.06,
        "ev": 0.08,
        "confidence": 72.5,
        "tier": "High",
        "suggested_units": 1.5,
        "suggested_stake": 15.0,
        "risk_score": 0.22,
        "status": "proposed",
        "rationale": {"home_prob": 0.58, "fair_home": 0.52, "ev": 0.08},
        "hit_rate": {"total": 50, "hits": 30, "rate": 0.60},
    }


def test_format_text_contains_key_info():
    text = format_recommendation_text(_make_rec_dict())
    assert "NYY vs BOS" in text
    assert "High" in text
    assert "1.5u" in text
    assert "$15.00" in text
    assert "moneyline" in text.lower()


def test_format_json_round_trips():
    import json
    j = format_recommendation_json(_make_rec_dict())
    parsed = json.loads(j)
    assert parsed["market"] == "moneyline"
    assert parsed["tier"] == "High"


def test_format_evaluation_text():
    from datetime import date

    from sbx.evaluation.grader import GradeResult
    from sbx.evaluation.metrics import CalibrationBin, HitRateRow, RoiResult
    from sbx.evaluation.report import EvaluationReport
    from sbx.reporting.formatter import format_evaluation_text

    report = EvaluationReport(
        date_from=date(2026, 4, 1),
        date_to=date(2026, 4, 17),
        grade_result=GradeResult(total=10, hits=6, misses=3, pushes=1, voids=0),
        brier=0.218,
        hit_rates=[
            HitRateRow(group="moneyline", total=8, hits=5, rate=0.625),
            HitRateRow(group="High", total=5, hits=3, rate=0.600),
        ],
        roi_flat=RoiResult(total_staked=10.0, total_returned=6.0, roi_pct=-40.0),
        roi_tiered=RoiResult(total_staked=15.0, total_returned=9.0, roi_pct=-40.0),
        calibration=[
            CalibrationBin(bin_lower=0.5, bin_upper=0.6, mean_predicted=0.55, mean_observed=0.52, count=4),
            CalibrationBin(bin_lower=0.6, bin_upper=0.7, mean_predicted=0.65, mean_observed=0.60, count=3),
        ],
    )
    text = format_evaluation_text(report)
    assert "EVALUATION REPORT" in text
    assert "Brier" in text
    assert "moneyline" in text
    assert "ROI" in text
