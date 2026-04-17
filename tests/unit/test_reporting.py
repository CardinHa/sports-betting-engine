from sbx.reporting.formatter import format_recommendation_text, format_recommendation_json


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
