from sbx.qa.sanitizer import sanitize, SanitizeResult


FACTS = {
    "edge": "+7.7%",
    "ev": "+15.4%",
    "model_prob": "52.3%",
    "price": "-150",
    "suggested_units": "2.0u",
    "hit_rate": "7/10",
    "features": {"era_diff": "0.82"},
}


def test_clean_prose_passes_through():
    prose = "The pick has edge +7.7% and EV +15.4%. Suggested 2.0u at -150."
    result = sanitize(prose, FACTS)
    assert result.prose == prose
    assert result.flagged == []
    assert result.discarded is False


def test_fake_percentage_triggers_discard():
    # Any fabricated percentage is dangerous → discard the whole prose.
    prose = "Edge is actually closer to +9.9%."
    result = sanitize(prose, FACTS)
    assert "+9.9%" in result.flagged
    assert "⟨?⟩" in result.prose
    assert result.discarded is True


def test_fake_signed_odds_triggers_discard():
    prose = "Price is -175 here."
    result = sanitize(prose, FACTS)
    assert "-175" in result.flagged
    assert result.discarded is True


def test_many_bare_decimals_discard():
    # Bare decimals alone don't discard unless there are many of them.
    prose = "Values 5.555, 6.666, 7.777, 8.888 appeared."
    result = sanitize(prose, FACTS)
    assert len(result.flagged) >= 4
    assert result.discarded is True


def test_single_bare_decimal_flagged_but_not_discarded():
    prose = "Some value 3.333 here."
    result = sanitize(prose, FACTS)
    assert "3.333" in result.flagged
    assert result.discarded is False


def test_year_date_time_not_flagged():
    prose = "Game on 2026-04-17 at 7:05 PM in year 2026."
    result = sanitize(prose, FACTS)
    assert result.flagged == []


def test_small_integer_not_flagged():
    prose = "Pitched 5 games in the last 10 days."
    result = sanitize(prose, FACTS)
    assert result.flagged == []


def test_feature_value_from_nested_dict_allowed():
    prose = "ERA diff of 0.82 drives the edge."
    result = sanitize(prose, FACTS)
    assert result.flagged == []


def test_bare_decimal_inside_allowed_percentage_not_flagged():
    # Regression: the sub-token `7.7` inside allowlisted `+7.7%` must not
    # be independently flagged by the bare-decimals pattern.
    prose = "Edge is +7.7% today."
    result = sanitize(prose, FACTS)
    assert result.flagged == []
    assert result.discarded is False


def test_fake_percentage_not_double_flagged():
    # Regression: `+9.9%` must be flagged exactly once, not twice
    # (once as a percentage, once as a bare decimal `9.9` inside it).
    prose = "Edge is +9.9% now."
    result = sanitize(prose, FACTS)
    assert result.flagged == ["+9.9%"]
    assert result.prose.count("⟨?⟩") == 1
    assert result.discarded is True
