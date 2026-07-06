import pytest

from sbx.qa.external_parser import PickSpec, parse_structured


def test_parse_full_flags():
    spec = parse_structured({
        "game": "NYY@BOS", "market": "moneyline", "side": "NYY",
        "price": -150, "stake": 2.0,
    })
    assert spec == PickSpec(
        game_hint="NYY@BOS", market="moneyline",
        side="NYY", price_american=-150, stake_units=2.0,
    )


def test_parse_missing_stake_optional():
    spec = parse_structured({
        "game": "NYY@BOS", "market": "moneyline",
        "side": "NYY", "price": -150,
    })
    assert spec.stake_units is None


def test_parse_missing_price_defaults_to_minus_110():
    spec = parse_structured({
        "game": "NYY@BOS", "market": "total",
        "side": "over", "line": 8.5,
    })
    assert spec.price_american == -110


def test_parse_market_alias_ml():
    spec = parse_structured({
        "game": "NYY@BOS", "market": "ml",
        "side": "NYY", "price": -150,
    })
    assert spec.market == "moneyline"


def test_parse_rejects_missing_game():
    with pytest.raises(ValueError, match="game"):
        parse_structured({"market": "moneyline", "side": "NYY", "price": -150})
