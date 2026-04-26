import pytest
from sbx.evaluation.parlay_grader import rollup_parlay_result


def test_all_hits_is_hit():
    assert rollup_parlay_result(["hit", "hit"]) == "hit"


def test_any_miss_is_miss():
    assert rollup_parlay_result(["hit", "miss", "hit"]) == "miss"


def test_miss_wins_over_void_and_push():
    assert rollup_parlay_result(["miss", "void", "push"]) == "miss"


def test_hit_and_push_is_push():
    assert rollup_parlay_result(["hit", "push"]) == "push"


def test_any_void_no_miss_is_void():
    assert rollup_parlay_result(["hit", "void"]) == "void"
    assert rollup_parlay_result(["void", "hit", "hit"]) == "void"


def test_void_trumps_push():
    # void > push when deciding stake-return outcome, since void means
    # the underlying game didn't happen — clearer signal than a 50/50 push.
    assert rollup_parlay_result(["push", "void"]) == "void"


def test_unsettled_leg_returns_none():
    assert rollup_parlay_result(["hit", None, "hit"]) is None
    assert rollup_parlay_result([None, None]) is None


def test_empty_raises():
    with pytest.raises(ValueError):
        rollup_parlay_result([])


from sbx.evaluation.parlay_grader import realized_units, realized_payout


def test_realized_units_hit():
    # 2.0 u stake, payout 3.9 → profit = 2.0 * (3.9 - 1) = 5.8
    assert realized_units(result="hit", suggested_units=2.0, payout_decimal=3.9) == pytest.approx(5.8)


def test_realized_units_miss():
    assert realized_units(result="miss", suggested_units=2.0, payout_decimal=3.9) == -2.0


def test_realized_units_push_and_void_are_zero():
    assert realized_units(result="push", suggested_units=2.0, payout_decimal=3.9) == 0.0
    assert realized_units(result="void", suggested_units=2.0, payout_decimal=3.9) == 0.0


def test_realized_payout_hit():
    # 15.0 stake, payout 3.9 → 58.50
    assert realized_payout(result="hit", suggested_stake=15.0, payout_decimal=3.9) == pytest.approx(58.5)


def test_realized_payout_miss_is_zero():
    assert realized_payout(result="miss", suggested_stake=15.0, payout_decimal=3.9) == 0.0


def test_realized_payout_push_and_void_return_stake():
    assert realized_payout(result="push", suggested_stake=15.0, payout_decimal=3.9) == 15.0
    assert realized_payout(result="void", suggested_stake=15.0, payout_decimal=3.9) == 15.0
