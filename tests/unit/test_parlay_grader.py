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


# ---------------------------------------------------------------------------
# grade_reduced_parlay — sportsbook-accurate parlay settlement (dropped-leg
# reduced payout instead of voiding/pushing the whole parlay).
# ---------------------------------------------------------------------------

from sbx.evaluation.parlay_grader import grade_reduced_parlay


def test_reduced_parlay_all_hits_pays_original_quote():
    # Nothing dropped — pays the original pregame-quoted parlay price, which
    # may not equal the naive product of individual leg decimal odds (books
    # apply their own parlay/correlation pricing).
    outcome, payout = grade_reduced_parlay(["hit", "hit"], [1.91, 2.20], quoted_payout_decimal=4.5)
    assert outcome == "hit"
    assert payout == 4.5


def test_reduced_parlay_one_push_two_hits_drops_pushed_leg():
    # 3-leg parlay, one leg pushes — the reduced parlay pays at the product
    # of the two surviving hit legs' decimal odds, not the original 3-leg price.
    outcome, payout = grade_reduced_parlay(
        ["hit", "push", "hit"], [1.91, 1.50, 2.20], quoted_payout_decimal=9.0,
    )
    assert outcome == "hit"
    assert payout == pytest.approx(1.91 * 2.20)


def test_reduced_parlay_one_void_two_hits_drops_voided_leg():
    outcome, payout = grade_reduced_parlay(
        ["hit", "void", "hit"], [1.80, 2.05, 2.50], quoted_payout_decimal=9.0,
    )
    assert outcome == "hit"
    assert payout == pytest.approx(1.80 * 2.50)


def test_reduced_parlay_one_push_one_miss_is_miss():
    # A miss always loses the parlay outright, regardless of a pushed leg.
    outcome, payout = grade_reduced_parlay(["push", "miss"], [1.50, 2.00], quoted_payout_decimal=3.0)
    assert outcome == "miss"
    assert payout == 0.0


def test_reduced_parlay_all_push_is_full_push():
    outcome, payout = grade_reduced_parlay(["push", "push"], [1.91, 2.20], quoted_payout_decimal=4.2)
    assert outcome == "push"
    assert payout == 1.0


def test_reduced_parlay_all_push_and_void_is_full_push():
    outcome, payout = grade_reduced_parlay(["push", "void"], [1.91, 2.20], quoted_payout_decimal=4.2)
    assert outcome == "push"
    assert payout == 1.0


def test_reduced_parlay_unsettled_leg_returns_none():
    outcome, payout = grade_reduced_parlay(["hit", None], [1.91, 2.20], quoted_payout_decimal=4.2)
    assert outcome is None
    assert payout == 0.0


def test_reduced_parlay_empty_raises():
    with pytest.raises(ValueError):
        grade_reduced_parlay([], [], quoted_payout_decimal=1.0)


def test_reduced_parlay_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        grade_reduced_parlay(["hit", "hit"], [1.91], quoted_payout_decimal=1.0)
