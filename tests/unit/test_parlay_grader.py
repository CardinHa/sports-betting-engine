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
