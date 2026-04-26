from sbx.evaluation.outcome import determine_outcome


def test_moneyline_home_hit():
    assert determine_outcome("moneyline", "home", None, 5, 3, "final") == "hit"


def test_moneyline_home_miss():
    assert determine_outcome("moneyline", "home", None, 2, 5, "final") == "miss"


def test_moneyline_tie_push():
    assert determine_outcome("moneyline", "home", None, 4, 4, "final") == "push"


def test_moneyline_away_hit():
    assert determine_outcome("moneyline", "away", None, 2, 5, "final") == "hit"


def test_runline_home_hit():
    assert determine_outcome("runline", "home", -1.5, 5, 3, "final") == "hit"


def test_runline_home_miss():
    assert determine_outcome("runline", "home", -1.5, 4, 3, "final") == "miss"


def test_runline_push():
    assert determine_outcome("runline", "home", -2.0, 5, 3, "final") == "push"


def test_total_over_hit():
    assert determine_outcome("total", "over", 8.5, 5, 4, "final") == "hit"


def test_total_over_miss():
    assert determine_outcome("total", "over", 8.5, 4, 4, "final") == "miss"


def test_total_push():
    assert determine_outcome("total", "over", 9.0, 5, 4, "final") == "push"


def test_total_under_hit():
    assert determine_outcome("total", "under", 8.5, 4, 4, "final") == "hit"


def test_postponed_is_void():
    assert determine_outcome("moneyline", "home", None, 0, 0, "postponed") == "void"


def test_suspended_is_void():
    assert determine_outcome("moneyline", "home", None, 0, 0, "suspended") == "void"
