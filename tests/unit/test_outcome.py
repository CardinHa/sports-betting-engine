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


def test_full_regulation_grades_normally():
    assert determine_outcome("moneyline", "home", None, 5, 3, "final", innings_played=9.0) == "hit"


def test_extra_innings_grades_normally():
    assert determine_outcome("moneyline", "home", None, 6, 5, "final", innings_played=11.0) == "hit"


def test_home_leading_after_top_9_is_complete():
    # Home didn't bat in bottom of 9 because already winning → 8.5 innings, regulation complete.
    assert determine_outcome("moneyline", "home", None, 4, 2, "final", innings_played=8.5) == "hit"


def test_rain_shortened_under_8_5_voids():
    # Game called after 7 innings — incomplete by user's rule even if status="final".
    assert determine_outcome("moneyline", "home", None, 5, 3, "final", innings_played=7.0) == "void"
    assert determine_outcome("total", "over", 8.5, 5, 4, "final", innings_played=5.0) == "void"


def test_legacy_null_innings_grades_normally():
    # Pre-migration rows have innings_played=None; treat status="final" as complete.
    assert determine_outcome("moneyline", "home", None, 5, 3, "final", innings_played=None) == "hit"


def test_resumed_suspended_game_can_grade():
    # Once a suspended game completes (status="final" + innings_played≥8.5), it's not void.
    # This test documents that the rule keys on innings_played + status, not on prior delays.
    assert determine_outcome("moneyline", "home", None, 6, 4, "final", innings_played=9.0) == "hit"
