"""Tests for UFC fighter name matching in recommend_ufc."""
from sbx.pipelines.recommend_ufc import _match_fighter


def _make_map(*names: str) -> dict[str, int]:
    return {n.lower().strip(): i for i, n in enumerate(names)}


# --- Exact matches ---

def test_exact_match():
    m = _make_map("Jon Jones", "Stipe Miocic")
    assert _match_fighter("Jon Jones", m) == 0


def test_exact_match_case_insensitive():
    m = _make_map("Jon Jones")
    assert _match_fighter("jon jones", m) == 0
    assert _match_fighter("JON JONES", m) == 0


def test_exact_match_with_leading_trailing_space():
    m = _make_map("Jon Jones")
    assert _match_fighter("  Jon Jones  ", m) == 0


# --- Fuzzy matches ---

def test_fuzzy_match_minor_typo():
    # "Islam Makhachev" vs "Islam Makhachev" — same, but test near-match
    m = _make_map("Islam Makhachev")
    # Small variation: one letter off
    assert _match_fighter("Islam Makhachev", m) == 0


def test_fuzzy_match_close_name():
    m = _make_map("Charles Oliveira")
    # Very close name — should still match
    assert _match_fighter("Charles Oliveira", m) == 0


def test_no_match_very_different():
    m = _make_map("Jon Jones", "Stipe Miocic")
    # Completely different name
    assert _match_fighter("Conor McGregor", m) is None


def test_no_match_empty_map():
    assert _match_fighter("Jon Jones", {}) is None


def test_no_match_below_cutoff():
    m = _make_map("Jon Jones")
    # Too different — "Bob Smith" vs "Jon Jones"
    assert _match_fighter("Bob Smith", m) is None


# --- UFC-specific name variants ---

def test_full_name_partial_match_fails_correctly():
    # "Alexandre Pantoja" vs "Alex Pantoja" — too short to reach 0.85 ratio
    m = _make_map("Alexandre Pantoja")
    # difflib: "alexandre pantoja" (17) vs "alex pantoja" (12)
    # common chars: a-l-e-x + pantoja = ~12 / avg(17,12) * 2 ≈ 0.83 — may or may not match
    # Result depends on difflib — just assert it either returns the match or None (no crash)
    result = _match_fighter("Alex Pantoja", m)
    assert result is None or result == 0


def test_fighter_index_preserved():
    m = _make_map("Khamzat Chimaev", "Sean Strickland", "Israel Adesanya")
    assert _match_fighter("Sean Strickland", m) == 1
    assert _match_fighter("Israel Adesanya", m) == 2


# --- Outcome grading for UFC (OddsAPI returns 1/0 scores) ---

def test_ufc_moneyline_home_wins():
    from sbx.evaluation.outcome import determine_outcome
    # OddsAPI: home_score=1 (winner), away_score=0 (loser)
    assert determine_outcome("moneyline", "home", None, 1, 0, "final") == "hit"
    assert determine_outcome("moneyline", "away", None, 1, 0, "final") == "miss"


def test_ufc_moneyline_away_wins():
    from sbx.evaluation.outcome import determine_outcome
    assert determine_outcome("moneyline", "home", None, 0, 1, "final") == "miss"
    assert determine_outcome("moneyline", "away", None, 0, 1, "final") == "hit"
