from __future__ import annotations


def is_moneyline_official(
    home_score: int,
    away_score: int,
    innings_played: float | None,
) -> bool:
    """Sportsbook "official game" rule for moneyline settlement.

    Books settle the moneyline once the game is official, which is earlier
    than the 8.5-inning threshold totals/runline need:
      - 5.0+ innings complete → official regardless of who's leading.
      - 4.5 innings (top of 5 done, home team not needing to bat because it's
        already leading) → official; the home team is credited the win.
      - Anything short of that (game called with the visitor leading after
        4.5, or before 4.5 at all) → not official, void.

    ``innings_played is None`` means legacy pre-migration rows with no
    innings data — treated as complete (status="final" is trusted as-is).
    """
    if innings_played is None:
        return True
    if innings_played >= 5.0:
        return True
    if innings_played >= 4.5 and home_score > away_score:
        return True
    return False


def determine_outcome(
    market: str,
    side: str,
    line: float | None,
    home_score: int,
    away_score: int,
    game_status: str,
    innings_played: float | None = None,
) -> str:
    # Postponed/suspended games never settle here — they wait for a resumption
    # (or reschedule) that produces a real "final" status.
    if game_status in ("postponed", "suspended"):
        return "void"

    if market == "moneyline":
        # Books settle the moneyline once the game is official (see
        # is_moneyline_official) — earlier than the 8.5-inning bar totals and
        # the runline need, since a rain-shortened game still has a real,
        # bookable winner once 5 innings (or 4.5 with the home team ahead)
        # are in the books.
        if not is_moneyline_official(home_score, away_score, innings_played):
            return "void"
        diff = home_score - away_score
        if diff == 0:
            return "push"
        if side == "home":
            return "hit" if diff > 0 else "miss"
        return "hit" if diff < 0 else "miss"

    # Totals and runline void only if the game ended before regulation completed:
    #   - 9.0+ innings → complete
    #   - 8.5 innings (top of 9 done, home leading, didn't bat) → complete
    #   - <8.5 innings → shortened/void
    # A delayed/paused game that resumes and finishes is "final" with innings_played
    # ≥ 8.5, so it grades normally — only true postponements / rain-shortened games void.
    if innings_played is not None and innings_played < 8.5:
        return "void"

    if market == "runline":
        rl = line if line is not None else -1.5
        diff = home_score - away_score
        if side == "home":
            margin = diff + rl
        else:
            margin = -diff + abs(rl)
        if margin == 0:
            return "push"
        return "hit" if margin > 0 else "miss"

    elif market == "total":
        total = home_score + away_score
        tl = line if line is not None else 8.5
        if total == tl:
            return "push"
        if side == "over":
            return "hit" if total > tl else "miss"
        return "hit" if total < tl else "miss"

    return "void"
