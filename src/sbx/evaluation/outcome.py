from __future__ import annotations


def determine_outcome(
    market: str,
    side: str,
    line: float | None,
    home_score: int,
    away_score: int,
    game_status: str,
) -> str:
    if game_status in ("postponed", "suspended"):
        return "void"

    if market == "moneyline":
        diff = home_score - away_score
        if diff == 0:
            return "push"
        if side == "home":
            return "hit" if diff > 0 else "miss"
        return "hit" if diff < 0 else "miss"

    elif market == "runline":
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
