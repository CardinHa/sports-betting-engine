from __future__ import annotations

from sbx.schemas import PlayerStatDTO


def lineup_features(players: list[PlayerStatDTO], prefix: str = "") -> dict[str, float]:
    batters = [p for p in players if p.position == "B"]
    if not batters:
        return {f"{prefix}lineup_woba": 0.310, f"{prefix}lineup_iso": 0.140, f"{prefix}lineup_k_pct": 0.22}
    woba = sum(p.stats.get("woba_30d", 0.310) for p in batters) / len(batters)
    iso = sum(p.stats.get("iso_30d", 0.140) for p in batters) / len(batters)
    k_pct = sum(p.stats.get("k_pct_30d", 0.22) for p in batters) / len(batters)
    return {
        f"{prefix}lineup_woba": round(woba, 4),
        f"{prefix}lineup_iso": round(iso, 4),
        f"{prefix}lineup_k_pct": round(k_pct, 4),
    }
