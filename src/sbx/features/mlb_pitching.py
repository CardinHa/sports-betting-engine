from __future__ import annotations

from sbx.schemas import PlayerStatDTO


def pitching_features(players: list[PlayerStatDTO], prefix: str = "") -> dict[str, float]:
    sp = next((p for p in players if p.position == "SP"), None)
    rp = next((p for p in players if p.position == "RP"), None)
    feats: dict[str, float] = {}
    if sp:
        feats[f"{prefix}sp_era"] = sp.stats.get("era_30d", 4.5)
        feats[f"{prefix}sp_fip"] = sp.stats.get("fip_30d", 4.5)
        feats[f"{prefix}sp_k9"] = sp.stats.get("k_per_9_30d", 7.0)
        feats[f"{prefix}sp_bb9"] = sp.stats.get("bb_per_9_30d", 3.0)
        feats[f"{prefix}sp_ip"] = sp.stats.get("ip_per_start", 5.0)
    else:
        feats[f"{prefix}sp_era"] = 4.5
        feats[f"{prefix}sp_fip"] = 4.5
        feats[f"{prefix}sp_k9"] = 7.0
        feats[f"{prefix}sp_bb9"] = 3.0
        feats[f"{prefix}sp_ip"] = 5.0
    if rp:
        feats[f"{prefix}bp_era"] = rp.stats.get("bullpen_era_30d", 4.0)
        feats[f"{prefix}bp_fip"] = rp.stats.get("bullpen_fip_30d", 4.0)
    else:
        feats[f"{prefix}bp_era"] = 4.0
        feats[f"{prefix}bp_fip"] = 4.0
    return feats
