from __future__ import annotations

import hashlib
from datetime import date, datetime, timezone

from sbx.schemas import PlayerStatDTO


def _rand01(seed: str) -> float:
    h = int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16)
    return (h % 10_000) / 10_000.0


class MockPlayerStatsProvider:
    def fetch_recent(self, team_code: str, as_of: date) -> list[PlayerStatDTO]:
        out: list[PlayerStatDTO] = []
        for i in range(9):
            name = f"{team_code}-Batter-{i+1}"
            seed = f"{team_code}-{as_of.isoformat()}-{i}"
            out.append(PlayerStatDTO(
                ext_id=seed, name=name, team_code=team_code, position="B",
                stat_date=datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc),
                stats={
                    "woba_30d": 0.300 + 0.08 * _rand01(seed + "-woba"),
                    "iso_30d": 0.120 + 0.10 * _rand01(seed + "-iso"),
                    "k_pct_30d": 0.18 + 0.10 * _rand01(seed + "-k"),
                },
                source="mock",
            ))
        out.append(PlayerStatDTO(
            ext_id=f"{team_code}-SP", name=f"{team_code}-SP", team_code=team_code, position="SP",
            stat_date=datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc),
            stats={
                "era_30d": 3.0 + 2.5 * _rand01(team_code + "-era"),
                "fip_30d": 3.2 + 2.0 * _rand01(team_code + "-fip"),
                "k_per_9_30d": 7.0 + 5.0 * _rand01(team_code + "-k9"),
                "bb_per_9_30d": 2.0 + 2.5 * _rand01(team_code + "-bb9"),
                "ip_per_start": 5.0 + 1.5 * _rand01(team_code + "-ip"),
            },
            source="mock",
        ))
        out.append(PlayerStatDTO(
            ext_id=f"{team_code}-BP", name=f"{team_code}-Bullpen", team_code=team_code, position="RP",
            stat_date=datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc),
            stats={
                "bullpen_era_30d": 3.5 + 1.5 * _rand01(team_code + "-bpera"),
                "bullpen_fip_30d": 3.7 + 1.3 * _rand01(team_code + "-bpfip"),
            },
            source="mock",
        ))
        return out
