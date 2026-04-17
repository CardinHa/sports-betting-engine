from __future__ import annotations

from datetime import date, datetime, time, timezone

from sbx.schemas import GameDTO

_MOCK_MATCHUPS = [
    ("NYY", "BOS", "Yankee Stadium"),
    ("LAD", "SF",  "Dodger Stadium"),
    ("HOU", "SEA", "Minute Maid Park"),
    ("ATL", "NYM", "Truist Park"),
    ("CHC", "STL", "Wrigley Field"),
]


class MockScheduleProvider:
    def fetch_schedule(self, on_date: date) -> list[GameDTO]:
        out: list[GameDTO] = []
        for i, (home, away, venue) in enumerate(_MOCK_MATCHUPS):
            start = datetime.combine(on_date, time(19 + (i % 3), 10, tzinfo=timezone.utc))
            out.append(
                GameDTO(
                    sport="MLB",
                    ext_id=f"MOCK-{on_date.isoformat()}-{home}-{away}",
                    home_team=home, away_team=away,
                    start_time_utc=start, venue=venue,
                    source="mock", raw={"mock": True, "idx": i},
                )
            )
        return out
