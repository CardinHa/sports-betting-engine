from __future__ import annotations

import hashlib
from datetime import date

from sbx.providers.mock.mock_schedule import MockScheduleProvider
from sbx.schemas import GameResultDTO


class MockResultsProvider:
    def fetch_results(self, on_date: date) -> list[GameResultDTO]:
        games = MockScheduleProvider().fetch_schedule(on_date)
        results = []
        for g in games:
            if not g.ext_id:
                continue
            h = int(hashlib.sha256(g.ext_id.encode()).hexdigest()[:8], 16)
            home_score = (h % 8) + 1
            away_score = ((h >> 8) % 7) + 1
            if home_score == away_score:
                home_score += 1
            results.append(GameResultDTO(
                ext_id=g.ext_id,
                home_score=home_score,
                away_score=away_score,
                status="final",
                source="mock",
            ))
        return results
