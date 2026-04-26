from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sbx.schemas import GameDTO, OddsQuoteDTO


def _seeded_bias(ext_id: str) -> float:
    h = int(hashlib.sha256(ext_id.encode()).hexdigest()[:8], 16)
    return ((h % 201) - 100) / 100.0


class MockOddsProvider:
    def fetch_odds(self, games: list[GameDTO]) -> dict[str, list[OddsQuoteDTO]]:
        now = datetime.now(tz=timezone.utc)
        out: dict[str, list[OddsQuoteDTO]] = {}
        for g in games:
            if not g.ext_id:
                continue
            bias = _seeded_bias(g.ext_id)
            home_price = int(-130 + 40 * bias)
            away_price = int(+110 + 40 * bias)
            total_line = 8.5 + 0.5 * bias
            out[g.ext_id] = [
                OddsQuoteDTO(market="moneyline", side="home", price_american=home_price, book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="moneyline", side="away", price_american=away_price, book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="runline", side="home", line=-1.5, price_american=+130 - int(20*bias), book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="runline", side="away", line=+1.5, price_american=-150 + int(20*bias), book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="total", side="over", line=total_line, price_american=-110, book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="total", side="under", line=total_line, price_american=-110, book="mock", captured_at_utc=now),
            ]
        return out
