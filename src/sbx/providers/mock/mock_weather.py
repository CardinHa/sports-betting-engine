from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sbx.schemas import GameDTO, WeatherDTO


class MockWeatherProvider:
    def fetch_weather(self, game: GameDTO) -> WeatherDTO | None:
        h = int(hashlib.sha256((game.ext_id or "").encode()).hexdigest()[:6], 16)
        return WeatherDTO(
            temperature_f=60 + (h % 35),
            wind_mph=(h % 18),
            wind_dir_deg=(h * 7) % 360,
            precip_prob=(h % 30) / 100.0,
            humidity=40 + (h % 50),
            source="mock",
            captured_at_utc=datetime.now(tz=timezone.utc),
        )
