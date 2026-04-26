from __future__ import annotations

from datetime import datetime, timezone

from sbx.providers._http import get_json
from sbx.schemas import GameDTO, WeatherDTO

_URL = "https://api.open-meteo.com/v1/forecast"

_PARK_COORDS: dict[str, tuple[float, float]] = {
    "Yankee Stadium":    (40.8296, -73.9262),
    "Fenway Park":       (42.3467, -71.0972),
    "Dodger Stadium":    (34.0739, -118.2400),
    "Oracle Park":       (37.7786, -122.3893),
    "Minute Maid Park":  (29.7573, -95.3555),
    "T-Mobile Park":     (47.5914, -122.3325),
    "Truist Park":       (33.8908, -84.4678),
    "Citi Field":        (40.7571, -73.8458),
    "Wrigley Field":     (41.9484, -87.6553),
    "Busch Stadium":     (38.6226, -90.1928),
}


class OpenMeteoProvider:
    def fetch_weather(self, game: GameDTO) -> WeatherDTO | None:
        if not game.venue or game.venue not in _PARK_COORDS:
            return None
        lat, lon = _PARK_COORDS[game.venue]
        params = {
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_2m,relativehumidity_2m,precipitation_probability,windspeed_10m,winddirection_10m",
            "temperature_unit": "fahrenheit",
            "windspeed_unit": "mph",
            "timezone": "UTC",
        }
        data = get_json(_URL, params=params, ttl=1800)
        hrs = data.get("hourly", {})
        times = hrs.get("time", [])
        if not times:
            return None
        target = game.start_time_utc.replace(minute=0, second=0, microsecond=0)
        idx = 0
        for i, t in enumerate(times):
            if t.startswith(target.strftime("%Y-%m-%dT%H")):
                idx = i
                break
        def at(key: str) -> float | None:
            lst = hrs.get(key) or []
            return lst[idx] if 0 <= idx < len(lst) else None
        return WeatherDTO(
            temperature_f=at("temperature_2m"),
            wind_mph=at("windspeed_10m"),
            wind_dir_deg=at("winddirection_10m"),
            precip_prob=(at("precipitation_probability") or 0) / 100.0 if at("precipitation_probability") is not None else None,
            humidity=at("relativehumidity_2m"),
            source="open_meteo",
            captured_at_utc=datetime.now(tz=timezone.utc),
        )
