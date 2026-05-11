from __future__ import annotations

from sbx.schemas import GameDTO, WeatherDTO


def context_features(game: GameDTO, weather: WeatherDTO | None) -> dict[str, float]:
    feats: dict[str, float] = {}
    if weather:
        feats["temp_f"] = weather.temperature_f or 72.0
        feats["wind_mph"] = weather.wind_mph or 0.0
        feats["wind_dir"] = weather.wind_dir_deg or 0.0
        feats["precip_prob"] = weather.precip_prob or 0.0
        feats["humidity"] = weather.humidity or 55.0
    else:
        feats["temp_f"] = 72.0
        feats["wind_mph"] = 0.0
        feats["wind_dir"] = 0.0
        feats["precip_prob"] = 0.0
        feats["humidity"] = 55.0
    h = game.start_time_utc.hour
    # Convert UTC hour to ET (UTC-4 during EDT, UTC-5 during EST).
    # Use a fixed -4 offset (EDT covers the bulk of MLB season Apr-Oct).
    et_hour = (h - 4) % 24
    feats["is_night"] = 1.0 if et_hour >= 18 else 0.0
    return feats
