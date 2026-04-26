from __future__ import annotations

from datetime import datetime, timezone

from sbx.core.logging import get_logger
from sbx.providers._http import get_json
from sbx.schemas import GameDTO, OddsQuoteDTO

log = get_logger(__name__)
_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"


class OddsApiProvider:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def fetch_odds(self, games: list[GameDTO]) -> dict[str, list[OddsQuoteDTO]]:
        if not self.api_key:
            return {}
        params = {
            "apiKey": self.api_key,
            "regions": "us",
            "markets": "h2h,spreads,totals",
            "oddsFormat": "american",
        }
        try:
            data = get_json(_URL, params=params, ttl=300)
        except Exception as e:
            log.warning("odds_api_fetch_failed", error=str(e))
            return {}
        now = datetime.now(tz=timezone.utc)
        by_match: dict[tuple[str, str], str] = {}
        for g in games:
            if g.ext_id:
                by_match[(g.home_team.upper(), g.away_team.upper())] = g.ext_id
        out: dict[str, list[OddsQuoteDTO]] = {}
        for event in data or []:
            try:
                home = event["home_team"]
                away = event["away_team"]
                matched = None
                for (hcode, acode), ext in by_match.items():
                    if home.upper().startswith(hcode[:3]) and away.upper().startswith(acode[:3]):
                        matched = ext
                        break
                if not matched:
                    continue
                quotes: list[OddsQuoteDTO] = []
                for bk in event.get("bookmakers", []):
                    book = bk.get("key", "unknown")
                    for mk in bk.get("markets", []):
                        mkey = mk.get("key")
                        for oc in mk.get("outcomes", []):
                            price = int(oc.get("price", 0))
                            if mkey == "h2h":
                                side = "home" if oc["name"].upper().startswith(home[:3].upper()) else "away"
                                quotes.append(OddsQuoteDTO(market="moneyline", side=side, price_american=price, book=book, captured_at_utc=now))
                            elif mkey == "spreads":
                                side = "home" if oc["name"].upper().startswith(home[:3].upper()) else "away"
                                quotes.append(OddsQuoteDTO(market="runline", side=side, line=oc.get("point"), price_american=price, book=book, captured_at_utc=now))
                            elif mkey == "totals":
                                side = "over" if oc["name"].lower() == "over" else "under"
                                quotes.append(OddsQuoteDTO(market="total", side=side, line=oc.get("point"), price_american=price, book=book, captured_at_utc=now))
                if quotes:
                    out[matched] = quotes
            except (KeyError, ValueError) as e:
                log.warning("odds_api_skip", error=str(e))
        return out
