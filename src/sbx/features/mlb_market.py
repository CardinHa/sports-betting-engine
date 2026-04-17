from __future__ import annotations

from sbx.edge.odds import american_to_implied
from sbx.schemas import OddsQuoteDTO


def market_features(odds: list[OddsQuoteDTO]) -> dict[str, float]:
    feats: dict[str, float] = {}
    ml_home = next((o for o in odds if o.market == "moneyline" and o.side == "home"), None)
    ml_away = next((o for o in odds if o.market == "moneyline" and o.side == "away"), None)
    if ml_home:
        feats["ml_home_implied"] = american_to_implied(ml_home.price_american)
    if ml_away:
        feats["ml_away_implied"] = american_to_implied(ml_away.price_american)
    if ml_home and ml_away:
        feats["ml_vig"] = feats["ml_home_implied"] + feats["ml_away_implied"] - 1.0
    return feats
