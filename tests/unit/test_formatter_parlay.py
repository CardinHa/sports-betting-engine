from datetime import datetime, timezone
from sbx.data.schema import Parlay, ParlayLeg, Recommendation
from sbx.reporting.formatter import format_parlay_board


def test_format_parlay_board_renders_headers_and_rows():
    now = datetime.now(tz=timezone.utc)
    p = Parlay(
        id=1, sport="MLB", template="conservative", num_legs=2,
        joint_prob=0.37, market_joint_prob=0.35, corr_adjustment=0.02,
        payout_decimal=3.90, suggested_units=0.75, suggested_stake=7.5,
        confidence=72.0, tier="High", status="proposed",
        model_version="v1", created_at_utc=now,
    )
    rec = Recommendation(
        id=10, game_id=1, sport="MLB", market="moneyline", side="home",
        price_american=-150, model_prob=0.6, market_prob=0.55,
        edge=0.05, ev=0.02, kelly_fraction=0.05, suggested_units=1.5,
        suggested_stake=15.0, confidence=72, tier="High", risk_score=0.3,
        status="proposed", model_version="v1", created_at_utc=now,
    )
    # Fake relation for formatter — leg will carry the rec via lookup dict
    p.legs = [ParlayLeg(id=1, parlay_id=1, recommendation_id=10, leg_order=0)]

    out = format_parlay_board([p], rec_lookup={10: rec})
    assert "PARLAY BOARD" in out
    assert "conservative" in out
    assert "0.75 u" in out
    assert "3.90" in out  # payout
    assert "moneyline home" in out  # leg description
