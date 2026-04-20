# Wave 2b: Parlay Recommendation Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate correlation-aware MLB parlay recommendations from the existing straight-bet pool across conservative / balanced / aggressive templates, with halved-ladder stake sizing and persistence into the existing `Parlay` / `ParlayLeg` tables.

**Architecture:** Extend the `recommend` pipeline to emit straight recs across multiple markets (ML home/away + totals over/under), then a new `parlay` module iterates templates over those recs, applies a YAML-backed pairwise correlation adjustment to joint probability, filters by EV and max-pairwise correlation, and persists the survivors. Same-game parlays (SGP) from a joint Poisson model are out of scope for this plan — the builder refuses any same-game combination.

**Tech Stack:** Python 3.12, SQLAlchemy 2.x, Pydantic v2, PyYAML, Typer, rich, pytest.

---

### Task 1: Config — parlay tuning knobs

**Files:**
- Modify: `src/sbx/core/config.py:33`
- Test: `tests/unit/test_config_parlay.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_config_parlay.py`:

```python
import os
from sbx.core.config import Settings


def test_parlay_settings_defaults():
    s = Settings()
    assert s.parlay_unit_factor == 0.5
    assert s.parlay_min_joint_ev == 0.0
    assert s.parlay_max_pairwise_corr == 0.35


def test_parlay_settings_env_override(monkeypatch):
    monkeypatch.setenv("SBX_PARLAY_UNIT_FACTOR", "0.4")
    monkeypatch.setenv("SBX_PARLAY_MIN_JOINT_EV", "0.02")
    monkeypatch.setenv("SBX_PARLAY_MAX_PAIRWISE_CORR", "0.25")
    s = Settings()
    assert s.parlay_unit_factor == 0.4
    assert s.parlay_min_joint_ev == 0.02
    assert s.parlay_max_pairwise_corr == 0.25
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_config_parlay.py -v`
Expected: FAIL — `AttributeError: 'Settings' object has no attribute 'parlay_unit_factor'`.

- [ ] **Step 3: Add parlay fields to Settings**

In `src/sbx/core/config.py`, after `tier_units_low: float = 0.5` (line 33), add:

```python
    parlay_unit_factor: float = 0.5
    parlay_min_joint_ev: float = 0.0
    parlay_max_pairwise_corr: float = 0.35
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_config_parlay.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/core/config.py tests/unit/test_config_parlay.py
git commit -m "feat(config): parlay tuning settings (unit factor, min EV, max corr)"
```

---

### Task 2: Expand recommend pipeline to emit ML home/away + totals over/under

**Files:**
- Modify: `src/sbx/pipelines/recommend_mlb.py:100-174`
- Test: `tests/unit/test_recommend_multi_market.py`

**Why:** Parlays need a candidate pool of straight recs across markets and sides. Today only moneyline home is emitted.

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_recommend_multi_market.py`:

```python
from datetime import date
from sbx.data.db import reset_engine_for_tests, migrate, session_scope
from sbx.data.schema import Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day


def test_recommend_emits_ml_both_sides_and_totals(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'t.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        recs = s.query(Recommendation).all()
        markets = {(r.market, r.side) for r in recs}
        assert ("moneyline", "home") in markets
        assert ("moneyline", "away") in markets
        assert ("total", "over") in markets
        assert ("total", "under") in markets
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_recommend_multi_market.py -v`
Expected: FAIL — only `(moneyline, home)` exists in recs.

- [ ] **Step 3: Refactor the per-game body into a helper that emits one rec**

In `src/sbx/pipelines/recommend_mlb.py`, add this helper near the top of the module (after `_MODEL_VERSION`):

```python
def _build_rec(
    *,
    game,
    market: str,
    side: str,
    line: float | None,
    model_prob: float,
    fair_prob: float,
    quote,
    expected_total: float,
    now: datetime,
) -> tuple[Recommendation, bool]:
    """Return (Recommendation, approved). Caller persists and tallies."""
    dec = american_to_decimal(quote.price_american)
    vr = ValueResult.compute(model_prob, dec)

    hr = hit_rate_for_market(market, side, last_n=50)
    ci = ConfidenceInput(
        calibration_score=0.70,
        model_agreement=0.80,
        uncertainty_width=0.12,
        data_completeness=0.90,
        data_freshness=0.85,
        historical_hit_rate=hr.rate if hr.total > 0 else 0.50,
        market_reliability=0.80,
    )
    conf = compute_confidence(ci)
    tier = tier_label(conf)
    risk = compute_risk_score(edge=vr.edge, confidence=conf, tier=tier)
    s_cfg = get_settings()
    units = suggest_units(tier=tier, edge=vr.edge, kelly_fraction=vr.kelly)
    stake = units * s_cfg.unit_size

    gate = final_gate(
        edge=vr.edge, ev=vr.ev, confidence=conf, tier=tier,
        suggested_units=units, risk_score=risk,
    )
    status = "proposed" if gate.approved else "rejected"

    rationale = {
        "model_prob": round(model_prob, 4),
        "fair_prob": round(fair_prob, 4),
        "market_prob": round(vr.p_market, 4) if hasattr(vr, "p_market") else None,
        "edge": round(vr.edge, 4),
        "ev": round(vr.ev, 4),
        "gate_reason": gate.reason,
        "hit_rate": {"total": hr.total, "hits": hr.hits, "rate": round(hr.rate, 3)} if hr.total > 0 else None,
        "expected_total": round(expected_total, 2),
    }

    rec = Recommendation(
        game_id=game.id, sport="MLB", market=market, side=side, line=line,
        price_american=quote.price_american,
        model_prob=round(model_prob, 6), market_prob=round(fair_prob, 6),
        edge=round(vr.edge, 6), ev=round(vr.ev, 6),
        kelly_fraction=round(vr.kelly, 6),
        suggested_units=round(units, 2), suggested_stake=round(stake, 2),
        confidence=conf, tier=tier, risk_score=risk,
        status=status, model_version=_MODEL_VERSION,
        rationale_json=rationale, created_at_utc=now,
    )
    return rec, gate.approved
```

- [ ] **Step 4: Replace the single-market loop with multi-market emission**

In `src/sbx/pipelines/recommend_mlb.py`, replace the body of the `for idx, ((g, g_dto), fs) in enumerate(zip(valid_games, all_feats)):` loop (lines ~106-171) with:

```python
        for idx, ((g, g_dto), fs) in enumerate(zip(valid_games, all_feats)):
            result.total_evaluated += 1
            odds = odds_map.get(g_dto.ext_id or "", [])
            now = datetime.now(tz=timezone.utc)
            expected_total = float(total_preds[idx])

            # Moneyline home/away
            ml_home_q = next((o for o in odds if o.market == "moneyline" and o.side == "home"), None)
            ml_away_q = next((o for o in odds if o.market == "moneyline" and o.side == "away"), None)
            if ml_home_q and ml_away_q:
                home_prob = float(ml_probs[idx])
                home_impl = american_to_implied(ml_home_q.price_american)
                away_impl = american_to_implied(ml_away_q.price_american)
                fair_home, fair_away = devig_two_way(home_impl, away_impl)
                for side, mp, fp, q in [
                    ("home", home_prob, fair_home, ml_home_q),
                    ("away", 1.0 - home_prob, fair_away, ml_away_q),
                ]:
                    rec, approved = _build_rec(
                        game=g, market="moneyline", side=side, line=None,
                        model_prob=mp, fair_prob=fp, quote=q,
                        expected_total=expected_total, now=now,
                    )
                    s.add(rec)
                    if approved: result.approved += 1
                    else: result.rejected += 1

            # Totals over/under — pick a line from available odds
            tot_over_q = next((o for o in odds if o.market == "total" and o.side == "over"), None)
            tot_under_q = next((o for o in odds if o.market == "total" and o.side == "under"), None)
            if tot_over_q and tot_under_q and tot_over_q.line is not None:
                line = float(tot_over_q.line)
                ou = totals_model.predict_over_under(X_tot[idx:idx+1], line)[0]
                p_over, p_under = float(ou[0]), float(ou[1])
                over_impl = american_to_implied(tot_over_q.price_american)
                under_impl = american_to_implied(tot_under_q.price_american)
                fair_over, fair_under = devig_two_way(over_impl, under_impl)
                for side, mp, fp, q in [
                    ("over", p_over, fair_over, tot_over_q),
                    ("under", p_under, fair_under, tot_under_q),
                ]:
                    rec, approved = _build_rec(
                        game=g, market="total", side=side, line=line,
                        model_prob=mp, fair_prob=fp, quote=q,
                        expected_total=expected_total, now=now,
                    )
                    s.add(rec)
                    if approved: result.approved += 1
                    else: result.rejected += 1
```

- [ ] **Step 5: Run the new test plus existing recommend tests**

Run: `.venv/Scripts/pytest tests/unit/test_recommend_multi_market.py tests/unit/ -k recommend -v`
Expected: PASS — new multi-market test green, existing recommend tests still green.

- [ ] **Step 6: Run the full suite to check for regressions**

Run: `.venv/Scripts/pytest -q`
Expected: all green (may have more recs in existing fixture-based tests — update any that hard-code rec counts if they break).

- [ ] **Step 7: Commit**

```bash
git add src/sbx/pipelines/recommend_mlb.py tests/unit/test_recommend_multi_market.py
git commit -m "feat(pipelines): emit ML home/away + totals over/under recs"
```

---

### Task 3: Seed static correlation table

**Files:**
- Create: `data/static/mlb_correlation.yaml`

**Why:** Independence-based parlay joint probability overstates truth when legs are correlated (e.g., home ML and home runline). A pairwise correlation table encodes these known relationships.

- [ ] **Step 1: Create the YAML**

Create `data/static/mlb_correlation.yaml`:

```yaml
# Pairwise correlation for parlay leg independence adjustment.
# Key is "market_side" pair (order-independent, lexicographic).
# Values are in [-1, 1]; only listed pairs are nonzero. Missing pair = 0.
# Intra-game pairs are all captured here; inter-game pairs default to 0.
pairs:
  # Same game moneyline/total common correlations
  - a: moneyline_home
    b: total_over
    rho: 0.10
  - a: moneyline_home
    b: total_under
    rho: -0.10
  - a: moneyline_away
    b: total_over
    rho: 0.10
  - a: moneyline_away
    b: total_under
    rho: -0.10
  # Same-sided ML and total: home ML + over correlates mildly
  - a: moneyline_home
    b: moneyline_away
    rho: -1.00
  - a: total_over
    b: total_under
    rho: -1.00
```

- [ ] **Step 2: Verify YAML loads cleanly**

Run: `.venv/Scripts/python -c "import yaml; print(yaml.safe_load(open('data/static/mlb_correlation.yaml', encoding='utf8'))['pairs'][:2])"`
Expected: prints the first 2 pair dicts without error.

- [ ] **Step 3: Commit**

```bash
git add data/static/mlb_correlation.yaml
git commit -m "data(static): seed MLB parlay correlation table"
```

---

### Task 4: Correlation module — loader + pairwise lookup

**Files:**
- Create: `src/sbx/parlay/__init__.py`
- Create: `src/sbx/parlay/correlation.py`
- Test: `tests/unit/test_parlay_correlation.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_correlation.py`:

```python
from sbx.parlay.correlation import CorrelationTable, leg_key


def test_leg_key_is_order_independent():
    assert leg_key("moneyline", "home") == "moneyline_home"


def test_correlation_lookup_symmetric():
    t = CorrelationTable.load_default()
    rho_ab = t.rho("moneyline", "home", "total", "over")
    rho_ba = t.rho("total", "over", "moneyline", "home")
    assert rho_ab == rho_ba


def test_correlation_unknown_pair_is_zero():
    t = CorrelationTable.load_default()
    assert t.rho("moneyline", "home", "runline", "home") == 0.0


def test_correlation_mutually_exclusive_is_negative_one():
    t = CorrelationTable.load_default()
    assert t.rho("moneyline", "home", "moneyline", "away") == -1.0


def test_correlation_adjusts_joint_probability():
    """Independence product gets penalised when legs are positively correlated."""
    from sbx.parlay.correlation import adjust_joint_probability
    legs = [("moneyline", "home"), ("total", "over")]
    probs = [0.60, 0.55]
    t = CorrelationTable.load_default()
    adjusted = adjust_joint_probability(probs, legs, t)
    independence = 0.60 * 0.55
    # Positive correlation → adjusted joint should be higher than independence for
    # same-direction legs but bounded by the lower of the two marginals.
    assert independence <= adjusted <= min(probs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_correlation.py -v`
Expected: FAIL — `ModuleNotFoundError: sbx.parlay`.

- [ ] **Step 3: Create the module**

Create `src/sbx/parlay/__init__.py` with a single newline.

Create `src/sbx/parlay/correlation.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import yaml


def leg_key(market: str, side: str) -> str:
    return f"{market}_{side}"


@dataclass(frozen=True)
class CorrelationTable:
    pairs: dict[tuple[str, str], float]

    @classmethod
    def load(cls, path: Path) -> "CorrelationTable":
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        pairs: dict[tuple[str, str], float] = {}
        for entry in data.get("pairs", []):
            a, b = entry["a"], entry["b"]
            rho = float(entry["rho"])
            key = tuple(sorted([a, b]))
            pairs[key] = rho
        return cls(pairs=pairs)

    @classmethod
    def load_default(cls) -> "CorrelationTable":
        return cls.load(Path("data/static/mlb_correlation.yaml"))

    def rho(self, m1: str, s1: str, m2: str, s2: str) -> float:
        k1, k2 = leg_key(m1, s1), leg_key(m2, s2)
        key = tuple(sorted([k1, k2]))
        return self.pairs.get(key, 0.0)


def adjust_joint_probability(
    probs: Sequence[float],
    legs: Sequence[tuple[str, str]],
    table: CorrelationTable,
) -> float:
    """Adjust independence joint probability using pairwise correlations.

    For two correlated binary outcomes:
        P(A∩B) = P(A)*P(B) + rho * sqrt(P(A)*(1-P(A))*P(B)*(1-P(B)))

    For N>2 legs we compose pairwise: start from independence product, then add
    the pairwise covariance terms. Result is clipped to [0, min(probs)] so it
    never exceeds the tightest marginal.
    """
    if not probs:
        return 0.0
    base = 1.0
    for p in probs:
        base *= p
    bonus = 0.0
    for i in range(len(probs)):
        for j in range(i + 1, len(probs)):
            pi, pj = probs[i], probs[j]
            rho = table.rho(legs[i][0], legs[i][1], legs[j][0], legs[j][1])
            if rho == 0.0:
                continue
            bonus += rho * ((pi * (1 - pi) * pj * (1 - pj)) ** 0.5)
    joint = base + bonus
    return max(0.0, min(joint, min(probs)))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_correlation.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/parlay/__init__.py src/sbx/parlay/correlation.py tests/unit/test_parlay_correlation.py
git commit -m "feat(parlay): correlation table loader + pairwise joint-prob adjustment"
```

---

### Task 5: Parlay builder — template-based combinations

**Files:**
- Create: `src/sbx/parlay/builder.py`
- Test: `tests/unit/test_parlay_builder.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_builder.py`:

```python
from sbx.parlay.builder import build_parlays, LegCandidate, ParlayTemplate
from sbx.parlay.correlation import CorrelationTable


def _leg(game_id, market, side, prob, price, tier, conf):
    return LegCandidate(
        recommendation_id=game_id * 10 + hash((market, side)) % 7,
        game_id=game_id, market=market, side=side, line=None,
        model_prob=prob, price_american=price, tier=tier, confidence=conf,
    )


def test_conservative_template_two_legs_all_high():
    legs = [
        _leg(1, "moneyline", "home", 0.65, -150, "High", 72),
        _leg(2, "moneyline", "home", 0.62, -140, "High", 70),
        _leg(3, "total", "over", 0.58, -110, "Moderate", 55),
    ]
    table = CorrelationTable(pairs={})
    parlays = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=table)
    assert len(parlays) == 1  # only the two Highs combine under conservative
    p = parlays[0]
    assert p.template == "conservative"
    assert p.num_legs == 2
    assert set(l.game_id for l in p.legs) == {1, 2}


def test_no_duplicate_game_in_one_parlay():
    legs = [
        _leg(1, "moneyline", "home", 0.65, -150, "High", 72),
        _leg(1, "total", "over", 0.58, -110, "High", 70),
        _leg(2, "moneyline", "home", 0.62, -140, "High", 71),
    ]
    table = CorrelationTable(pairs={})
    parlays = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=table)
    for p in parlays:
        assert len(set(l.game_id for l in p.legs)) == p.num_legs


def test_joint_prob_uses_correlation_table():
    legs = [
        _leg(1, "moneyline", "home", 0.60, -150, "High", 72),
        _leg(2, "total", "over", 0.55, -110, "High", 70),
    ]
    # Zero correlation: joint = independence
    zero = CorrelationTable(pairs={})
    zero_parlay = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=zero)[0]
    assert abs(zero_parlay.joint_prob - 0.60 * 0.55) < 1e-6


def test_payout_is_product_of_decimal_prices():
    from sbx.edge.odds import american_to_decimal
    legs = [
        _leg(1, "moneyline", "home", 0.65, -150, "High", 72),
        _leg(2, "moneyline", "home", 0.62, -140, "High", 70),
    ]
    parlays = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=CorrelationTable(pairs={}))
    expected = american_to_decimal(-150) * american_to_decimal(-140)
    assert abs(parlays[0].payout_decimal - expected) < 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_builder.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement the builder**

Create `src/sbx/parlay/builder.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations
from typing import Iterable

from sbx.edge.odds import american_to_decimal
from sbx.parlay.correlation import CorrelationTable, adjust_joint_probability


class ParlayTemplate(str, Enum):
    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"


@dataclass(frozen=True)
class LegCandidate:
    recommendation_id: int
    game_id: int
    market: str
    side: str
    line: float | None
    model_prob: float
    price_american: int
    tier: str
    confidence: float


@dataclass
class ParlayCandidate:
    template: str
    num_legs: int
    joint_prob: float
    market_joint_prob: float
    corr_adjustment: float
    payout_decimal: float
    ev: float
    confidence: float
    legs: list[LegCandidate] = field(default_factory=list)


TEMPLATE_SPECS = {
    ParlayTemplate.CONSERVATIVE: {"num_legs": (2, 2), "allowed_tiers": {"High", "Very High"}, "max_payout": 6.0},
    ParlayTemplate.BALANCED:     {"num_legs": (2, 3), "allowed_tiers": {"Moderate", "High", "Very High"}, "max_payout": 10.0},
    ParlayTemplate.AGGRESSIVE:   {"num_legs": (3, 4), "allowed_tiers": {"Moderate", "High", "Very High"}, "max_payout": 25.0},
}


def _eligible_legs(legs: Iterable[LegCandidate], allowed_tiers: set[str]) -> list[LegCandidate]:
    return [l for l in legs if l.tier in allowed_tiers]


def _unique_games(combo: tuple[LegCandidate, ...]) -> bool:
    return len({l.game_id for l in combo}) == len(combo)


def _assemble(combo: tuple[LegCandidate, ...], template: ParlayTemplate, table: CorrelationTable) -> ParlayCandidate:
    legs = list(combo)
    probs = [l.model_prob for l in legs]
    leg_pairs = [(l.market, l.side) for l in legs]
    market_probs_indep = 1.0
    for l in legs:
        dec = american_to_decimal(l.price_american)
        market_probs_indep /= dec  # implied market prob = 1/decimal odds
    joint = adjust_joint_probability(probs, leg_pairs, table)
    independence = 1.0
    for p in probs:
        independence *= p
    payout = 1.0
    for l in legs:
        payout *= american_to_decimal(l.price_american)
    ev = joint * (payout - 1.0) - (1.0 - joint)
    confidence = sum(l.confidence for l in legs) / len(legs)
    return ParlayCandidate(
        template=template.value,
        num_legs=len(legs),
        joint_prob=joint,
        market_joint_prob=market_probs_indep,
        corr_adjustment=joint - independence,
        payout_decimal=payout,
        ev=ev,
        confidence=confidence,
        legs=legs,
    )


def build_parlays(
    legs: Iterable[LegCandidate],
    *,
    templates: Iterable[ParlayTemplate],
    table: CorrelationTable,
) -> list[ParlayCandidate]:
    legs = list(legs)
    out: list[ParlayCandidate] = []
    for tpl in templates:
        spec = TEMPLATE_SPECS[tpl]
        pool = _eligible_legs(legs, spec["allowed_tiers"])
        lo, hi = spec["num_legs"]
        for n in range(lo, hi + 1):
            for combo in combinations(pool, n):
                if not _unique_games(combo):
                    continue
                candidate = _assemble(combo, tpl, table)
                if candidate.payout_decimal > spec["max_payout"]:
                    continue
                out.append(candidate)
    return out
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_builder.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/parlay/builder.py tests/unit/test_parlay_builder.py
git commit -m "feat(parlay): template-based builder with correlation-adjusted joint prob"
```

---

### Task 6: Filter — rejection rules

**Files:**
- Create: `src/sbx/parlay/filter.py`
- Test: `tests/unit/test_parlay_filter.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_filter.py`:

```python
from sbx.parlay.builder import LegCandidate, ParlayCandidate
from sbx.parlay.correlation import CorrelationTable
from sbx.parlay.filter import apply_filters, FilterConfig


def _legc(*, template="balanced", num_legs=2, joint=0.30, payout=4.0, ev=0.0, legs=None):
    return ParlayCandidate(
        template=template, num_legs=num_legs, joint_prob=joint,
        market_joint_prob=joint, corr_adjustment=0.0, payout_decimal=payout,
        ev=ev, confidence=60.0, legs=legs or [],
    )


def _leg(gid, m, s):
    return LegCandidate(
        recommendation_id=gid, game_id=gid, market=m, side=s, line=None,
        model_prob=0.6, price_american=-150, tier="High", confidence=70,
    )


def test_filter_rejects_below_min_joint_ev():
    legs = [_leg(1, "moneyline", "home"), _leg(2, "moneyline", "home")]
    ok = _legc(ev=0.05, legs=legs)
    bad = _legc(ev=-0.02, legs=legs)
    kept = apply_filters([ok, bad], cfg=FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35), table=CorrelationTable(pairs={}))
    assert ok in kept and bad not in kept


def test_filter_rejects_high_pairwise_correlation():
    """If any pairwise rho exceeds threshold, reject."""
    legs = [_leg(1, "moneyline", "home"), _leg(2, "total", "over")]
    corr = CorrelationTable(pairs={("moneyline_home", "total_over"): 0.50})
    p = _legc(ev=0.10, legs=legs)
    kept = apply_filters([p], cfg=FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35), table=corr)
    assert kept == []


def test_filter_keeps_when_corr_below_threshold():
    legs = [_leg(1, "moneyline", "home"), _leg(2, "total", "over")]
    corr = CorrelationTable(pairs={("moneyline_home", "total_over"): 0.10})
    p = _legc(ev=0.10, legs=legs)
    kept = apply_filters([p], cfg=FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35), table=corr)
    assert kept == [p]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_filter.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement the filter**

Create `src/sbx/parlay/filter.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from sbx.parlay.builder import ParlayCandidate
from sbx.parlay.correlation import CorrelationTable


@dataclass(frozen=True)
class FilterConfig:
    min_joint_ev: float
    max_pairwise_corr: float


def _max_pairwise_corr(candidate: ParlayCandidate, table: CorrelationTable) -> float:
    legs = candidate.legs
    max_rho = 0.0
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            rho = abs(table.rho(legs[i].market, legs[i].side, legs[j].market, legs[j].side))
            if rho > max_rho:
                max_rho = rho
    return max_rho


def apply_filters(
    candidates: Iterable[ParlayCandidate],
    *,
    cfg: FilterConfig,
    table: CorrelationTable,
) -> list[ParlayCandidate]:
    kept: list[ParlayCandidate] = []
    for c in candidates:
        if c.ev < cfg.min_joint_ev:
            continue
        if _max_pairwise_corr(c, table) > cfg.max_pairwise_corr:
            continue
        kept.append(c)
    return kept
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_filter.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/parlay/filter.py tests/unit/test_parlay_filter.py
git commit -m "feat(parlay): filter — EV threshold and max pairwise correlation rejection"
```

---

### Task 7: Parlay stake sizing via halved ladder

**Files:**
- Modify: `src/sbx/risk/units.py:5`
- Test: `tests/unit/test_parlay_units.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_units.py`:

```python
from sbx.risk.units import parlay_units


def test_parlay_units_halve_straight_by_default():
    # High tier straight = 1.5 u, parlay = 1.5 * 0.5 = 0.75 u
    assert parlay_units(tier="High", edge=0.03) == 0.75


def test_parlay_units_pass_tier_is_zero():
    assert parlay_units(tier="Pass", edge=0.0) == 0.0


def test_parlay_units_honors_env_factor(monkeypatch):
    monkeypatch.setenv("SBX_PARLAY_UNIT_FACTOR", "0.4")
    from sbx.core.config import get_settings
    get_settings.cache_clear()
    # High tier straight = 1.5, * 0.4 = 0.6
    assert parlay_units(tier="High", edge=0.03) == 0.6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_units.py -v`
Expected: FAIL — `ImportError: cannot import name 'parlay_units'`.

- [ ] **Step 3: Add parlay_units to risk/units.py**

In `src/sbx/risk/units.py`, append after the existing `suggest_units` function:

```python
def parlay_units(*, tier: str, edge: float = 0.0) -> float:
    """Halved-ladder stake size for parlays.

    Parlay variance is higher than straight-bet variance, so stakes are a
    fraction (default 0.5) of the straight-bet tier units. Kelly is not
    applied — joint Kelly is fragile for small N.
    """
    s = get_settings()
    base = tier_units(tier, edge)
    return round(base * s.parlay_unit_factor, 4)
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_units.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/risk/units.py tests/unit/test_parlay_units.py
git commit -m "feat(risk): parlay_units halved-ladder stake helper"
```

---

### Task 8: Repo helper — upsert_parlay + load candidate legs

**Files:**
- Modify: `src/sbx/data/repo.py` (append at end of file)
- Test: `tests/unit/test_repo_parlay.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_repo_parlay.py`:

```python
from datetime import datetime, timezone, date
from sbx.data.db import reset_engine_for_tests, migrate, session_scope
from sbx.data.schema import Game, Recommendation
from sbx.data.repo import list_approved_recs_for_date, insert_parlay
from sbx.parlay.builder import LegCandidate, ParlayCandidate


def test_list_approved_recs_for_date(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'p.db'}")
    reset_engine_for_tests()
    migrate()
    with session_scope() as s:
        g = Game(sport="MLB", home_team="NYY", away_team="BOS",
                 start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc),
                 status="scheduled", source="mock")
        s.add(g); s.flush()
        now = datetime.now(tz=timezone.utc)
        for status in ["proposed", "rejected", "proposed"]:
            s.add(Recommendation(
                game_id=g.id, sport="MLB", market="moneyline", side="home",
                price_american=-150, model_prob=0.6, market_prob=0.55,
                edge=0.05, ev=0.02, kelly_fraction=0.05,
                suggested_units=1.5, suggested_stake=15.0, confidence=72,
                tier="High", risk_score=0.3, status=status,
                model_version="test", created_at_utc=now,
            ))

    with session_scope() as s:
        recs = list_approved_recs_for_date(s, date(2026, 4, 17), sport="MLB")
    assert len(recs) == 2  # only the two "proposed"


def test_insert_parlay_persists_with_legs(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'q.db'}")
    reset_engine_for_tests()
    migrate()
    now = datetime.now(tz=timezone.utc)

    # Seed two approved recs on two games
    with session_scope() as s:
        rec_ids = []
        for i in range(2):
            g = Game(sport="MLB", home_team=f"A{i}", away_team=f"B{i}",
                     start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc),
                     status="scheduled", source="mock")
            s.add(g); s.flush()
            r = Recommendation(
                game_id=g.id, sport="MLB", market="moneyline", side="home",
                price_american=-150, model_prob=0.6, market_prob=0.55,
                edge=0.05, ev=0.02, kelly_fraction=0.05,
                suggested_units=1.5, suggested_stake=15.0, confidence=72,
                tier="High", risk_score=0.3, status="proposed",
                model_version="test", created_at_utc=now,
            )
            s.add(r); s.flush()
            rec_ids.append((r.id, g.id))

    legs = [
        LegCandidate(recommendation_id=rec_ids[0][0], game_id=rec_ids[0][1],
                     market="moneyline", side="home", line=None, model_prob=0.6,
                     price_american=-150, tier="High", confidence=72),
        LegCandidate(recommendation_id=rec_ids[1][0], game_id=rec_ids[1][1],
                     market="moneyline", side="home", line=None, model_prob=0.62,
                     price_american=-140, tier="High", confidence=70),
    ]
    cand = ParlayCandidate(
        template="conservative", num_legs=2, joint_prob=0.37, market_joint_prob=0.35,
        corr_adjustment=0.0, payout_decimal=3.9, ev=0.44, confidence=71.0, legs=legs,
    )

    with session_scope() as s:
        pid = insert_parlay(s, candidate=cand, suggested_units=0.75,
                            suggested_stake=7.5, tier="High",
                            model_version="test", created_at_utc=now)

    assert pid is not None
    with session_scope() as s:
        from sbx.data.schema import Parlay, ParlayLeg
        p = s.query(Parlay).filter_by(id=pid).one()
        assert p.num_legs == 2
        assert p.template == "conservative"
        assert s.query(ParlayLeg).filter_by(parlay_id=pid).count() == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_repo_parlay.py -v`
Expected: FAIL — `ImportError: cannot import name 'list_approved_recs_for_date'` (or `insert_parlay`).

- [ ] **Step 3: Add repo helpers**

Append to `src/sbx/data/repo.py`:

```python
from datetime import date, datetime, time, timezone, timedelta

from sbx.data.schema import Parlay, ParlayLeg, Recommendation, Game


def list_approved_recs_for_date(session, on_date: date, sport: str = "MLB") -> list[Recommendation]:
    start = datetime.combine(on_date, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return list(
        session.query(Recommendation)
        .join(Game, Recommendation.game_id == Game.id)
        .filter(
            Recommendation.sport == sport,
            Recommendation.status == "proposed",
            Game.start_time_utc >= start,
            Game.start_time_utc < end,
        )
        .all()
    )


def insert_parlay(
    session,
    *,
    candidate,  # ParlayCandidate — avoid circular import
    suggested_units: float,
    suggested_stake: float,
    tier: str,
    model_version: str,
    created_at_utc: datetime,
) -> int:
    parlay = Parlay(
        sport="MLB",
        template=candidate.template,
        num_legs=candidate.num_legs,
        joint_prob=round(candidate.joint_prob, 6),
        market_joint_prob=round(candidate.market_joint_prob, 6),
        corr_adjustment=round(candidate.corr_adjustment, 6),
        payout_decimal=round(candidate.payout_decimal, 4),
        suggested_units=round(suggested_units, 4),
        suggested_stake=round(suggested_stake, 2),
        confidence=round(candidate.confidence, 2),
        tier=tier,
        status="proposed",
        model_version=model_version,
        created_at_utc=created_at_utc,
    )
    session.add(parlay)
    session.flush()
    for i, leg in enumerate(candidate.legs):
        session.add(ParlayLeg(
            parlay_id=parlay.id,
            recommendation_id=leg.recommendation_id,
            leg_order=i,
        ))
    session.flush()
    return parlay.id
```

If `src/sbx/data/repo.py` already has imports for `date`, `datetime`, etc., don't re-import — add only the missing symbols and the two functions.

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_repo_parlay.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/data/repo.py tests/unit/test_repo_parlay.py
git commit -m "feat(data): repo helpers to list approved recs and upsert parlays"
```

---

### Task 9: Parlay pipeline orchestrator

**Files:**
- Create: `src/sbx/pipelines/parlay_mlb.py`
- Test: `tests/unit/test_parlay_pipeline.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_pipeline.py`:

```python
from datetime import date
from sbx.data.db import reset_engine_for_tests, migrate, session_scope
from sbx.data.schema import Parlay
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date


def test_parlay_pipeline_produces_parlays(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'pl.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    result = build_parlays_for_date(d)

    assert result.candidates_considered > 0
    assert result.parlays_persisted >= 0
    with session_scope() as s:
        count = s.query(Parlay).count()
    assert count == result.parlays_persisted
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_pipeline.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement the orchestrator**

Create `src/sbx/pipelines/parlay_mlb.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from sbx.core.config import get_settings
from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.repo import insert_parlay, list_approved_recs_for_date
from sbx.parlay.builder import LegCandidate, ParlayTemplate, build_parlays
from sbx.parlay.correlation import CorrelationTable
from sbx.parlay.filter import FilterConfig, apply_filters
from sbx.risk.units import parlay_units

log = get_logger(__name__)
_MODEL_VERSION = "wave2b-parlay-v1"


@dataclass
class ParlayPipelineResult:
    candidates_considered: int = 0
    filtered_out: int = 0
    parlays_persisted: int = 0
    errors: list[str] = field(default_factory=list)


def _tier_from_confidence(conf: float) -> str:
    s = get_settings()
    if conf >= s.tier_very_high: return "Very High"
    if conf >= s.tier_high:      return "High"
    if conf >= s.tier_moderate:  return "Moderate"
    if conf >= s.tier_low:       return "Low"
    return "Pass"


def build_parlays_for_date(on_date: date) -> ParlayPipelineResult:
    result = ParlayPipelineResult()
    s_cfg = get_settings()
    table = CorrelationTable.load_default()
    now = datetime.now(tz=timezone.utc)

    with session_scope() as s:
        recs = list_approved_recs_for_date(s, on_date, sport="MLB")
        if not recs:
            log.info("parlay_no_recs", date=on_date.isoformat())
            return result

        legs = [
            LegCandidate(
                recommendation_id=r.id, game_id=r.game_id,
                market=r.market, side=r.side, line=r.line,
                model_prob=r.model_prob, price_american=r.price_american,
                tier=r.tier, confidence=r.confidence,
            )
            for r in recs
        ]

        candidates = build_parlays(
            legs,
            templates=[ParlayTemplate.CONSERVATIVE, ParlayTemplate.BALANCED, ParlayTemplate.AGGRESSIVE],
            table=table,
        )
        result.candidates_considered = len(candidates)

        cfg = FilterConfig(
            min_joint_ev=s_cfg.parlay_min_joint_ev,
            max_pairwise_corr=s_cfg.parlay_max_pairwise_corr,
        )
        kept = apply_filters(candidates, cfg=cfg, table=table)
        result.filtered_out = len(candidates) - len(kept)

        for cand in kept:
            tier = _tier_from_confidence(cand.confidence)
            units = parlay_units(tier=tier, edge=max(0.0, cand.ev))
            if units <= 0:
                result.filtered_out += 1
                continue
            stake = units * s_cfg.unit_size
            insert_parlay(
                s, candidate=cand,
                suggested_units=units,
                suggested_stake=stake,
                tier=tier,
                model_version=_MODEL_VERSION,
                created_at_utc=now,
            )
            result.parlays_persisted += 1

    log.info(
        "parlay_pipeline_complete",
        considered=result.candidates_considered,
        filtered=result.filtered_out,
        persisted=result.parlays_persisted,
    )
    return result
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_pipeline.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/pipelines/parlay_mlb.py tests/unit/test_parlay_pipeline.py
git commit -m "feat(pipelines): MLB parlay orchestrator — build, filter, persist"
```

---

### Task 10: CLI integration — extend `recommend` and add `history parlays`

**Files:**
- Modify: `src/sbx/cli/app.py` (extend `recommend` command, add `history` subcommand family)
- Test: `tests/integration/test_cli_parlay.py`

- [ ] **Step 1: Write failing test**

Create `tests/integration/test_cli_parlay.py`:

```python
from sbx.cli.app import app
from typer.testing import CliRunner


def test_recommend_also_builds_parlays(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'c.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.data.db import reset_engine_for_tests
    reset_engine_for_tests()

    runner = CliRunner()
    r = runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    assert r.exit_code == 0, r.stdout
    r = runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    assert r.exit_code == 0, r.stdout
    assert "parlays" in r.stdout.lower() or "parlay" in r.stdout.lower()


def test_history_parlays_lists_proposed(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'h.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.data.db import reset_engine_for_tests
    reset_engine_for_tests()

    runner = CliRunner()
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    r = runner.invoke(app, ["history", "parlays", "--last", "10"])
    assert r.exit_code == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/integration/test_cli_parlay.py -v`
Expected: FAIL — recommend doesn't build parlays yet; `history` subcommand doesn't exist.

- [ ] **Step 3: Wire parlay generation into `recommend`**

In `src/sbx/cli/app.py`, open the `recommend` callback. After the existing `recommend_mlb_day(d)` call and its console output, add:

```python
    from sbx.pipelines.parlay_mlb import build_parlays_for_date
    console.print(f"Building parlays for {d}...")
    pr = build_parlays_for_date(d)
    console.print(
        f"[green]Parlays:[/] {pr.parlays_persisted} persisted "
        f"({pr.candidates_considered} considered, {pr.filtered_out} filtered)."
    )
```

- [ ] **Step 4: Add `history parlays` subcommand**

In `src/sbx/cli/app.py`, add (near the bottom, above `if __name__ == "__main__":` if present):

```python
history_app = typer.Typer(help="Browse historical data.")
app.add_typer(history_app, name="history")


@history_app.command("parlays")
def history_parlays(last: int = typer.Option(20, "--last", help="Show last N parlays")) -> None:
    """Show recent parlays (newest first)."""
    _setup()
    from sbx.data.db import session_scope
    from sbx.data.schema import Parlay
    with session_scope() as s:
        rows = (
            s.query(Parlay)
            .order_by(Parlay.created_at_utc.desc())
            .limit(last)
            .all()
        )
        if not rows:
            console.print("No parlays yet.")
            return
        for p in rows:
            console.print(
                f"#{p.id}  {p.template:<12} legs={p.num_legs}  "
                f"joint={p.joint_prob:.3f}  payout={p.payout_decimal:.2f}  "
                f"tier={p.tier}  units={p.suggested_units:.2f}  "
                f"status={p.status}  result={p.result or '—'}"
            )
```

- [ ] **Step 5: Run tests**

Run: `.venv/Scripts/pytest tests/integration/test_cli_parlay.py -v`
Expected: PASS (2 tests).

- [ ] **Step 6: Commit**

```bash
git add src/sbx/cli/app.py tests/integration/test_cli_parlay.py
git commit -m "feat(cli): parlay generation in recommend + history parlays subcommand"
```

---

### Task 11: Reporting — parlay board in daily formatter

**Files:**
- Modify: `src/sbx/reporting/formatter.py`
- Test: `tests/unit/test_formatter_parlay.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_formatter_parlay.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_formatter_parlay.py -v`
Expected: FAIL — `ImportError: cannot import name 'format_parlay_board'`.

- [ ] **Step 3: Add the formatter**

Append to `src/sbx/reporting/formatter.py`:

```python
def format_parlay_board(parlays: list, *, rec_lookup: dict[int, object]) -> str:
    """Render a plain-text parlay board. One group per template."""
    if not parlays:
        return "PARLAY BOARD\n────────────────────────────────────────\n  (no parlays)\n"
    lines = ["PARLAY BOARD", "─" * 40]
    by_template: dict[str, list] = {}
    for p in parlays:
        by_template.setdefault(p.template, []).append(p)
    for tpl, group in by_template.items():
        lines.append(f"[{tpl}]")
        for p in sorted(group, key=lambda x: -x.confidence):
            legs_desc = []
            for leg in sorted(p.legs, key=lambda l: l.leg_order):
                rec = rec_lookup.get(leg.recommendation_id)
                if rec is None:
                    legs_desc.append(f"rec#{leg.recommendation_id}")
                else:
                    legs_desc.append(f"{rec.market} {rec.side}")
            lines.append(
                f"  #{p.id}  {p.suggested_units:.2f} u   "
                f"joint={p.joint_prob:.3f}  payout={p.payout_decimal:.2f}  "
                f"tier={p.tier}  {' + '.join(legs_desc)}"
            )
    return "\n".join(lines) + "\n"
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_formatter_parlay.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/reporting/formatter.py tests/unit/test_formatter_parlay.py
git commit -m "feat(reporting): parlay board formatter"
```

---

### Task 12: Full integration smoke test

**Files:**
- Create: `tests/integration/test_parlay_end_to_end.py`

- [ ] **Step 1: Write the test**

Create `tests/integration/test_parlay_end_to_end.py`:

```python
from datetime import date
from sbx.data.db import reset_engine_for_tests, migrate, session_scope
from sbx.data.schema import Parlay, ParlayLeg, Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date


def test_end_to_end_ingest_recommend_parlay(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'e2e.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    rr = recommend_mlb_day(d)
    assert rr.approved > 0

    pr = build_parlays_for_date(d)
    assert pr.candidates_considered > 0

    with session_scope() as s:
        parlays = s.query(Parlay).all()
        legs = s.query(ParlayLeg).all()
        # every leg references a valid rec
        rec_ids = {r.id for r in s.query(Recommendation).all()}
        for leg in legs:
            assert leg.recommendation_id in rec_ids
        for p in parlays:
            assert p.num_legs == sum(1 for l in legs if l.parlay_id == p.id)
            assert 0.0 <= p.joint_prob <= 1.0
            assert p.payout_decimal > 1.0
            assert p.suggested_units > 0
```

- [ ] **Step 2: Run the full suite**

Run: `.venv/Scripts/pytest -q`
Expected: all tests pass, including the new integration.

- [ ] **Step 3: Run the CLI manually to eyeball output**

Run:
```
.venv/Scripts/python -m sbx.cli.app ingest --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app recommend --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app history parlays --last 10
```
Expected: recommend now prints a "Parlays: N persisted …" line, and `history parlays` lists rows.

- [ ] **Step 4: Commit**

```bash
git add tests/integration/test_parlay_end_to_end.py
git commit -m "test(integration): parlay end-to-end — ingest → recommend → parlay"
```

---

## Out of Scope (follow-up plans)

- **Same-game parlays (SGP):** require a joint run-distribution from the Poisson totals model plus an ML joint — separate design.
- **Runline recommendations:** the current recommend pipeline doesn't emit runline; add as its own plan once we have a spread model.
- **Parlay grading:** grading leg-level results into parlay `result` + `realized_units` belongs in Wave 2c (it builds on this wave's persistence).
- **Parlay evaluation metrics in the `evaluate` report:** placeholder already exists; activate once grading lands.
