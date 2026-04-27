# Wave 2d: Parlay Calibration Curve + ROI Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the parlay evaluation story by adding (a) a reliability curve keyed on `joint_prob` buckets, and (b) parlay ROI aggregates (flat and tiered). Both flow through `build_evaluation_report`, render in `format_evaluation_text`, and persist into `EvaluationRun.metrics_json` so historical runs capture parlay performance.

**Architecture:** Two new pure functions in `parlay_metrics.py` — `parlay_reliability_curve` and `parlay_roi_flat` / `parlay_roi_tiered`. Four new fields on `EvaluationReport`. Formatter adds two new sections (calibration bars + ROI table). `build_evaluation_report` computes both and stashes the parlay ROI numbers into `metrics_json` for trend analysis across runs.

**Tech Stack:** Python 3.12, SQLAlchemy 2.x (JSON column, no schema changes), pytest, Typer.

**Scope guardrails:**
- No new DB columns — parlay calibration bins and parlay ROI go into `EvaluationRun.metrics_json`. `CalibrationPoint` rows stay reserved for the straight-bet curve so the existing schema and dashboards keep working.
- No new CLI commands. All output flows through existing `evaluate`.
- Parlay ROI uses `realized_payout - suggested_stake` for flat, and `realized_units` (already computed by Wave 2c's grader) for tiered.

---

### Task 1: `parlay_reliability_curve` — pure function

**Files:**
- Modify: `src/sbx/evaluation/parlay_metrics.py`
- Test: `tests/unit/test_parlay_reliability.py`

**Why:** Mirror the straight-bet `reliability_curve` but bin by `joint_prob` (the correlation-adjusted model probability of all legs hitting). A well-calibrated parlay model should show `mean_observed ≈ mean_predicted` per bin.

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_reliability.py`:

```python
from sbx.evaluation.parlay_metrics import parlay_reliability_curve


def _p(joint_prob: float, result: str, status: str = "settled") -> dict:
    return {"joint_prob": joint_prob, "result": result, "status": status}


def test_empty_parlays_returns_ten_empty_bins():
    bins = parlay_reliability_curve([], n_bins=10)
    assert len(bins) == 10
    assert all(b.count == 0 for b in bins)


def test_single_hit_in_bin_reports_one_hundred_percent_observed():
    bins = parlay_reliability_curve([_p(0.25, "hit")], n_bins=10)
    # 0.25 falls in bin [0.2, 0.3)
    bucket = next(b for b in bins if b.bin_lower == 0.2)
    assert bucket.count == 1
    assert bucket.mean_observed == 1.0
    assert bucket.mean_predicted == 0.25


def test_only_settled_parlays_counted():
    parlays = [
        _p(0.3, "hit", status="settled"),
        _p(0.3, "hit", status="proposed"),  # not settled — should be ignored
        _p(0.3, None, status="settled"),     # graded as unsettled — should be ignored
    ]
    bins = parlay_reliability_curve(parlays, n_bins=10)
    bucket = next(b for b in bins if b.bin_lower == 0.3)
    assert bucket.count == 1


def test_push_and_void_treated_as_non_hits():
    # Push returns stake but isn't a "hit" for calibration purposes
    parlays = [
        _p(0.5, "hit"),
        _p(0.5, "push"),
        _p(0.5, "void"),
        _p(0.5, "miss"),
    ]
    bins = parlay_reliability_curve(parlays, n_bins=10)
    bucket = next(b for b in bins if b.bin_lower == 0.5)
    assert bucket.count == 4
    assert bucket.mean_observed == 0.25  # 1 of 4 is a hit


def test_upper_edge_goes_into_last_bin():
    bins = parlay_reliability_curve([_p(1.0, "hit")], n_bins=10)
    # 1.0 is inclusive upper bound of last bin [0.9, 1.0]
    bucket = bins[-1]
    assert bucket.count == 1
    assert bucket.bin_upper == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_reliability.py -v`
Expected: FAIL — `ImportError: cannot import name 'parlay_reliability_curve'`.

- [ ] **Step 3: Implement `parlay_reliability_curve`**

Append to `src/sbx/evaluation/parlay_metrics.py`:

```python
from sbx.evaluation.metrics import CalibrationBin


def parlay_reliability_curve(parlays: list[dict], n_bins: int = 10) -> list[CalibrationBin]:
    """Bin settled parlays by joint_prob and report hit frequency per bin.

    Mirrors reliability_curve for straight bets but uses joint_prob (the
    correlation-adjusted parlay probability). Only settled parlays count;
    hit = 1, everything else (miss/push/void) = 0.
    """
    settled = [p for p in parlays if p.get("status") == "settled" and p.get("result") is not None]
    bins: list[CalibrationBin] = []
    width = 1.0 / n_bins
    for i in range(n_bins):
        lo = i * width
        hi = (i + 1) * width
        in_bin = [
            p for p in settled
            if lo <= p["joint_prob"] < hi
            or (i == n_bins - 1 and p["joint_prob"] == hi)
        ]
        if not in_bin:
            bins.append(CalibrationBin(bin_lower=lo, bin_upper=hi,
                                        mean_predicted=0.0, mean_observed=0.0, count=0))
            continue
        mean_pred = sum(p["joint_prob"] for p in in_bin) / len(in_bin)
        mean_obs = sum(1.0 if p["result"] == "hit" else 0.0 for p in in_bin) / len(in_bin)
        bins.append(CalibrationBin(
            bin_lower=lo, bin_upper=hi,
            mean_predicted=round(mean_pred, 4),
            mean_observed=round(mean_obs, 4),
            count=len(in_bin),
        ))
    return bins
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_reliability.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/parlay_metrics.py tests/unit/test_parlay_reliability.py
git commit -m "feat(evaluation): parlay reliability curve keyed on joint_prob"
```

---

### Task 2: `parlay_roi_flat` + `parlay_roi_tiered` — pure functions

**Files:**
- Modify: `src/sbx/evaluation/parlay_metrics.py`
- Test: `tests/unit/test_parlay_roi.py`

**Why:** Give the user a single clean number for "are my parlays profitable." Flat treats every parlay as a 1u stake; tiered honors the suggested unit size that the builder computed.

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_roi.py`:

```python
from sbx.evaluation.parlay_metrics import parlay_roi_flat, parlay_roi_tiered


def _p(*, result: str, suggested_units: float = 0.75, suggested_stake: float = 7.5,
       realized_units: float = 0.0, realized_payout: float = 0.0,
       status: str = "settled") -> dict:
    return {
        "result": result, "status": status,
        "suggested_units": suggested_units, "suggested_stake": suggested_stake,
        "realized_units": realized_units, "realized_payout": realized_payout,
    }


def test_parlay_roi_flat_empty_is_zero():
    r = parlay_roi_flat([])
    assert r.total_staked == 0.0 and r.total_returned == 0.0 and r.roi_pct == 0.0


def test_parlay_roi_flat_one_hit_one_miss():
    # Flat: each parlay stakes 1.0u; hit returns (payout_decimal), miss returns 0.
    # We use realized_payout / suggested_stake as the per-unit return multiplier.
    parlays = [
        _p(result="hit", suggested_stake=10.0, realized_payout=39.0),   # 3.9x
        _p(result="miss", suggested_stake=10.0, realized_payout=0.0),
    ]
    r = parlay_roi_flat(parlays)
    assert r.total_staked == 2.0   # 2 parlays, 1u each
    assert r.total_returned == 3.9  # hit pays 3.9u flat, miss pays 0
    # ROI = (3.9 - 2.0) / 2.0 * 100 = 95.0
    assert r.roi_pct == 95.0


def test_parlay_roi_flat_push_returns_stake():
    parlays = [_p(result="push", suggested_stake=10.0, realized_payout=10.0)]
    r = parlay_roi_flat(parlays)
    assert r.total_staked == 1.0
    assert r.total_returned == 1.0   # stake back = 1u flat
    assert r.roi_pct == 0.0


def test_parlay_roi_tiered_uses_realized_units():
    # tiered ROI sums suggested_units (stake) and realized_units (profit).
    # Total returned = stake + profit.
    parlays = [
        _p(result="hit",  suggested_units=0.75, realized_units=2.175),  # 0.75 * (3.9 - 1)
        _p(result="miss", suggested_units=0.75, realized_units=-0.75),
    ]
    r = parlay_roi_tiered(parlays)
    assert r.total_staked == 1.5  # 0.75 + 0.75
    # returned = stake + sum(realized_units) = 1.5 + (2.175 - 0.75) = 2.925
    assert round(r.total_returned, 4) == 2.925
    # ROI = (2.925 - 1.5) / 1.5 * 100 = 95.0
    assert r.roi_pct == 95.0


def test_parlay_roi_skips_unsettled():
    parlays = [
        _p(result="hit", suggested_units=1.0, realized_units=2.9,
           suggested_stake=10.0, realized_payout=39.0),
        _p(result=None, status="proposed", suggested_units=1.0),
    ]
    rf = parlay_roi_flat(parlays)
    rt = parlay_roi_tiered(parlays)
    assert rf.total_staked == 1.0
    assert rt.total_staked == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_roi.py -v`
Expected: FAIL — `ImportError: cannot import name 'parlay_roi_flat'`.

- [ ] **Step 3: Implement helpers**

Append to `src/sbx/evaluation/parlay_metrics.py`:

```python
from sbx.evaluation.metrics import RoiResult


def parlay_roi_flat(parlays: list[dict]) -> RoiResult:
    """Each settled parlay stakes 1.0u. Return is realized_payout / suggested_stake.

    Treating the parlay as if you always bet 1u regardless of tier — this
    answers 'would my parlay picks be profitable at fixed stake?'.
    """
    settled = [p for p in parlays if p.get("status") == "settled"]
    if not settled:
        return RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    staked = float(len(settled))
    returned = 0.0
    for p in settled:
        stake = p.get("suggested_stake") or 0.0
        payout = p.get("realized_payout") or 0.0
        if stake > 0:
            returned += payout / stake  # normalize to 1u
    pct = ((returned - staked) / staked * 100) if staked > 0 else 0.0
    return RoiResult(total_staked=round(staked, 4), total_returned=round(returned, 4), roi_pct=round(pct, 2))


def parlay_roi_tiered(parlays: list[dict]) -> RoiResult:
    """Honors suggested_units. total_returned = stake + sum(realized_units)."""
    settled = [p for p in parlays if p.get("status") == "settled"]
    if not settled:
        return RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    staked = sum(p.get("suggested_units") or 0.0 for p in settled)
    profit = sum(p.get("realized_units") or 0.0 for p in settled)
    returned = staked + profit
    pct = ((returned - staked) / staked * 100) if staked > 0 else 0.0
    return RoiResult(total_staked=round(staked, 4), total_returned=round(returned, 4), roi_pct=round(pct, 2))
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_roi.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/parlay_metrics.py tests/unit/test_parlay_roi.py
git commit -m "feat(evaluation): parlay ROI — flat + tiered aggregates"
```

---

### Task 3: Wire calibration + ROI into `EvaluationReport` and `build_evaluation_report`

**Files:**
- Modify: `src/sbx/evaluation/report.py`
- Test: `tests/integration/test_evaluate_with_parlay_calibration_roi.py`

- [ ] **Step 1: Write failing test**

Create `tests/integration/test_evaluate_with_parlay_calibration_roi.py`:

```python
from datetime import date

import pytest

from sbx.data.db import migrate, reset_engine_for_tests
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


@pytest.mark.integration
def test_report_includes_parlay_calibration_and_roi(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'ev.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    build_parlays_for_date(d)
    ingest_results_mlb(d)

    report = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))

    # Calibration — should be 10 bins, at least one with count > 0
    assert len(report.parlay_calibration) == 10
    assert sum(b.count for b in report.parlay_calibration) > 0

    # ROI — both flavors populated
    assert report.parlay_roi_flat.total_staked > 0
    assert report.parlay_roi_tiered.total_staked > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/integration/test_evaluate_with_parlay_calibration_roi.py -v`
Expected: FAIL — `AttributeError: 'EvaluationReport' object has no attribute 'parlay_calibration'`.

- [ ] **Step 3: Add fields to `EvaluationReport`**

In `src/sbx/evaluation/report.py`, find the `EvaluationReport` dataclass:

```python
@dataclass
class EvaluationReport:
    date_from: date
    date_to: date
    grade_result: GradeResult
    brier: float
    hit_rates: list[HitRateRow]
    roi_flat: RoiResult
    roi_tiered: RoiResult
    calibration: list[CalibrationBin]
    parlay_hit_rates: list[ParlayHitRateRow] = field(default_factory=list)
    parlay_payouts: list[ParlayPayoutRow] = field(default_factory=list)
    parlay_probs: list[ParlayProbRow] = field(default_factory=list)
    parlay_corr_flags: list[CorrFlag] = field(default_factory=list)
```

Replace with:

```python
@dataclass
class EvaluationReport:
    date_from: date
    date_to: date
    grade_result: GradeResult
    brier: float
    hit_rates: list[HitRateRow]
    roi_flat: RoiResult
    roi_tiered: RoiResult
    calibration: list[CalibrationBin]
    parlay_hit_rates: list[ParlayHitRateRow] = field(default_factory=list)
    parlay_payouts: list[ParlayPayoutRow] = field(default_factory=list)
    parlay_probs: list[ParlayProbRow] = field(default_factory=list)
    parlay_corr_flags: list[CorrFlag] = field(default_factory=list)
    parlay_calibration: list[CalibrationBin] = field(default_factory=list)
    parlay_roi_flat: RoiResult = field(
        default_factory=lambda: RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    )
    parlay_roi_tiered: RoiResult = field(
        default_factory=lambda: RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    )
```

- [ ] **Step 4: Update parlay metrics imports in `report.py`**

In `src/sbx/evaluation/report.py`, find:

```python
from sbx.evaluation.parlay_metrics import (
    CorrFlag,
    ParlayHitRateRow,
    ParlayPayoutRow,
    ParlayProbRow,
    parlay_correlation_flags,
    parlay_hit_rate_by_legs,
    parlay_payout_analysis,
    parlay_prob_analysis,
)
```

Replace with:

```python
from sbx.evaluation.parlay_metrics import (
    CorrFlag,
    ParlayHitRateRow,
    ParlayPayoutRow,
    ParlayProbRow,
    parlay_correlation_flags,
    parlay_hit_rate_by_legs,
    parlay_payout_analysis,
    parlay_prob_analysis,
    parlay_reliability_curve,
    parlay_roi_flat,
    parlay_roi_tiered,
)
```

- [ ] **Step 5: Populate the parlay dict + compute metrics in `build_evaluation_report`**

In `src/sbx/evaluation/report.py`, find the parlay dict construction:

```python
        parlay_dicts = [
            {
                "id": p.id,
                "num_legs": p.num_legs,
                "template": p.template,
                "result": p.result,
                "status": p.status,
                "joint_prob": p.joint_prob,
                "market_joint_prob": p.market_joint_prob,
                "corr_adjustment": p.corr_adjustment,
                "payout_decimal": p.payout_decimal,
                "suggested_stake": p.suggested_stake,
                "realized_payout": p.realized_payout or 0.0,
            }
            for p in parlay_orm
        ]
```

Replace with (add `suggested_units` and `realized_units` needed by ROI helpers):

```python
        parlay_dicts = [
            {
                "id": p.id,
                "num_legs": p.num_legs,
                "template": p.template,
                "result": p.result,
                "status": p.status,
                "joint_prob": p.joint_prob,
                "market_joint_prob": p.market_joint_prob,
                "corr_adjustment": p.corr_adjustment,
                "payout_decimal": p.payout_decimal,
                "suggested_units": p.suggested_units,
                "suggested_stake": p.suggested_stake,
                "realized_units": p.realized_units or 0.0,
                "realized_payout": p.realized_payout or 0.0,
            }
            for p in parlay_orm
        ]
```

Then, right below the existing parlay metric computations:

```python
        p_hr = parlay_hit_rate_by_legs(parlay_dicts)
        p_pay = parlay_payout_analysis(parlay_dicts)
        p_prob = parlay_prob_analysis(parlay_dicts)
        p_corr = parlay_correlation_flags(parlay_dicts)
```

Append:

```python
        p_cal = parlay_reliability_curve(parlay_dicts, n_bins=10)
        p_rf = parlay_roi_flat(parlay_dicts)
        p_rt = parlay_roi_tiered(parlay_dicts)
```

- [ ] **Step 6: Return the new fields**

Still in `build_evaluation_report`, find the final `return EvaluationReport(...)` block:

```python
    return EvaluationReport(
        date_from=date_from,
        date_to=date_to,
        grade_result=gr,
        brier=b,
        hit_rates=hit_rates,
        roi_flat=rf,
        roi_tiered=rt,
        calibration=cal,
        parlay_hit_rates=p_hr,
        parlay_payouts=p_pay,
        parlay_probs=p_prob,
        parlay_corr_flags=p_corr,
    )
```

Replace with:

```python
    return EvaluationReport(
        date_from=date_from,
        date_to=date_to,
        grade_result=gr,
        brier=b,
        hit_rates=hit_rates,
        roi_flat=rf,
        roi_tiered=rt,
        calibration=cal,
        parlay_hit_rates=p_hr,
        parlay_payouts=p_pay,
        parlay_probs=p_prob,
        parlay_corr_flags=p_corr,
        parlay_calibration=p_cal,
        parlay_roi_flat=p_rf,
        parlay_roi_tiered=p_rt,
    )
```

- [ ] **Step 7: Run tests**

Run: `.venv/Scripts/pytest tests/integration/test_evaluate_with_parlay_calibration_roi.py -v`
Expected: PASS (1 test).

- [ ] **Step 8: Commit**

```bash
git add src/sbx/evaluation/report.py tests/integration/test_evaluate_with_parlay_calibration_roi.py
git commit -m "feat(evaluation): populate parlay calibration + ROI in report"
```

---

### Task 4: Persist parlay metrics to `EvaluationRun.metrics_json`

**Files:**
- Modify: `src/sbx/evaluation/report.py`
- Test: `tests/integration/test_evaluation_run_parlay_persistence.py`

**Why:** `metrics_json` already carries per-market/per-tier hit rates for historical trend analysis. Parlay ROI and calibration bins belong there too so we can chart parlay performance over model versions without re-running old data.

- [ ] **Step 1: Write failing test**

Create `tests/integration/test_evaluation_run_parlay_persistence.py`:

```python
from datetime import date

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import EvaluationRun
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


@pytest.mark.integration
def test_evaluation_run_persists_parlay_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'ev.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    build_parlays_for_date(d)
    ingest_results_mlb(d)

    build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))

    with session_scope() as s:
        run = s.query(EvaluationRun).order_by(EvaluationRun.id.desc()).first()
        assert run is not None
        mj = run.metrics_json
        assert "parlay_roi_flat" in mj
        assert "parlay_roi_tiered" in mj
        assert "parlay_calibration" in mj
        assert mj["parlay_roi_flat"]["total_staked"] > 0
        # Calibration — list of bins, each with the four standard keys
        cal = mj["parlay_calibration"]
        assert len(cal) == 10
        first_populated = next((b for b in cal if b["count"] > 0), None)
        assert first_populated is not None
        assert set(first_populated.keys()) == {"bin_lower", "bin_upper", "mean_predicted", "mean_observed", "count"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/integration/test_evaluation_run_parlay_persistence.py -v`
Expected: FAIL — `"parlay_roi_flat" in mj` assertion fails, since `metrics_json` currently only carries market/tier hit rates.

- [ ] **Step 3: Write parlay metrics into `metrics_json`**

In `src/sbx/evaluation/report.py`, find the `metrics_json={...}` block inside `EvaluationRun(...)`:

```python
            metrics_json={
                "hit_rates_market": [{"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate} for r in hr_market],
                "hit_rates_tier": [{"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate} for r in hr_tier],
            },
```

Replace with:

```python
            metrics_json={
                "hit_rates_market": [{"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate} for r in hr_market],
                "hit_rates_tier": [{"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate} for r in hr_tier],
                "parlay_roi_flat": {
                    "total_staked": p_rf.total_staked,
                    "total_returned": p_rf.total_returned,
                    "roi_pct": p_rf.roi_pct,
                },
                "parlay_roi_tiered": {
                    "total_staked": p_rt.total_staked,
                    "total_returned": p_rt.total_returned,
                    "roi_pct": p_rt.roi_pct,
                },
                "parlay_calibration": [
                    {
                        "bin_lower": b.bin_lower,
                        "bin_upper": b.bin_upper,
                        "mean_predicted": b.mean_predicted,
                        "mean_observed": b.mean_observed,
                        "count": b.count,
                    }
                    for b in p_cal
                ],
                "parlay_hit_rates": [
                    {"num_legs": r.num_legs, "total": r.total, "hits": r.hits, "rate": r.rate}
                    for r in p_hr
                ],
            },
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/integration/test_evaluation_run_parlay_persistence.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/report.py tests/integration/test_evaluation_run_parlay_persistence.py
git commit -m "feat(evaluation): persist parlay ROI + calibration in metrics_json"
```

---

### Task 5: Render parlay calibration + ROI in `format_evaluation_text`

**Files:**
- Modify: `src/sbx/reporting/formatter.py`
- Test: `tests/unit/test_formatter_parlay_calibration_roi.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_formatter_parlay_calibration_roi.py`:

```python
from datetime import date

from sbx.evaluation.grader import GradeResult
from sbx.evaluation.metrics import CalibrationBin, RoiResult
from sbx.evaluation.parlay_metrics import ParlayHitRateRow
from sbx.evaluation.report import EvaluationReport
from sbx.reporting.formatter import format_evaluation_text


def _report_with_parlay_roi_and_cal() -> EvaluationReport:
    cal = [
        CalibrationBin(bin_lower=0.0, bin_upper=0.1, mean_predicted=0.05, mean_observed=0.20, count=5),
        CalibrationBin(bin_lower=0.1, bin_upper=0.2, mean_predicted=0.0, mean_observed=0.0, count=0),
        CalibrationBin(bin_lower=0.9, bin_upper=1.0, mean_predicted=0.95, mean_observed=0.80, count=3),
    ]
    return EvaluationReport(
        date_from=date(2026, 4, 17),
        date_to=date(2026, 4, 17),
        grade_result=GradeResult(total=10, hits=5, misses=5, pushes=0, voids=0),
        brier=0.24,
        hit_rates=[],
        roi_flat=RoiResult(total_staked=10.0, total_returned=11.0, roi_pct=10.0),
        roi_tiered=RoiResult(total_staked=10.0, total_returned=10.5, roi_pct=5.0),
        calibration=[],
        parlay_hit_rates=[ParlayHitRateRow(num_legs=2, total=10, hits=3, rate=0.30)],
        parlay_calibration=cal,
        parlay_roi_flat=RoiResult(total_staked=8.0, total_returned=12.5, roi_pct=56.25),
        parlay_roi_tiered=RoiResult(total_staked=6.0, total_returned=7.2, roi_pct=20.0),
    )


def test_formatter_renders_parlay_roi_block():
    out = format_evaluation_text(_report_with_parlay_roi_and_cal())
    assert "PARLAY ROI" in out
    assert "+56.25" in out or "+56.2" in out   # flat
    assert "+20.0" in out                       # tiered


def test_formatter_renders_parlay_calibration_block():
    out = format_evaluation_text(_report_with_parlay_roi_and_cal())
    assert "PARLAY RELIABILITY" in out
    # Should skip empty bin (count=0) and render populated bins
    assert "5%" in out or "0.05" in out
    assert "95%" in out or "0.95" in out


def test_formatter_hides_parlay_roi_when_no_stake():
    report = _report_with_parlay_roi_and_cal()
    report.parlay_roi_flat = RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    report.parlay_roi_tiered = RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    out = format_evaluation_text(report)
    assert "PARLAY ROI" not in out


def test_formatter_hides_parlay_calibration_when_all_empty():
    report = _report_with_parlay_roi_and_cal()
    report.parlay_calibration = [
        CalibrationBin(bin_lower=i / 10, bin_upper=(i + 1) / 10,
                       mean_predicted=0.0, mean_observed=0.0, count=0)
        for i in range(10)
    ]
    out = format_evaluation_text(report)
    assert "PARLAY RELIABILITY" not in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_formatter_parlay_calibration_roi.py -v`
Expected: FAIL — `PARLAY ROI` and `PARLAY RELIABILITY` sections don't exist yet.

- [ ] **Step 3: Add the two new sections to `format_evaluation_text`**

In `src/sbx/reporting/formatter.py`, find this block (which currently ends the parlay rendering):

```python
    if report.parlay_corr_flags:
        lines.append("  CORRELATION FLAGS")
        lines.append(f"  {'─'*40}")
        for f in report.parlay_corr_flags:
            lines.append(f"  parlay #{f.parlay_id}  rho_adj={f.corr_adjustment:+.2f}  "
                         f"{f.result}  — {f.note}")
        lines.append("")

    if not (report.parlay_hit_rates or report.parlay_payouts or
            report.parlay_probs or report.parlay_corr_flags):
        lines.append("  PARLAYS: no graded parlays in range")
        lines.append("")
```

Replace with (adds two new sections before the empty-fallback and includes them in the "anything rendered?" check):

```python
    if report.parlay_corr_flags:
        lines.append("  CORRELATION FLAGS")
        lines.append(f"  {'─'*40}")
        for f in report.parlay_corr_flags:
            lines.append(f"  parlay #{f.parlay_id}  rho_adj={f.corr_adjustment:+.2f}  "
                         f"{f.result}  — {f.note}")
        lines.append("")

    if report.parlay_roi_flat.total_staked > 0 or report.parlay_roi_tiered.total_staked > 0:
        lines.append("  PARLAY ROI")
        lines.append(f"  {'─'*40}")
        prf = report.parlay_roi_flat
        prt = report.parlay_roi_tiered
        lines.append(
            f"  Flat (1u):   {prf.roi_pct:+.2f}%  "
            f"({prf.total_staked:.1f}u staked → {prf.total_returned:.1f}u returned)"
        )
        lines.append(
            f"  Tiered:      {prt.roi_pct:+.2f}%  "
            f"({prt.total_staked:.1f}u staked → {prt.total_returned:.1f}u returned)"
        )
        lines.append("")

    if any(b.count > 0 for b in report.parlay_calibration):
        lines.append("  PARLAY RELIABILITY CURVE")
        lines.append(f"  {'─'*40}")
        for b in report.parlay_calibration:
            if b.count == 0:
                continue
            bar_len = int(b.mean_observed * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            lines.append(
                f"  {b.bin_lower:.2f}-{b.bin_upper:.2f}  {bar}  "
                f"{b.mean_predicted:.0%} pred / {b.mean_observed:.0%} obs (n={b.count})"
            )
        lines.append("")

    if not (report.parlay_hit_rates or report.parlay_payouts or
            report.parlay_probs or report.parlay_corr_flags or
            report.parlay_roi_flat.total_staked > 0 or
            any(b.count > 0 for b in report.parlay_calibration)):
        lines.append("  PARLAYS: no graded parlays in range")
        lines.append("")
```

- [ ] **Step 4: Run the formatter tests**

Run: `.venv/Scripts/pytest tests/unit/test_formatter_parlay_calibration_roi.py tests/unit/test_formatter_parlay_metrics.py tests/unit/test_formatter_parlay.py -v`
Expected: PASS (all tests — new 4 plus prior 5 still green).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/reporting/formatter.py tests/unit/test_formatter_parlay_calibration_roi.py
git commit -m "feat(reporting): render parlay ROI + reliability curve"
```

---

### Task 6: End-to-end integration + manual eyeball

**Files:**
- Create: `tests/integration/test_parlay_calibration_roi_end_to_end.py`

- [ ] **Step 1: Write the integration test**

Create `tests/integration/test_parlay_calibration_roi_end_to_end.py`:

```python
from datetime import date

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import EvaluationRun
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_evaluation_text


@pytest.mark.integration
def test_parlay_calibration_roi_full_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'e2e2d.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    build_parlays_for_date(d)
    ingest_results_mlb(d)

    report = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))

    # Report fields populated
    assert len(report.parlay_calibration) == 10
    assert sum(b.count for b in report.parlay_calibration) > 0
    assert report.parlay_roi_flat.total_staked > 0
    assert report.parlay_roi_tiered.total_staked > 0

    # Persisted to metrics_json
    with session_scope() as s:
        run = s.query(EvaluationRun).order_by(EvaluationRun.id.desc()).first()
        assert run.metrics_json["parlay_roi_flat"]["total_staked"] > 0
        assert len(run.metrics_json["parlay_calibration"]) == 10

    # Rendered in text
    text = format_evaluation_text(report)
    assert "PARLAY ROI" in text
    assert "PARLAY RELIABILITY" in text
    assert "PARLAY HIT RATE" in text
```

- [ ] **Step 2: Run the full suite**

Run: `.venv/Scripts/pytest -q`
Expected: all green (169 previous + 16 new ≈ 185).

- [ ] **Step 3: Manual eyeball via CLI**

Run:
```
.venv/Scripts/python -m sbx.cli.app ingest --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app recommend --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app results --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app grade --from 2026-04-17 --to 2026-04-17
.venv/Scripts/python -m sbx.cli.app evaluate --from 2026-04-16 --to 2026-04-19
```
Expected output from `evaluate` should include:
- `PARLAY ROI` block with `Flat (1u):` and `Tiered:` rows
- `PARLAY RELIABILITY CURVE` block with populated bar-chart rows
- Existing `PARLAY HIT RATE BY LEGS`, `PARLAY PAYOUT BY TEMPLATE`, `PARLAY PROB GAP BY TEMPLATE × LEGS` sections still present

- [ ] **Step 4: Commit**

```bash
git add tests/integration/test_parlay_calibration_roi_end_to_end.py
git commit -m "test(integration): parlay calibration + ROI end-to-end"
```

---

## Out of Scope (follow-up waves)

- **Wave 2e — `sbx ask` / `sbx chat`:** interactive pick Q&A via Ollama (already on the roadmap per user memory).
- **Drift detection / retraining triggers:** comparing parlay ROI + calibration shift across `model_version` to alert on regression — requires policy design and is a separate wave.
- **Partial push handling (leg-drop recompute):** if a leg pushes, many books drop it and recompute payout. Wave 2c treats any push as parlay push. A future wave can add book-specific leg-drop behavior.
- **Parlay Brier score:** Brier is well-defined on parlays using `joint_prob`, but it's redundant once the reliability curve is in place. Add if a concrete consumer appears.
