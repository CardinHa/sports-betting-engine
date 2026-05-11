"""MLB model historical backtest.

Simulates what the recommendation pipeline would have done on the test set,
scoring against actual results.  No look-ahead: walk-forward split matches
the one used during training.

Outputs:
  - Calibration table (predicted prob bucket -> actual win rate)
  - Hit rate at different edge thresholds
  - Totals RMSE vs market line
  - Simulated P&L assuming Kelly-fraction staking
  - Overall model summary

Usage:
    uv run python scripts/backtest_mlb.py --model mlb-lgbm-v1
    uv run python scripts/backtest_mlb.py --model mlb-lgbm-v1 --min-edge 0.03
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np

from sbx.train.walk_forward import (
    _build_matrix,
    _FEATURE_KEYS,
    load_training_data,
    walk_forward_split,
)
from sbx.edge.odds import american_to_decimal
from sbx.edge.value import disciplined_no_bet_reason, shrink_to_market
from datetime import date


_MODELS_DIR = Path("models")
_ASSUMED_ML_PRICE = -110    # hypothetical market price for both moneyline sides
_KELLY_FRACTION = 0.25      # quarter-Kelly staking
_MAX_STAKE = 3.0             # cap per bet in units


def _payout_multiplier(price: int) -> float:
    if price < 0:
        return 100 / abs(price)
    return price / 100


def _kelly_stake(edge: float, win_prob: float, price: int, fraction: float = _KELLY_FRACTION) -> float:
    payout = _payout_multiplier(price)
    lose_prob = 1.0 - win_prob
    kelly = (win_prob * payout - lose_prob) / payout
    return max(0.0, min(fraction * kelly, _MAX_STAKE))


def _max_drawdown(cum_pnl: list[float]) -> float:
    if not cum_pnl:
        return 0.0
    peak = cum_pnl[0]
    max_dd = 0.0
    for v in cum_pnl:
        peak = max(peak, v)
        max_dd = max(max_dd, peak - v)
    return max_dd


def run_backtest(model_version: str, min_edge: float = 0.0) -> None:
    model_dir = _MODELS_DIR / model_version
    ml_pkl = model_dir / "moneyline.pkl"
    tot_pkl = model_dir / "totals.pkl"

    if not ml_pkl.exists():
        print(f"Moneyline artifact not found: {ml_pkl}")
        sys.exit(1)

    meta_path = model_dir / "metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)

    with open(ml_pkl, "rb") as f:
        ml_artifact = pickle.load(f)
    with open(tot_pkl, "rb") as f:
        tot_artifact = pickle.load(f)

    ml_model = ml_artifact["model"]
    calibrator = ml_artifact["calibrator"]
    medians = ml_artifact["medians"]
    tot_model = tot_artifact["model"]

    # Use the same date range as training
    date_from_str = meta.get("train_end_date", "2021-04-01")
    date_from = date(2015, 1, 1)  # broad range; walk_forward_split will produce consistent test split
    date_to = date(2026, 12, 31)

    print(f"\nLoading test data for {model_version}...")
    rows = load_training_data(date_from, date_to)
    if not rows:
        print("No training data found. Run `sbx backfill` first.")
        sys.exit(1)

    ds = walk_forward_split(rows)
    test_rows = ds.test_rows

    print(
        f"Test set: {len(test_rows)} games "
        f"({test_rows[0]['start_time_utc'].date()} -> {test_rows[-1]['start_time_utc'].date()})"
    )

    X_test = _build_matrix(test_rows, _FEATURE_KEYS, medians)
    y_ml_test = np.array([r["home_win"] for r in test_rows], dtype=np.float32)
    y_tot_test = np.array([r["total_runs"] for r in test_rows], dtype=np.float32)

    raw_ml = ml_model.predict(X_test)
    cal_ml = np.clip(calibrator.predict(raw_ml), 0.10, 0.90)
    tot_preds = np.clip(tot_model.predict(X_test), 0.1, 30.0)

    fair_prob = 0.5  # devigged -110/-110 market
    edges = cal_ml - fair_prob

    # -----------------------------------------------------------------------
    # 1. Calibration table — moneyline
    # -----------------------------------------------------------------------
    print("\n-- Calibration (moneyline: predicted vs actual home-win rate) ---")
    print(f"{'Bucket':>14}  {'Predicted':>9}  {'Actual':>7}  {'N':>5}  {'Gap':>7}")
    bins = np.linspace(0.10, 0.90, 9)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (cal_ml >= lo) & (cal_ml < hi)
        n = int(mask.sum())
        if n < 5:
            continue
        mean_pred = float(cal_ml[mask].mean())
        mean_obs = float(y_ml_test[mask].mean())
        gap = mean_obs - mean_pred
        bar = "#" * int(n / 10) + f" n={n}"
        print(f"[{lo:.2f},{hi:.2f})  {mean_pred:8.3f}   {mean_obs:6.3f}  {n:5d}  {gap:+.3f}  {bar}")

    # -----------------------------------------------------------------------
    # 2. Hit rate by edge threshold
    # -----------------------------------------------------------------------
    print("\n-- Hit rate by edge threshold (vs hypothetical -110 market) -----")
    print(f"{'Min edge':>9}  {'Bets':>5}  {'Hit%':>6}  {'Flat ROI':>9}")
    for thresh in [0.00, 0.02, 0.03, 0.05, 0.07, 0.10]:
        mask = edges >= thresh
        n = int(mask.sum())
        if n == 0:
            continue
        hits = int(y_ml_test[mask].sum())
        hit_rate = hits / n
        payout = _payout_multiplier(_ASSUMED_ML_PRICE)
        flat_roi = (hits * payout - (n - hits)) / n
        print(f"  edge>={thresh:.2f}  {n:5d}  {hit_rate:5.1%}  {flat_roi:+.3f}u/bet")

    # -----------------------------------------------------------------------
    # 3. Totals RMSE
    # -----------------------------------------------------------------------
    tot_rmse = float(np.sqrt(np.mean((tot_preds - y_tot_test) ** 2)))
    tot_mae = float(np.mean(np.abs(tot_preds - y_tot_test)))
    print(f"\n-- Totals regression summary ------------------------------------")
    print(f"  RMSE: {tot_rmse:.4f} runs")
    print(f"  MAE:  {tot_mae:.4f} runs")
    print(f"  Pred mean: {tot_preds.mean():.2f}  Actual mean: {y_tot_test.mean():.2f}")

    # -----------------------------------------------------------------------
    # 4. Kelly P&L simulation
    # -----------------------------------------------------------------------
    print(f"\n-- Kelly P&L simulation (1/4-Kelly, cap {_MAX_STAKE}u, edge>={min_edge:.2f}) --")
    total_staked = 0.0
    total_pnl = 0.0
    n_bets = 0
    cum_pnl: list[float] = []

    for prob, edge, won in zip(cal_ml, edges, y_ml_test):
        if edge < min_edge:
            cum_pnl.append(total_pnl)
            continue
        stake = _kelly_stake(float(edge), float(prob), _ASSUMED_ML_PRICE)
        payout = _payout_multiplier(_ASSUMED_ML_PRICE)
        pnl = stake * payout if won else -stake
        total_staked += stake
        total_pnl += pnl
        n_bets += 1
        cum_pnl.append(total_pnl)

    if n_bets:
        roi_pct = total_pnl / total_staked * 100 if total_staked else 0
        max_dd = _max_drawdown(cum_pnl)
        print(f"  Bets: {n_bets}  Staked: {total_staked:.1f}u  P&L: {total_pnl:+.2f}u  ROI: {roi_pct:+.1f}%")
        print(f"  Max drawdown: {max_dd:.2f}u")
    else:
        print(f"  No bets meet edge>={min_edge:.2f}")

    # -----------------------------------------------------------------------
    # 5. Disciplined gate replay
    # -----------------------------------------------------------------------
    print(f"\n-- Disciplined gate replay (assumed -110/-110 market, fair=0.476) ---")
    # Devigged -110/-110: implied = 110/210 ≈ 0.524 per side → fair = 0.5 exactly after devig
    _FAIR = 0.476   # 1/2.1 ≈ -110 implied
    _ASSUMED_PRICE = -110
    _ASSUMED_DEC = american_to_decimal(_ASSUMED_PRICE)
    gate_passed = []
    gate_failed = []
    for i, (prob, won) in enumerate(zip(cal_ml, y_ml_test)):
        shrunk = shrink_to_market(float(prob), _FAIR, _ASSUMED_PRICE,
                                  w_longshot=0.25, w_dog=0.50, w_near=0.50, w_heavy_fav=0.65)
        edge_fair = shrunk - _FAIR
        from sbx.edge.value import expected_value
        ev = expected_value(shrunk, _ASSUMED_DEC)
        reason = disciplined_no_bet_reason(
            shrunk_prob=shrunk, fair_prob=_FAIR, edge_fair=edge_fair, ev=ev,
            confidence=60.0, price_american=_ASSUMED_PRICE, min_conf=50.0,
            edge_longshot=0.08, edge_dog=0.05, edge_near=0.025, edge_heavy_fav=0.025,
            ev_longshot=0.10, ev_dog=0.05, ev_near=0.0, ev_heavy_fav=0.0,
            max_ratio_longshot=1.35, max_ratio_dog=1.60,
            max_underdog_price=225, big_dog_min_edge=0.05,
        )
        (gate_failed if reason else gate_passed).append((prob, won, reason))

    n_pass = len(gate_passed)
    n_fail = len(gate_failed)
    print(f"  Passed gate: {n_pass} / {n_pass + n_fail} ({n_pass / max(n_pass + n_fail, 1):.1%})")
    if gate_passed:
        pass_probs = np.array([p for p, _, _ in gate_passed])
        pass_won = np.array([w for _, w, _ in gate_passed])
        pass_brier = float(np.mean((pass_probs - pass_won) ** 2))
        pass_hit = float(pass_won.mean())
        pass_pnl_flat = float(sum(
            _payout_multiplier(_ASSUMED_PRICE) if won else -1.0
            for _, won, _ in gate_passed
        ))
        pass_roi = pass_pnl_flat / n_pass
        print(f"  Gate-pass hit rate:  {pass_hit:.3f}  (expected ~0.50+)")
        print(f"  Gate-pass Brier:     {pass_brier:.4f}")
        print(f"  Gate-pass flat ROI:  {pass_roi:+.4f} u/bet  ({pass_pnl_flat:+.2f}u total)")

    if gate_failed:
        fail_reasons: dict[str, int] = {}
        for _, _, r in gate_failed:
            fail_reasons[r or "unknown"] = fail_reasons.get(r or "unknown", 0) + 1
        print("  Reject reasons:")
        for reason, count in sorted(fail_reasons.items(), key=lambda x: -x[1]):
            print(f"    {reason:<35} {count:5d}")

    # -----------------------------------------------------------------------
    # 6. Model summary
    # -----------------------------------------------------------------------
    brier = float(np.mean((cal_ml - y_ml_test) ** 2))
    print(f"\n-- Model summary -----------------------------------------------")
    print(f"  Model:      {model_version}")
    print(f"  Test games: {len(test_rows)}")
    print(f"  Brier:      {brier:.4f}  (baseline 0.25)")
    print(f"  Prob std:   {cal_ml.std():.4f}")
    print(f"  Label mean: {y_ml_test.mean():.3f}  (should be ~0.50)")
    print(f"  Feature count: {len(_FEATURE_KEYS)}")

    stored_ml = meta.get("moneyline_metrics", {})
    print(f"\n  Stored train metrics:")
    print(f"    n_train={stored_ml.get('n_train')}  n_val={stored_ml.get('n_val')}  n_test={stored_ml.get('n_test')}")
    print(f"    cal_brier={stored_ml.get('calibrated_brier')}  prob_std={stored_ml.get('calibrated_std')}")

    # -----------------------------------------------------------------------
    # 7. Feature importance
    # -----------------------------------------------------------------------
    print(f"\n-- Feature importance (gain) ------------------------------------")
    imp = ml_model.feature_importance(importance_type="gain")
    pairs = sorted(zip(_FEATURE_KEYS, imp), key=lambda x: -x[1])
    max_gain = max(imp) if max(imp) > 0 else 1
    for k, v in pairs[:15]:
        bar = "#" * int(v / max_gain * 30)
        print(f"  {k:<30} {v:>10.1f}  {bar}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLB model backtest on held-out test set")
    parser.add_argument("--model", default="mlb-lgbm-v1", help="Model version directory name")
    parser.add_argument("--min-edge", type=float, default=0.0, help="Minimum edge for Kelly P&L")
    args = parser.parse_args()
    run_backtest(args.model, min_edge=args.min_edge)
