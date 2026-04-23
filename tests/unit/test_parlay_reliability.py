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
        _p(0.35, "hit", status="settled"),
        _p(0.35, "hit", status="proposed"),  # not settled — should be ignored
        _p(0.35, None, status="settled"),     # graded as unsettled — should be ignored
    ]
    bins = parlay_reliability_curve(parlays, n_bins=10)
    bucket = next(b for b in bins if round(b.bin_lower, 1) == 0.3)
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
