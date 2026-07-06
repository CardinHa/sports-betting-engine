import pickle
import warnings

import numpy as np
import pytest

from sbx.models import registry as reg
from sbx.train.calibrate import IsotonicCalibrator


def _tiny_booster(objective="binary", num_class=None):
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 3)).astype(np.float32)
    if objective == "binary":
        y = (X[:, 0] + 0.2 * X[:, 1] > 0).astype(np.float32)
    elif objective == "regression":
        y = (5.0 + X[:, 0]).astype(np.float32)
    else:
        y = (rng.integers(0, num_class, size=60)).astype(np.int32)
    params = {"objective": objective, "verbosity": -1, "n_estimators": 5, "num_leaves": 7}
    if num_class:
        params["num_class"] = num_class
    ds = lgb.Dataset(X, label=y)
    return lgb.train(params, ds, num_boost_round=5)


def _fitted_calibrator() -> IsotonicCalibrator:
    rng = np.random.default_rng(1)
    raw = rng.uniform(0.1, 0.9, 100)
    labels = (rng.random(100) < raw).astype(int)
    cal = IsotonicCalibrator()
    cal.fit(raw, labels)
    return cal


@pytest.fixture(autouse=True)
def _isolated_models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(reg, "_MODELS_DIR", tmp_path / "models")
    yield


def test_save_and_load_moneyline_native_round_trip():
    model = _tiny_booster("binary")
    calibrator = _fitted_calibrator()
    medians = {"a": 1.0, "b": 2.0}
    feature_keys = ["a", "b", "c"]

    out_dir = reg.save_moneyline(
        "v1", model=model, calibrator=calibrator, medians=medians, feature_keys=feature_keys,
    )
    assert (out_dir / "moneyline_model.txt").exists()
    assert (out_dir / "moneyline_calibrator.json").exists()
    assert (out_dir / "moneyline_meta.json").exists()
    assert not (out_dir / "moneyline.pkl").exists()

    loaded = reg.load_moneyline("v1")
    assert loaded["medians"] == medians
    assert loaded["feature_keys"] == feature_keys

    raw = np.array([0.3, 0.5, 0.7])
    original_pred = calibrator.predict(raw)
    loaded_pred = loaded["calibrator"].predict(raw)
    assert loaded_pred == pytest.approx(original_pred, abs=1e-9)

    X = np.random.default_rng(2).standard_normal((5, 3)).astype(np.float32)
    assert model.predict(X) == pytest.approx(loaded["model"].predict(X), abs=1e-6)


def test_save_and_load_totals_native_round_trip():
    model = _tiny_booster("regression")
    medians = {"x": 3.0}
    feature_keys = ["x"]

    reg.save_totals("v1", model=model, medians=medians, feature_keys=feature_keys)
    loaded = reg.load_totals("v1")
    assert loaded["medians"] == medians
    assert loaded["feature_keys"] == feature_keys
    X = np.random.default_rng(3).standard_normal((4, 3)).astype(np.float32)
    assert model.predict(X) == pytest.approx(loaded["model"].predict(X), abs=1e-6)


def test_save_and_load_method_native_round_trip():
    model = _tiny_booster("multiclass", num_class=3)
    calibrators = [_fitted_calibrator() for _ in range(3)]
    medians = {"a": 1.0}
    feature_keys = ["a"]
    method_names = ["ko_tko", "sub", "dec"]

    reg.save_method(
        "v1", model=model, calibrators=calibrators, medians=medians,
        feature_keys=feature_keys, method_names=method_names,
    )
    loaded = reg.load_method("v1")
    assert loaded is not None
    assert loaded["method_names"] == method_names
    assert len(loaded["calibrators"]) == 3


def test_load_method_returns_none_when_absent():
    assert reg.load_method("nonexistent-version") is None


def test_load_moneyline_raises_model_not_found():
    with pytest.raises(reg.ModelNotFound):
        reg.load_moneyline("nonexistent-version")


def test_legacy_pickle_fallback_emits_deprecation_warning():
    out_dir = reg.artifact_dir("legacy-v1")
    out_dir.mkdir(parents=True)
    model = _tiny_booster("binary")
    calibrator = _fitted_calibrator()
    with open(out_dir / "moneyline.pkl", "wb") as f:
        pickle.dump(
            {"model": model, "calibrator": calibrator, "medians": {}, "feature_keys": ["a"]}, f,
        )

    with pytest.warns(DeprecationWarning, match="legacy pickle"):
        loaded = reg.load_moneyline("legacy-v1")
    assert loaded["feature_keys"] == ["a"]


def test_migrate_artifact_dir_writes_native_alongside_pkl_without_deleting_it():
    out_dir = reg.artifact_dir("legacy-v2")
    out_dir.mkdir(parents=True)
    model = _tiny_booster("binary")
    calibrator = _fitted_calibrator()
    with open(out_dir / "moneyline.pkl", "wb") as f:
        pickle.dump(
            {"model": model, "calibrator": calibrator, "medians": {"a": 1.0}, "feature_keys": ["a"]}, f,
        )
    tot_model = _tiny_booster("regression")
    with open(out_dir / "totals.pkl", "wb") as f:
        pickle.dump({"model": tot_model, "medians": {"a": 1.0}, "feature_keys": ["a"]}, f)

    actions = reg.migrate_artifact_dir("legacy-v2")
    assert len(actions) == 2
    assert (out_dir / "moneyline.pkl").exists()  # not deleted
    assert (out_dir / "totals.pkl").exists()  # not deleted
    assert (out_dir / "moneyline_model.txt").exists()
    assert (out_dir / "totals_model.txt").exists()

    # Loading now prefers native and no longer warns.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        reg.load_moneyline("legacy-v2")
        reg.load_totals("legacy-v2")


def test_migrate_artifact_dir_is_idempotent():
    out_dir = reg.artifact_dir("legacy-v3")
    out_dir.mkdir(parents=True)
    model = _tiny_booster("binary")
    calibrator = _fitted_calibrator()
    with open(out_dir / "moneyline.pkl", "wb") as f:
        pickle.dump(
            {"model": model, "calibrator": calibrator, "medians": {}, "feature_keys": ["a"]}, f,
        )

    first = reg.migrate_artifact_dir("legacy-v3")
    assert len(first) == 1
    second = reg.migrate_artifact_dir("legacy-v3")
    assert second == []  # already migrated — nothing to do


def test_migrate_all_artifacts_scans_every_version_dir():
    for version in ("va", "vb"):
        out_dir = reg.artifact_dir(version)
        out_dir.mkdir(parents=True)
        model = _tiny_booster("binary")
        calibrator = _fitted_calibrator()
        with open(out_dir / "moneyline.pkl", "wb") as f:
            pickle.dump(
                {"model": model, "calibrator": calibrator, "medians": {}, "feature_keys": ["a"]}, f,
            )

    results = reg.migrate_all_artifacts()
    assert set(results.keys()) == {"va", "vb"}


def test_native_isotonic_calibrator_matches_sklearn_within_tolerance():
    cal = _fitted_calibrator()
    x = np.linspace(0.05, 0.95, 30)
    expected = cal.predict(x)

    native = reg.NativeIsotonicCalibrator.from_fitted(cal)
    actual = native.predict(x)
    assert actual == pytest.approx(expected, abs=1e-6)
