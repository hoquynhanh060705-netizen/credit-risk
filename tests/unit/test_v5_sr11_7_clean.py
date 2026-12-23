"""SPEC-V5-SR11-7-CLEAN-V1 / DEC-EXP-009: feature contract, monotone vector, early-stopping flag, Platt A > 0, monotonicity audit, parity.

All data is synthetic; the real V5 matrices and VALIDATION are not needed here.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from credit_risk.models import v5_sr11_7_clean as M
from credit_risk.models.dataset import DatasetMatrices, get_feature_metadata

REPO_ROOT = Path(__file__).resolve().parents[2]
META = get_feature_metadata(wave=4)
FEATURES = list(META.all_feature_columns)
V5_CONFIG = json.loads((REPO_ROOT / "models" / "challenger_v5" / "training_config_clean_3way.json").read_text(encoding="utf-8"))["lightgbm"]
X1, X2 = "d01_applprev_actualdpd_943P_sum", "cba_active_overdue_max"  # two of the 9 monotone features


def _frame(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {}
    for c in FEATURES:
        if c in META.categorical_columns:
            data[c] = pd.Categorical(rng.choice(["A", "B", "C"], n), categories=["A", "B", "C"])
        else:
            data[c] = rng.normal(size=n).astype(np.float32)
    x = pd.DataFrame(data)
    x.loc[rng.random(n) < 0.15, X1] = np.nan  # MNAR-style missing values
    logit = 1.5 * np.nan_to_num(x[X1].to_numpy(np.float64)) + 1.0 * x[X2].to_numpy(np.float64) - 2.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int32)
    return x, y


def _dataset() -> DatasetMatrices:
    (xf, yf), (xs, ys), (xv, yv) = _frame(4000, 1), _frame(1500, 2), _frame(1500, 3)
    ids = lambda n, base: pd.Series(np.arange(n) + base)  # noqa: E731
    dates = lambda n: pd.Series(["2019-01-01"] * n)  # noqa: E731
    return DatasetMatrices(
        X_fit=xf, y_fit=yf, case_ids_fit=ids(4000, 0), dates_fit=dates(4000), X_stop=xs, y_stop=ys, case_ids_stop=ids(1500, 10_000), dates_stop=dates(1500),
        X_val=xv, y_val=yv, case_ids_val=ids(1500, 20_000), dates_val=dates(1500), X_train_combined=xf, y_train_combined=yf,
        case_ids_train_combined=ids(4000, 0), category_vocabularies={c: ["A", "B", "C"] for c in META.categorical_columns},
        feature_names=FEATURES, release_id="GREL_SYNTH",
    )


def test_select_features_drops_exactly_the_five_tax_columns_and_keeps_order() -> None:
    kept = M.select_features(FEATURES)
    assert len(FEATURES) == 134 and len(kept) == 129
    assert not set(M.DROPPED_TAX5) & set(kept)
    assert kept == [c for c in FEATURES if c not in M.DROPPED_TAX5]


def test_select_features_fails_closed_when_a_tax_column_is_missing() -> None:
    with pytest.raises(ValueError, match="tax feature"):
        M.select_features([c for c in FEATURES if c != "tax_record_count"])


def test_monotone_vector_is_plus_one_on_exactly_the_nine_locked_features() -> None:
    kept = M.select_features(FEATURES)
    vec = M.build_monotone_vector(kept)
    assert len(vec) == 129 and sum(vec) == 9 and set(vec) == {0, 1}
    assert [c for c, v in zip(kept, vec) if v == 1] == [c for c in kept if c in M.MONOTONE_PLUS_ONE]
    for excluded in ("d01_applprev_actualdpd_943P_nonnull_count", "static_previous_rejected_credit_amount", "debt_service_ratio"):
        assert vec[kept.index(excluded)] == 0
    with pytest.raises(ValueError, match="monotone feature"):
        M.build_monotone_vector([c for c in kept if c != "cba_closed_overdue_max"])


def test_make_params_locks_v5_hyperparameters_and_method() -> None:
    cfg = M.make_params(V5_CONFIG, [0] * 129)
    assert cfg["monotone_constraints_method"] == "intermediate" and cfg["n_estimators"] == 400 and cfg["learning_rate"] == 0.04
    with pytest.raises(ValueError, match="differ from SPEC"):
        M.make_params({**V5_CONFIG, "learning_rate": 0.05}, [0] * 129)


def test_early_stopping_flag_is_false_when_best_plus_patience_does_not_fit_under_the_cap() -> None:
    """The old flag (best_iteration < cap) said True here although patience 30 can never fire within 6 rounds."""
    x, y = _frame(1200, 5)
    clf, info = M.fit_model(x[:800], y[:800], x[800:], y[800:], {"n_estimators": 6, "num_leaves": 4, "min_child_samples": 5, "verbosity": -1, "n_jobs": 1})
    assert info["iterations_run"] == 6 and info["early_stopping_triggered"] is False
    assert info["best_iteration"] <= info["iterations_run"]


def test_early_stopping_flag_is_true_when_the_booster_stops_before_the_cap() -> None:
    rng = np.random.default_rng(9)
    x = pd.DataFrame(rng.normal(size=(1500, 6)).astype(np.float32), columns=list("abcdef"))
    y = rng.integers(0, 2, 1500).astype(np.int32)  # pure noise: the stop-set Log-Loss only gets worse
    params = {"n_estimators": 300, "learning_rate": 0.3, "num_leaves": 16, "min_child_samples": 5, "verbosity": -1, "n_jobs": 1}
    _, info = M.fit_model(x[:1000], y[:1000], x[1000:], y[1000:], params, patience=3)
    assert info["early_stopping_triggered"] is True and info["iterations_run"] < 300
    assert info["iterations_run"] == info["best_iteration"] + 3


def test_platt_fit_requires_a_positive_slope() -> None:
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 2000)
    good = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.1, 2000), 0.01, 0.99)
    assert M.fit_platt(good, y).params["A"] > 0
    with pytest.raises(ValueError, match="not positive"):
        M.fit_platt(1.0 - good, y)  # anti-informative score would flip monotonicity


def _two_column_model(direction: int) -> tuple[lgb.LGBMClassifier, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(11)
    x = pd.DataFrame({X1: rng.normal(size=3000).astype(np.float32), "other": rng.normal(size=3000).astype(np.float32)})
    y = (rng.random(3000) < 1 / (1 + np.exp(-direction * 2.0 * x[X1].to_numpy()))).astype(np.int32)
    clf = lgb.LGBMClassifier(n_estimators=40, num_leaves=8, min_child_samples=20, monotone_constraints=[direction, 0],
                             monotone_constraints_method="intermediate", verbosity=-1, n_jobs=1).fit(x, y)
    return clf, x, y


def test_monotonicity_audit_reports_zero_violations_for_a_plus_one_model_and_skips_nan_rows() -> None:
    clf, x, y = _two_column_model(+1)
    x.loc[x.index[:300], X1] = np.nan
    predict = lambda f: clf.predict_proba(f)[:, 1]  # noqa: E731
    cal = M.fit_platt(predict(x), y)
    audit = M.monotonicity_audit(predict, cal, x, {X1: float(x[X1].quantile(0.99))}, features=(X1,))
    assert audit["violations_raw"] == 0 and audit["violations_calibrated"] == 0
    assert audit["pairs"] == (3000 - 300) * (len(M.PERTURB_DELTAS) + 1)  # non-null rows x (+1, +10, +100, P99)


def test_monotonicity_audit_detects_violations_for_a_decreasing_model() -> None:
    """Negative control: the audit must not be vacuous."""
    clf, x, y = _two_column_model(-1)
    predict = lambda f: clf.predict_proba(f)[:, 1]  # noqa: E731
    audit = M.monotonicity_audit(predict, _identity_calibrator(predict(x), y), x, {X1: float(x[X1].quantile(0.99))}, features=(X1,))
    assert audit["violations_raw"] > 0 and audit["violations_calibrated"] > 0


def _identity_calibrator(raw: np.ndarray, y: np.ndarray) -> M.ProbabilityCalibrator:
    cal = M.ProbabilityCalibrator("platt")
    cal.params, cal.is_fitted = {"method": "platt", "A": 1.0, "B": 0.0}, True
    return cal


def test_sample_rows_is_fixed_sorted_and_whole_for_small_splits() -> None:
    a, b = M.sample_rows(241_856), M.sample_rows(241_856)
    assert len(a) == 5000 and np.array_equal(a, b) and np.all(np.diff(a) > 0) and a.max() < 241_856
    assert np.array_equal(M.sample_rows(100), np.arange(100))


def test_model_str_roundtrip_is_exact_even_under_a_non_ascii_directory(tmp_path: Path) -> None:
    clf, x, _ = _two_column_model(+1)
    folder = tmp_path / "ĐA2"
    folder.mkdir()
    (folder / "model.txt").write_text(clf.booster_.model_to_string(), encoding="utf-8")
    reloaded = (folder / "model.txt").read_text(encoding="utf-8")
    parity = M.model_str_parity(reloaded, {"s": x}, {"s": clf.predict_proba(x)[:, 1]})
    assert parity["s"] < M.MODEL_STR_TOL


def test_manifest_check_is_fail_closed_on_spec_pins_and_test_rows() -> None:
    manifest = {"test_rows": 0, "categorical_vocabulary_file": "categorical_vocabulary_v2.json",
                "categorical_vocabulary_file_sha256": M.SPEC_INPUT_SHA256["categorical_vocabulary_v2.json"],
                "files": {k: {"sha256": v} for k, v in M.SPEC_INPUT_SHA256.items() if k.endswith(".parquet")}}
    M.check_manifest_against_spec(manifest)
    bad_sha = json.loads(json.dumps(manifest))
    bad_sha["files"]["X_validation_v2.parquet"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="X_validation_v2.parquet"):
        M.check_manifest_against_spec(bad_sha)
    with pytest.raises(ValueError, match="test_rows"):
        M.check_manifest_against_spec({**manifest, "test_rows": 1})
    real = json.loads((REPO_ROOT / "models" / "challenger_v5" / "matrix_manifest.json").read_text(encoding="utf-8"))
    M.check_manifest_against_spec(real)  # the locked manifest agrees with the spec pins


def test_end_to_end_on_synthetic_matrix_writes_the_seven_artifacts(tmp_path: Path, monkeypatch) -> None:
    small = {"n_estimators": 20, "min_child_samples": 20}
    monkeypatch.setattr(M, "V5_HYPERPARAMETERS", {**M.V5_HYPERPARAMETERS, **small})
    out = tmp_path / "sr11_7_clean"
    res = M.train_sr11_7_clean(_dataset(), {**V5_CONFIG, **small}, out)

    names = {p.name for p in out.iterdir()}
    assert names == {"model.txt", "feature_list.json", "monotone_constraints.json", "calibrator_params.json", "training_config.json",
                     "predictions_train_stop.parquet", "predictions_validation.parquet"}
    assert not list(out.rglob("*.pkl"))
    features = json.loads((out / "feature_list.json").read_text(encoding="utf-8"))
    assert len(features) == 129 and not set(M.DROPPED_TAX5) & set(features)
    mono = json.loads((out / "monotone_constraints.json").read_text(encoding="utf-8"))
    assert sum(mono["vector"]) == 9 and len(mono["vector"]) == 129 and mono["method"] == "intermediate" and "NaN" in mono["nan_note"]
    assert json.loads((out / "calibrator_params.json").read_text(encoding="utf-8"))["A"] > 0
    for sp, rows in (("train_stop", 1500), ("validation", 1500)):
        preds = pd.read_parquet(out / f"predictions_{sp}.parquet")
        assert list(preds.columns) == ["case_id", "raw_pd", "calibrated_pd"] and len(preds) == rows
        assert preds["calibrated_pd"].between(M.PROB_MIN, M.PROB_MAX).all()
    cfg = json.loads((out / "training_config.json").read_text(encoding="utf-8"))
    assert {"best_iteration", "iterations_run", "early_stopping_triggered"} <= set(cfg) and cfg["iterations_run"] <= 20
    assert res["gates"]["all_pass"], res["gates"]
    assert res["audits"]["validation"]["pairs"] > 0 and res["audits"]["train_stop"]["violations_raw"] == 0
