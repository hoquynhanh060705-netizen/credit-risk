"""Unit tests for Credit Risk Domain Stability Monitoring (PSI/CSI)."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.stability import (
    DomainStabilityMonitor,
    FeatureDistributionSpec,
    StabilityReport,
    StabilityThresholds,
    compute_psi,
    fit_distribution_spec,
)
from credit_risk.mlops.tracker import CreditRiskTracker


def test_compute_psi_identical_distributions() -> None:
    """Identical distributions must have PSI = 0.0."""
    baseline = [100, 200, 300, 400]
    target = [100, 200, 300, 400]
    psi_val, contributions = compute_psi(baseline, target)
    assert psi_val == 0.0
    assert all(c == 0.0 for c in contributions)


def test_compute_psi_zero_counts_handled() -> None:
    """Zero frequency bins must be smoothed by epsilon without producing inf or NaN."""
    baseline = [100, 200, 0, 50]
    target = [0, 150, 80, 50]
    psi_val, contributions = compute_psi(baseline, target, epsilon=1e-4)
    assert np.isfinite(psi_val)
    assert psi_val > 0.0
    assert len(contributions) == 4
    assert all(np.isfinite(c) for c in contributions)


@pytest.mark.parametrize(
    "b, t, eps, err_match",
    [
        ([], [], 1e-4, "matching"),
        ([1, 2], [1], 1e-4, "matching"),
        ([-1, 5], [2, 3], 1e-4, "non-negative"),
        ([0, 0], [1, 2], 1e-4, "cannot be zero"),
        ([1, 2], [1, 2], 0.0, "between 0 and 1"),
        ([1, 2], [1, 2], 1.5, "between 0 and 1"),
    ],
)
def test_compute_psi_validation_errors(b: list, t: list, eps: float, err_match: str) -> None:
    """Invalid count inputs must raise ValueError."""
    with pytest.raises(ValueError, match=err_match):
        compute_psi(b, t, epsilon=eps)


def test_stability_thresholds_classification() -> None:
    """Check standard banking risk classifications."""
    th = StabilityThresholds(warning=0.10, critical=0.25)
    assert th.classify(0.04) == "STABLE"
    assert th.classify(0.099) == "STABLE"
    assert th.classify(0.10) == "MODERATE_SHIFT"
    assert th.classify(0.249) == "MODERATE_SHIFT"
    assert th.classify(0.25) == "SIGNIFICANT_DRIFT"
    assert th.classify(0.85) == "SIGNIFICANT_DRIFT"


def test_fit_distribution_spec_numeric_and_constant() -> None:
    """Test fitting continuous, constant, and all-null features."""
    # 1. Normal numeric
    vals = [10.0, 20.0, 30.0, 40.0, 50.0, np.nan]
    spec = fit_distribution_spec(vals, feature_name="test_num", num_bins=4)
    assert spec.feature_type == "numeric"
    assert spec.baseline_missing_rate == pytest.approx(1 / 6)
    assert spec.baseline_median == 30.0
    assert "missing" in spec.bin_labels

    # 2. Constant numeric
    constant_vals = [5.0, 5.0, 5.0, 5.0]
    spec_const = fit_distribution_spec(constant_vals, feature_name="const_num")
    assert spec_const.feature_type == "numeric"
    assert spec_const.baseline_missing_rate == 0.0
    assert len(spec_const.bin_labels) == 2  # bin_1 + missing

    # 3. All-missing
    all_null = [np.nan, np.nan, np.nan]
    spec_null = fit_distribution_spec(all_null, feature_name="null_feat")
    assert spec_null.baseline_missing_rate == 1.0
    assert spec_null.bin_labels == ["observed", "missing"]


def test_fit_distribution_spec_categorical() -> None:
    """Test fitting categorical feature with top categories and missing bin."""
    cats = ["A", "A", "B", "C", "D", None]
    spec = fit_distribution_spec(cats, feature_name="cat_feat", kind="categorical")
    assert spec.feature_type == "categorical"
    assert "cat_A" in spec.bin_labels
    assert "other" in spec.bin_labels
    assert "missing" in spec.bin_labels
    assert spec.baseline_counts[-1] == 1  # 1 missing


def test_domain_stability_monitor_evaluation() -> None:
    """Test monitor evaluation comparing stable vs severely drifted cohorts."""
    np.random.seed(42)
    n = 500

    df_base = pd.DataFrame(
        {
            "credamount": np.random.normal(1000, 200, n),
            "annuity": np.random.exponential(100, n),
            "contract_type": np.random.choice(["CL", "PL", "RL"], n, p=[0.6, 0.3, 0.1]),
            "score": np.random.uniform(0.1, 0.9, n),
        }
    )

    monitor = DomainStabilityMonitor(num_bins=5)
    monitor.fit(df_base, score_col="score")

    # 1. Stable target slice (same distribution)
    df_stable = pd.DataFrame(
        {
            "credamount": np.random.normal(1000, 200, n),
            "annuity": np.random.exponential(100, n),
            "contract_type": np.random.choice(["CL", "PL", "RL"], n, p=[0.6, 0.3, 0.1]),
            "score": np.random.uniform(0.1, 0.9, n),
        }
    )
    report_stable: StabilityReport = monitor.evaluate_slice(df_stable, slice_label="stable_val", score_col="score")
    assert report_stable.max_csi < 0.10
    assert report_stable.critical_count == 0
    assert report_stable.score_psi is not None and report_stable.score_psi < 0.10

    # 2. Severely drifted slice (credamount shifted up, contract_type inverted, 50% missing in annuity)
    annuity_drifted = np.random.exponential(100, n)
    annuity_drifted[:250] = np.nan  # introduce massive 50% MNAR missingness

    df_drift = pd.DataFrame(
        {
            "credamount": np.random.normal(2500, 300, n),  # severe shift
            "annuity": annuity_drifted,
            "contract_type": np.random.choice(["RL", "OTHER"], n),  # severe shift
            "score": np.random.beta(5, 1, n),  # skewed score
        }
    )
    report_drift: StabilityReport = monitor.evaluate_slice(df_drift, slice_label="drifted_val", score_col="score")
    assert report_drift.critical_count >= 2
    assert report_drift.feature_results["credamount"].status == "SIGNIFICANT_DRIFT"
    assert report_drift.feature_results["annuity"].missing_rate_delta > 0.40
    assert "Domain Stability Summary" in report_drift.summary()
    df_summary = report_drift.to_dataframe()
    assert len(df_summary) == 3
    assert df_summary.iloc[0]["csi"] >= df_summary.iloc[-1]["csi"]


def test_evaluate_temporal_slices() -> None:
    """Test slicing DataFrame across monthly cohorts based on date_decision."""
    np.random.seed(42)
    # 3 months: 2020-01 (base), 2020-02 (stable), 2020-03 (drifted)
    dates_jan = pd.date_range("2020-01-01", "2020-01-31", periods=500)
    dates_feb = pd.date_range("2020-02-01", "2020-02-28", periods=500)
    dates_mar = pd.date_range("2020-03-01", "2020-03-31", periods=500)

    df_all = pd.DataFrame(
        {
            "date_decision": np.concatenate([dates_jan, dates_feb, dates_mar]),
            "feature_x": np.concatenate(
                [
                    np.random.normal(50, 10, 500),  # Jan
                    np.random.normal(50, 10, 500),  # Feb (stable)
                    np.random.normal(150, 20, 500),  # Mar (drifted)
                ]
            ),
        }
    )

    monitor = DomainStabilityMonitor(num_bins=5)
    # Fit on Jan
    df_jan = df_all.iloc[:500]
    monitor.fit(df_jan, feature_cols=["feature_x"])

    reports = monitor.evaluate_temporal_slices(df_all, date_col="date_decision", freq="M")
    assert len(reports) == 3
    # Jan against Jan -> stable
    assert reports[0].feature_results["feature_x"].status == "STABLE"
    # Feb against Jan -> stable
    assert reports[1].feature_results["feature_x"].status in ("STABLE", "MODERATE_SHIFT")
    assert reports[1].feature_results["feature_x"].csi_value < 0.15
    # Mar against Jan -> critical drift
    assert reports[2].feature_results["feature_x"].status == "SIGNIFICANT_DRIFT"
    assert reports[2].feature_results["feature_x"].csi_value > 0.50


def test_log_stability_to_mlflow(tmp_path: Path) -> None:
    """Test logging stability summary report to active MLflow run."""
    cfg = MLflowConfig(
        repo_root=tmp_path,
        sqlite_db_path=tmp_path / "mlflow.db",
        artifact_root=tmp_path / "artifacts",
    )
    tracker = CreditRiskTracker(config=cfg)

    df = pd.DataFrame({"feat1": [1, 2, 3, 4, 5], "feat2": [10, 20, 30, 40, 50]})
    monitor = DomainStabilityMonitor(num_bins=3).fit(df)
    report = monitor.evaluate_slice(df, slice_label="val_split")

    with tracker.start_run(run_name="stability_test_run", gold_release_id="G1") as run:
        monitor.log_to_mlflow(tracker, report, prefix="drift")
        run_id = run.info.run_id

    run_data = tracker.client.get_run(run_id)
    metrics = run_data.data.metrics
    assert "drift_val_split_mean_csi" in metrics
    assert "drift_val_split_max_csi" in metrics
    assert "drift_val_split_critical_count" in metrics


def test_missing_feature_in_target_handling() -> None:
    """P1-STAB-01: Monitored feature missing from target must not be silently skipped."""
    df_base = pd.DataFrame({"feat_a": [1, 2, 3, 4], "feat_b": [10, 20, 30, 40]})
    monitor = DomainStabilityMonitor(num_bins=2).fit(df_base)

    df_target_missing_b = pd.DataFrame({"feat_a": [1, 2, 3, 4]})

    # 1. Strict mode fails-closed
    with pytest.raises(ValueError, match="missing monitored feature: 'feat_b'"):
        monitor.evaluate_slice(df_target_missing_b, fail_on_missing_feature=True)

    # 2. Permissive mode treats as 100% missing rather than skipping
    report = monitor.evaluate_slice(df_target_missing_b, fail_on_missing_feature=False)
    assert "feat_b" in report.feature_results
    res_b = report.feature_results["feat_b"]
    assert res_b.target_missing_rate == 1.0
    assert res_b.missing_rate_delta == 1.0
    assert res_b.status == "SIGNIFICANT_DRIFT"


def test_missing_feature_when_baseline_is_all_null_forces_drift() -> None:
    """P1-STAB-01 edge-case: If baseline is 100% NULL, an absent target feature still forces SIGNIFICANT_DRIFT."""
    df_base = pd.DataFrame({"feat_present": [1, 2, 3], "feat_null": [None, None, None]})
    monitor = DomainStabilityMonitor(num_bins=2).fit(df_base)

    df_target_missing = pd.DataFrame({"feat_present": [1, 2, 3]})
    report = monitor.evaluate_slice(df_target_missing, fail_on_missing_feature=False)

    assert "feat_null" in report.feature_results
    res = report.feature_results["feat_null"]
    # Even though both baseline and target are 100% null (mathematical CSI ~ 0.0),
    # schema absence must be treated as SIGNIFICANT_DRIFT
    assert res.csi_value == 0.0
    assert res.status == "SIGNIFICANT_DRIFT"


def test_temporal_slices_null_date_decision_handling() -> None:
    """P1-STAB-02: Rows with NULL date_decision must not be silently lost."""
    df = pd.DataFrame(
        {
            "date_decision": [
                "2020-01-01",
                "2020-01-15",
                None,
                "2020-02-01",
                None,
            ],
            "val": [10, 20, 30, 40, 50],
        }
    )
    monitor = DomainStabilityMonitor(num_bins=2).fit(df, feature_cols=["val"])

    # 1. By default, fail-closed on missing dates
    with pytest.raises(ValueError, match="Found 2 rows with missing/NULL 'date_decision'"):
        monitor.evaluate_temporal_slices(df, allow_missing_dates=False)

    # 2. When allow_missing_dates=True, evaluate NULL dates in a dedicated slice
    reports = monitor.evaluate_temporal_slices(df, allow_missing_dates=True)
    labels = [r.slice_label for r in reports]
    assert "period_2020-01" in labels
    assert "period_2020-02" in labels
    assert "period_MISSING_DATE" in labels

    # Confirm zero rows were lost
    missing_report = next(r for r in reports if r.slice_label == "period_MISSING_DATE")
    assert missing_report.total_features == 1
