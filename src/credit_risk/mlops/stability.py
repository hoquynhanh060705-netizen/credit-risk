"""Credit Risk Domain Stability Monitoring module.

Implements Population Stability Index (PSI) and Characteristic Stability Index (CSI)
for tracking data drift and population shifts across temporal slices (date_decision).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StabilityThresholds:
    """Standard banking risk management thresholds for PSI / CSI."""

    warning: float = 0.10
    critical: float = 0.25

    def classify(self, value: float) -> str:
        """Classify stability index into STABLE, MODERATE_SHIFT, or SIGNIFICANT_DRIFT."""
        if not np.isfinite(value):
            return "UNKNOWN"
        if value < self.warning:
            return "STABLE"
        if value < self.critical:
            return "MODERATE_SHIFT"
        return "SIGNIFICANT_DRIFT"


def compute_psi(
    baseline_counts: Any,
    target_counts: Any,
    epsilon: float = 1e-4,
) -> tuple[float, list[float]]:
    """Compute Population Stability Index between baseline and target bin counts.

    Formula:
        PSI = sum((q_i - p_i) * ln(q_i / p_i))
    where p_i and q_i are proportion shares adjusted by epsilon smoothing.

    Args:
        baseline_counts: Array-like of observed counts in reference period.
        target_counts: Array-like of observed counts in target/monitoring period.
        epsilon: Small positive value to prevent division by zero or ln(0).

    Returns:
        tuple of (total_psi, list_of_bin_contributions).

    Raises:
        ValueError: If inputs have mismatched lengths, negative counts, or zero total sum.
    """
    if not (0.0 < epsilon < 1.0):
        raise ValueError("Epsilon must be between 0 and 1.")

    b_arr = np.asarray(baseline_counts, dtype=np.float64).ravel()
    t_arr = np.asarray(target_counts, dtype=np.float64).ravel()

    if len(b_arr) == 0 or len(b_arr) != len(t_arr):
        raise ValueError(
            f"Counts arrays must be non-empty and matching: {len(b_arr)} vs {len(t_arr)}."
        )
    if (b_arr < 0.0).any() or (t_arr < 0.0).any():
        raise ValueError("Bin counts must be non-negative.")
    if not np.isfinite(b_arr).all() or not np.isfinite(t_arr).all():
        raise ValueError("Bin counts must be finite.")

    b_sum = b_arr.sum()
    t_sum = t_arr.sum()
    if b_sum == 0.0 or t_sum == 0.0:
        raise ValueError("Total counts in baseline or target cannot be zero.")

    # Convert to proportions and apply epsilon smoothing
    p = np.maximum(b_arr / b_sum, epsilon)
    p = p / p.sum()

    q = np.maximum(t_arr / t_sum, epsilon)
    q = q / q.sum()

    # PSI contributions
    parts = (q - p) * np.log(q / p)
    total_psi = float(np.sum(parts))

    return round(total_psi, 6), [round(float(x), 6) for x in parts]


@dataclass
class FeatureDistributionSpec:
    """Statistical distribution specification locked from baseline reference."""

    feature_name: str
    feature_type: str  # 'numeric' or 'categorical'
    bin_labels: list[str]
    bin_edges: list[float] | None = None
    categories: list[str] | None = None
    baseline_counts: list[int] = field(default_factory=list)
    baseline_total: int = 0
    baseline_missing_rate: float = 0.0
    baseline_median: float | None = None


def fit_distribution_spec(
    values: Any,
    feature_name: str,
    kind: str = "auto",
    num_bins: int = 10,
) -> FeatureDistributionSpec:
    """Fit a distribution specification from a baseline reference series.

    Guarantees:
    - Dedicated missingness bin for 4-State MNAR monitoring.
    - Robust quantile binning with deduplication for numeric features.
    - Top frequency binning + 'other' category for categorical features.
    """
    s = pd.Series(values)
    missing = s.isna()
    missing_rate = float(missing.mean())
    observed = s[~missing]
    total_count = len(s)

    if kind == "auto":
        if pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype):
            kind = "numeric"
        else:
            kind = "categorical"

    if len(observed) == 0:
        # All-missing feature: monitor missingness only
        labels = ["observed", "missing"]
        counts = [0, total_count]
        return FeatureDistributionSpec(
            feature_name=feature_name,
            feature_type=kind,
            bin_labels=labels,
            baseline_counts=counts,
            baseline_total=total_count,
            baseline_missing_rate=missing_rate,
            baseline_median=None,
        )

    if kind == "numeric":
        obs_float = observed.to_numpy(dtype=np.float64)
        median_val = float(np.median(obs_float))

        # Quantile cut points
        quantiles = np.linspace(0.0, 1.0, num_bins + 1)
        edges = np.unique(np.quantile(obs_float, quantiles)).tolist()

        if len(edges) < 2:
            # Constant observed values
            edges = [edges[0] - 1.0, edges[0] + 1.0]

        # Labels: (-inf, e1], (e1, e2], ..., (e_{k-1}, +inf), missing
        num_intervals = len(edges) - 1
        labels = [f"bin_{i+1}" for i in range(num_intervals)] + ["missing"]

        # Calculate baseline counts
        b_idx = _assign_numeric_bins(s.to_numpy(), edges, len(labels) - 1)
        counts = np.bincount(b_idx, minlength=len(labels)).tolist()

        return FeatureDistributionSpec(
            feature_name=feature_name,
            feature_type="numeric",
            bin_labels=labels,
            bin_edges=edges,
            baseline_counts=counts,
            baseline_total=total_count,
            baseline_missing_rate=missing_rate,
            baseline_median=median_val,
        )

    # Categorical
    obs_str = observed.astype(str)
    freq = obs_str.value_counts(normalize=True)
    # Retain categories with at least 1% share or top 10
    top_cats = freq.head(10).index.tolist()
    labels = [f"cat_{c}" for c in top_cats] + ["other", "missing"]

    b_idx = _assign_categorical_bins(s, top_cats, other_idx=len(top_cats), missing_idx=len(labels) - 1)
    counts = np.bincount(b_idx, minlength=len(labels)).tolist()

    return FeatureDistributionSpec(
        feature_name=feature_name,
        feature_type="categorical",
        bin_labels=labels,
        categories=top_cats,
        baseline_counts=counts,
        baseline_total=total_count,
        baseline_missing_rate=missing_rate,
        baseline_median=None,
    )


def _assign_numeric_bins(values: np.ndarray, edges: list[float], missing_idx: int) -> np.ndarray:
    """Assign 1D numeric values to bins defined by edges, with last bin for missing."""
    res = np.full(len(values), missing_idx, dtype=np.int32)
    valid_mask = ~pd.isna(values)
    if not valid_mask.any():
        return res

    valid_vals = values[valid_mask].astype(np.float64)
    # searchsorted assigns to [edges[i], edges[i+1])
    # edges has len N, inner cuts are edges[1:-1]
    inner_cuts = edges[1:-1]
    idx = np.searchsorted(inner_cuts, valid_vals, side="right")
    res[valid_mask] = idx
    return res


def _assign_categorical_bins(
    series: pd.Series, top_cats: list[str], other_idx: int, missing_idx: int
) -> np.ndarray:
    """Assign categorical values to top categories, other, or missing."""
    res = np.full(len(series), missing_idx, dtype=np.int32)
    valid_mask = ~series.isna()
    if not valid_mask.any():
        return res

    cat_map = {cat: i for i, cat in enumerate(top_cats)}
    str_vals = series[valid_mask].astype(str)
    res[valid_mask] = str_vals.map(lambda x: cat_map.get(x, other_idx)).to_numpy(dtype=np.int32)
    return res


@dataclass
class FeatureStabilityResult:
    """Single feature drift result."""

    feature_name: str
    feature_type: str
    csi_value: float
    status: str
    baseline_missing_rate: float
    target_missing_rate: float
    missing_rate_delta: float
    baseline_median: float | None = None
    target_median: float | None = None
    bucket_contributions: list[float] = field(default_factory=list)


@dataclass
class StabilityReport:
    """Aggregated population and characteristic stability report."""

    slice_label: str
    total_features: int
    stable_count: int
    warning_count: int
    critical_count: int
    mean_csi: float
    max_csi: float
    top_drifting_features: list[FeatureStabilityResult]
    feature_results: dict[str, FeatureStabilityResult]
    score_psi: float | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert feature stability results into a pandas DataFrame."""
        rows = []
        for r in self.feature_results.values():
            rows.append(
                {
                    "feature": r.feature_name,
                    "type": r.feature_type,
                    "csi": r.csi_value,
                    "status": r.status,
                    "missing_baseline": r.baseline_missing_rate,
                    "missing_target": r.target_missing_rate,
                    "missing_delta": r.missing_rate_delta,
                    "median_baseline": r.baseline_median,
                    "median_target": r.target_median,
                }
            )
        return pd.DataFrame(rows).sort_values("csi", ascending=False).reset_index(drop=True)

    def summary(self) -> str:
        """Return human-readable markdown stability summary."""
        lines = [
            f"### Domain Stability Summary: **{self.slice_label}**",
            f"- **Monitored Features**: {self.total_features}",
            f"- **Stable Features** (CSI < 0.10): {self.stable_count}",
            f"- **Moderate Shifts** (0.10 <= CSI < 0.25): {self.warning_count}",
            f"- **Significant Drift** (CSI >= 0.25): {self.critical_count}",
            f"- **Mean CSI**: {self.mean_csi:.4f} | **Max CSI**: {self.max_csi:.4f}",
        ]
        if self.score_psi is not None:
            lines.append(f"- **Risk Score PSI**: {self.score_psi:.4f}")

        if self.top_drifting_features:
            lines.append("\n| Top Drifting Features | CSI | Status | Missing Rate Delta |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for f in self.top_drifting_features[:5]:
                lines.append(
                    f"| `{f.feature_name}` | {f.csi_value:.4f} | **{f.status}** | {f.missing_rate_delta:+.2%} |"
                )
        return "\n".join(lines)


class DomainStabilityMonitor:
    """Manages baseline distribution fitting and temporal drift monitoring."""

    def __init__(
        self,
        thresholds: StabilityThresholds | None = None,
        num_bins: int = 10,
    ) -> None:
        self.thresholds = thresholds or StabilityThresholds()
        self.num_bins = num_bins
        self.specs: dict[str, FeatureDistributionSpec] = {}
        self.score_spec: FeatureDistributionSpec | None = None

    def fit(
        self,
        df_baseline: pd.DataFrame,
        feature_cols: list[str] | None = None,
        score_col: str | None = None,
    ) -> DomainStabilityMonitor:
        """Fit distribution specifications on the baseline reference dataset."""
        cols = feature_cols or [c for c in df_baseline.columns if c != score_col]
        self.specs = {}

        for col in cols:
            if col not in df_baseline:
                raise ValueError(f"Requested feature column '{col}' not found in baseline dataframe.")
            self.specs[col] = fit_distribution_spec(
                df_baseline[col],
                feature_name=col,
                num_bins=self.num_bins,
            )

        if score_col:
            if score_col not in df_baseline:
                raise ValueError(f"Requested score column '{score_col}' not found in baseline dataframe.")
            self.score_spec = fit_distribution_spec(
                df_baseline[score_col],
                feature_name=score_col,
                kind="numeric",
                num_bins=self.num_bins,
            )

        return self

    def evaluate_slice(
        self,
        df_target: pd.DataFrame,
        slice_label: str = "monitoring_slice",
        score_col: str | None = None,
        fail_on_missing_feature: bool = True,
    ) -> StabilityReport:
        """Evaluate characteristic stability (CSI) and score stability (PSI) on a target slice.

        Args:
            df_target: Target dataframe to evaluate.
            slice_label: Descriptive label for this cohort.
            score_col: Column containing risk probability/score.
            fail_on_missing_feature: If True, raises ValueError when a monitored feature
                is missing from df_target. If False, treats absent feature as 100% missing
                (MNAR) and flags significant drift.
        """
        if not self.specs:
            raise RuntimeError("DomainStabilityMonitor must be fit on a baseline before evaluating.")

        results: dict[str, FeatureStabilityResult] = {}
        stable_count = 0
        warning_count = 0
        critical_count = 0

        for name, spec in self.specs.items():
            is_absent_feature = False
            if name not in df_target:
                if fail_on_missing_feature:
                    raise ValueError(
                        f"Target dataset is missing monitored feature: '{name}'. "
                        "Set fail_on_missing_feature=False to treat missing features as 100% MNAR missingness."
                    )
                # Treat entirely absent feature as 100% missing rather than silently skipping
                target_series = pd.Series(np.nan, index=df_target.index)
                is_absent_feature = True
            else:
                target_series = df_target[name]

            t_missing = target_series.isna()
            t_missing_rate = float(t_missing.mean()) if len(target_series) > 0 else 1.0
            missing_delta = t_missing_rate - spec.baseline_missing_rate

            # Assign bins
            if spec.bin_edges is not None:
                t_idx = _assign_numeric_bins(
                    target_series.to_numpy(),
                    spec.bin_edges,
                    len(spec.bin_labels) - 1,
                )
            elif spec.categories is not None:
                t_idx = _assign_categorical_bins(
                    target_series,
                    spec.categories,
                    other_idx=len(spec.categories),
                    missing_idx=len(spec.bin_labels) - 1,
                )
            else:
                # Missingness only
                t_idx = np.where(t_missing, 1, 0)

            target_counts = np.bincount(t_idx, minlength=len(spec.bin_labels)).tolist()
            csi_val, contributions = compute_psi(spec.baseline_counts, target_counts)
            
            # If the feature was completely omitted from target schema, force SIGNIFICANT_DRIFT
            # even if baseline was also 100% missing.
            if is_absent_feature:
                status = "SIGNIFICANT_DRIFT"
            else:
                status = self.thresholds.classify(csi_val)

            if status == "STABLE":
                stable_count += 1
            elif status == "MODERATE_SHIFT":
                warning_count += 1
            else:
                critical_count += 1

            t_median = None
            if spec.feature_type == "numeric":
                obs_t = target_series[~t_missing]
                if len(obs_t) > 0:
                    t_median = float(np.median(obs_t.to_numpy(dtype=np.float64)))

            results[name] = FeatureStabilityResult(
                feature_name=name,
                feature_type=spec.feature_type,
                csi_value=csi_val,
                status=status,
                baseline_missing_rate=round(spec.baseline_missing_rate, 4),
                target_missing_rate=round(t_missing_rate, 4),
                missing_rate_delta=round(missing_delta, 4),
                baseline_median=round(spec.baseline_median, 4) if spec.baseline_median else None,
                target_median=round(t_median, 4) if t_median is not None else None,
                bucket_contributions=contributions,
            )

        csi_values = [r.csi_value for r in results.values()]
        mean_csi = round(float(np.mean(csi_values)), 4) if csi_values else 0.0
        max_csi = round(float(np.max(csi_values)), 4) if csi_values else 0.0

        top_drifters = sorted(results.values(), key=lambda r: r.csi_value, reverse=True)[:5]

        # Score PSI if requested
        score_psi_val = None
        if score_col and self.score_spec is not None:
            if score_col not in df_target:
                if fail_on_missing_feature:
                    raise ValueError(f"Target dataset is missing monitored score column: '{score_col}'")
            else:
                s_series = df_target[score_col]
                s_idx = _assign_numeric_bins(
                    s_series.to_numpy(),
                    self.score_spec.bin_edges or [],
                    len(self.score_spec.bin_labels) - 1,
                )
                s_target_counts = np.bincount(s_idx, minlength=len(self.score_spec.bin_labels)).tolist()
                score_psi_val, _ = compute_psi(self.score_spec.baseline_counts, s_target_counts)

        return StabilityReport(
            slice_label=slice_label,
            total_features=len(results),
            stable_count=stable_count,
            warning_count=warning_count,
            critical_count=critical_count,
            mean_csi=mean_csi,
            max_csi=max_csi,
            top_drifting_features=top_drifters,
            feature_results=results,
            score_psi=score_psi_val,
        )

    def evaluate_temporal_slices(
        self,
        df: pd.DataFrame,
        date_col: str = "date_decision",
        freq: str = "M",
        score_col: str | None = None,
        allow_missing_dates: bool = False,
        fail_on_missing_feature: bool = True,
    ) -> list[StabilityReport]:
        """Group dataframe by date intervals (e.g. monthly) and evaluate stability over time.

        Args:
            df: Dataframe containing features and date column.
            date_col: Date column name.
            freq: Period frequency ('M', 'Q', 'Y').
            score_col: Optional score column for PSI.
            allow_missing_dates: If False, raises ValueError when rows have missing/NULL dates.
                If True, groups rows with missing dates into a dedicated 'period_MISSING_DATE' slice.
            fail_on_missing_feature: Whether to fail if a monitored feature is absent in df.
        """
        if date_col not in df:
            raise ValueError(f"Date column '{date_col}' not found in dataframe.")

        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col])
        nat_mask = df_copy[date_col].isna()
        nat_count = int(nat_mask.sum())

        if nat_count > 0 and not allow_missing_dates:
            raise ValueError(
                f"Found {nat_count} rows with missing/NULL '{date_col}' in temporal slicing. "
                "Set allow_missing_dates=True to evaluate them in a dedicated 'period_MISSING_DATE' slice."
            )

        period_freq = freq.replace("E", "") if freq.endswith("E") else freq
        valid_df = df_copy[~nat_mask]
        period_series = valid_df[date_col].dt.to_period(period_freq)

        reports = []
        for period, group in valid_df.groupby(period_series, observed=True):
            slice_label = f"period_{str(period)}"
            report = self.evaluate_slice(
                group,
                slice_label=slice_label,
                score_col=score_col,
                fail_on_missing_feature=fail_on_missing_feature,
            )
            reports.append(report)

        if nat_count > 0 and allow_missing_dates:
            missing_group = df_copy[nat_mask]
            report_missing = self.evaluate_slice(
                missing_group,
                slice_label="period_MISSING_DATE",
                score_col=score_col,
                fail_on_missing_feature=fail_on_missing_feature,
            )
            reports.append(report_missing)

        return reports

    def log_to_mlflow(
        self,
        tracker: Any,
        report: StabilityReport,
        prefix: str = "drift",
    ) -> None:
        """Log key stability metrics from report to active MLflow run."""
        metrics = {
            f"{prefix}_{report.slice_label}_mean_csi": report.mean_csi,
            f"{prefix}_{report.slice_label}_max_csi": report.max_csi,
            f"{prefix}_{report.slice_label}_critical_count": float(report.critical_count),
            f"{prefix}_{report.slice_label}_warning_count": float(report.warning_count),
        }
        if report.score_psi is not None:
            metrics[f"{prefix}_{report.slice_label}_score_psi"] = report.score_psi

        tracker.log_metrics(metrics)
