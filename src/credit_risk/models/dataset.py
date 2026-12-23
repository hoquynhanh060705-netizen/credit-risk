"""Dataset Loader and Assembler for Gold Layer Features.

Loads and joins Gold features across scaffolds and labels from GREL_20261112_foundation_w3 (or w2).
Supports 44 features (Wave 2) and 110 features (Wave 3).
Enforces strict 1:1 primary key conservation, SAFE-01 test air-gapping,
and categorical vocabulary isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import duckdb
import numpy as np
import pandas as pd

DEFAULT_GOLD_RELEASE_W4 = Path(
    r"..\credit-risk-data\03_gold\foundation\releases\GREL_20261112_foundation_w4"
)
DEFAULT_GOLD_RELEASE_W3 = Path(
    r"..\credit-risk-data\03_gold\foundation\releases\GREL_20261112_foundation_w3"
)
DEFAULT_GOLD_RELEASE_W2 = Path(
    r"..\credit-risk-data\03_gold\foundation\releases\GREL_20261112_foundation_w2"
)

# Canonical default is now Wave 4
DEFAULT_GOLD_RELEASE = DEFAULT_GOLD_RELEASE_W4

SPLIT_ROW_COUNTS: dict[str, int] = {
    "train_fit": 828_906,
    "train_stop": 241_856,
    "validation": 226_794,
}

CATEGORICAL_COLUMNS_W2 = [
    "gender",
    "education_level",
    "marital_status",
    "housing_type",
    "income_source_type",
    "employment_length",
]

CATEGORICAL_COLUMNS_W3 = CATEGORICAL_COLUMNS_W2 + [
    "static_card_type",
    "static_credit_type",
    "static_application_process_type",
]

CATEGORICAL_COLUMNS_W4 = CATEGORICAL_COLUMNS_W3
CATEGORICAL_COLUMNS = CATEGORICAL_COLUMNS_W2

BOOLEAN_COLUMNS_W2 = [
    "has_d01_applprev_records",
    "has_d02_bureau_records",
    "has_d03_person_records",
]

BOOLEAN_COLUMNS_W3 = BOOLEAN_COLUMNS_W2 + [
    "has_credit_bureau_b",
    "has_credit_bureau_a",
]

BOOLEAN_COLUMNS_W4 = BOOLEAN_COLUMNS_W3 + [
    "has_debitcard",
    "has_deposit",
    "has_tax_records",
]

BOOLEAN_COLUMNS = BOOLEAN_COLUMNS_W2

WAVE2_FEATURES = [
    # d01_applprev (22 features)
    "has_d01_applprev_records",
    "d01_applprev_record_count",
    "d01_applprev_annuity_853A_nonnull_count",
    "d01_applprev_annuity_853A_sum",
    "d01_applprev_annuity_853A_avg",
    "d01_applprev_annuity_853A_min",
    "d01_applprev_annuity_853A_max",
    "d01_applprev_credamount_590A_nonnull_count",
    "d01_applprev_credamount_590A_sum",
    "d01_applprev_credamount_590A_avg",
    "d01_applprev_credamount_590A_min",
    "d01_applprev_credamount_590A_max",
    "d01_applprev_currdebt_94A_nonnull_count",
    "d01_applprev_currdebt_94A_sum",
    "d01_applprev_currdebt_94A_avg",
    "d01_applprev_currdebt_94A_min",
    "d01_applprev_currdebt_94A_max",
    "d01_applprev_actualdpd_943P_nonnull_count",
    "d01_applprev_actualdpd_943P_sum",
    "d01_applprev_actualdpd_943P_avg",
    "d01_applprev_actualdpd_943P_min",
    "d01_applprev_actualdpd_943P_max",
    # d02_bureau_summary (7 features)
    "has_d02_bureau_records",
    "bureau_total_debt",
    "bureau_current_debt",
    "bureau_active_credits_count",
    "bureau_total_queries",
    "bureau_queries_past_30d",
    "bureau_risk_score",
    # d03_profile (15 features)
    "has_d03_person_records",
    "applicant_age",
    "gender",
    "education_level",
    "marital_status",
    "num_dependents",
    "housing_type",
    "income_source_type",
    "main_monthly_income",
    "employment_length",
    "requested_credit_amount",
    "requested_annuity",
    "applications_past_30d",
    "debt_service_ratio",
    "credit_to_income_ratio",
]

WAVE3_ADDITIONAL_FEATURES = [
    # d04_bureau_b (20 features)
    "has_credit_bureau_b",
    "cbb_record_count",
    "cbb_active_credit_amount_max",
    "cbb_active_limit_observed_count",
    "cbb_active_credit_limit_max",
    "cbb_closed_credit_limit_max",
    "cbb_outstanding_debt_max",
    "cbb_unpaid_debt_max",
    "cbb_active_residual_amount_max",
    "cbb_active_guaranteed_residual_max",
    "cbb_active_instalment_mean",
    "cbb_active_instalment_max",
    "cbb_closed_secured_instalment_mean",
    "cbb_active_secured_total_amount_max",
    "cbb_closed_secured_total_amount_max",
    "cbb_active_overdue_amount_max",
    "cbb_reported_credit_quantity_max",
    "cbb_reported_closed_credit_quantity_max",
    "cbb_contract_status_distinct_count",
    "cbb_active_credit_purpose_distinct_count",
    # d05_bureau_a (19 features)
    "has_credit_bureau_a",
    "cba_record_count",
    "cba_active_limit_observed_count",
    "cba_closed_limit_observed_count",
    "cba_active_credit_limit_max",
    "cba_closed_credit_limit_max",
    "cba_active_total_amount_max",
    "cba_closed_total_amount_max",
    "cba_active_outstanding_max",
    "cba_closed_outstanding_max",
    "cba_active_overdue_max",
    "cba_closed_overdue_max",
    "cba_active_monthly_instalment_mean",
    "cba_active_monthly_instalment_max",
    "cba_closed_monthly_instalment_mean",
    "cba_contract_status_distinct_count",
    "cba_closed_status_distinct_count",
    "cba_active_credit_purpose_distinct_count",
    "cba_closed_credit_purpose_distinct_count",
    # d06_person (9 features)
    "person_record_count",
    "person_main_income_mean",
    "person_applicant_children_max",
    "person_contact_role_nunique",
    "person_relationship_415_nunique",
    "person_education_nunique",
    "person_reference_contact_observed_count",
    "person_remitter_observed_count",
    "person_main_income_missing_ratio",
    # d07_static_app (18 features)
    "static_card_type",
    "static_credit_type",
    "static_application_process_type",
    "static_cross_sell_flag",
    "static_demographic_change_flag",
    "static_employment_length_change_flag",
    "static_same_email_application_count",
    "static_client_applications_30d",
    "static_same_phone_application_count",
    "static_same_employer_applications_30d",
    "static_same_employer_applications_7d",
    "static_same_mobile_application_count",
    "static_home_phone_count",
    "static_same_mobile_person_count",
    "static_previous_rejected_credit_amount",
    "static_previous_annuity_max",
    "static_rejected_applications_9m",
    "static_historical_principal_debt_max",
]

WAVE4_ADDITIONAL_FEATURES = [
    # d08_cashflow_liquidity (17 features)
    "has_debitcard",
    "debitcard_record_count",
    "debitcard_avg_balance_180d_mean",
    "debitcard_avg_balance_180d_max",
    "debitcard_turnover_30d_mean",
    "debitcard_turnover_30d_max",
    "debitcard_turnover_180d_mean",
    "debitcard_turnover_180d_max",
    "has_deposit",
    "deposit_record_count",
    "deposit_amount_sum",
    "deposit_amount_max",
    "has_tax_records",
    "tax_record_count",
    "tax_employer_pmt_mean",
    "tax_employer_pmt_max",
    "tax_employer_distinct_count",
    # d09_financial_ratios (7 features)
    "ratio_overdue_to_credit_limit",
    "ratio_total_debt_to_annual_income",
    "ratio_annuity_to_monthly_income",
    "ratio_query_intensity_30d",
    "ratio_current_debt_to_total_debt",
    "ratio_avg_balance_to_annuity",
    "ratio_balance_to_current_debt",
]


@dataclass(frozen=True)
class FeatureMetadata:
    """Structure storing categorizations of Gold features."""

    numeric_columns: list[str]
    categorical_columns: list[str]
    boolean_columns: list[str]
    all_feature_columns: list[str]


def get_feature_metadata(wave: int = 2) -> FeatureMetadata:
    """Return categorized lists of Gold feature columns. Defaults to wave=2 (44 features) for backward compatibility."""
    if wave == 2:
        all_features = list(WAVE2_FEATURES)
        cats = list(CATEGORICAL_COLUMNS_W2)
        bools = list(BOOLEAN_COLUMNS_W2)
    elif wave == 3:
        all_features = list(WAVE2_FEATURES) + list(WAVE3_ADDITIONAL_FEATURES)
        cats = list(CATEGORICAL_COLUMNS_W3)
        bools = list(BOOLEAN_COLUMNS_W3)
    else:
        all_features = list(WAVE2_FEATURES) + list(WAVE3_ADDITIONAL_FEATURES) + list(WAVE4_ADDITIONAL_FEATURES)
        cats = list(CATEGORICAL_COLUMNS_W4)
        bools = list(BOOLEAN_COLUMNS_W4)

    numeric_cols = [
        col for col in all_features if col not in cats and col not in bools
    ]

    return FeatureMetadata(
        numeric_columns=numeric_cols,
        categorical_columns=cats,
        boolean_columns=bools,
        all_feature_columns=all_features,
    )


def validate_feature_matrix_contract(
    df: pd.DataFrame,
    expected_rows: int | None = None,
    wave: int = 4,
    check_dtypes: bool = True,
) -> None:
    """Validate that a feature matrix DataFrame conforms strictly to Gold contracts and invariants.

    Enforces:
    1. Primary Key: 'case_id' must exist, be strictly unique, non-null, and integer type.
    2. Cardinality: If expected_rows is provided, len(df) == expected_rows.
    3. Column Integrity: Exactly matches ['case_id'] + meta.all_feature_columns (no missing, no extra).
    4. Target Isolation: Forbids 'target', 'target_amount', 'date_decision', or 'QUARANTINED_INTERNAL_TEST'.
    5. Data Type Invariants (if check_dtypes=True):
       - Numeric columns must have floating point dtype (e.g. float32/float64).
       - Categorical columns must have CategoricalDtype.
       - Boolean columns must have bool dtype.
    """
    if "case_id" not in df.columns:
        raise ValueError("Feature matrix contract violation: missing mandatory 'case_id' column.")

    if not pd.api.types.is_integer_dtype(df["case_id"]):
        raise TypeError(
            f"Feature matrix contract violation: 'case_id' must be integer type, got '{df['case_id'].dtype}'."
        )

    if not df["case_id"].is_unique:
        n_dup = int(df["case_id"].duplicated().sum())
        raise ValueError(
            f"Feature matrix contract violation: case_id uniqueness breached, found {n_dup} duplicate row(s)."
        )

    if df["case_id"].isna().any():
        n_null = int(df["case_id"].isna().sum())
        raise ValueError(
            f"Feature matrix contract violation: case_id non-nullity breached, found {n_null} NULL row(s)."
        )

    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(
            f"Feature matrix contract violation: row count mismatch, expected {expected_rows}, got {len(df)}."
        )

    # Forbidden columns check (labels, temporal metadata, or holdout partitions)
    forbidden = {"target", "target_amount", "date_decision"}
    found_forbidden = [
        c for c in df.columns
        if c in forbidden or c.lower() in ("target", "target_amount") or "quarantine" in c.lower()
    ]
    if found_forbidden:
        raise ValueError(
            f"Feature matrix contract violation: forbidden column(s) detected in feature matrix: {found_forbidden}."
        )

    meta = get_feature_metadata(wave=wave)
    expected_cols = {"case_id"} | set(meta.all_feature_columns)
    actual_cols = set(df.columns)

    missing_cols = sorted(expected_cols - actual_cols)
    if missing_cols:
        raise ValueError(
            f"Feature matrix contract violation: missing {len(missing_cols)} required feature column(s): {missing_cols[:5]}..."
        )

    extra_cols = sorted(actual_cols - expected_cols)
    if extra_cols:
        raise ValueError(
            f"Feature matrix contract violation: unexpected column(s) in feature matrix: {extra_cols[:5]}..."
        )

    if check_dtypes:
        for c in meta.numeric_columns:
            if not pd.api.types.is_float_dtype(df[c]):
                raise TypeError(
                    f"Feature matrix contract violation: numeric column '{c}' has dtype '{df[c].dtype}', expected float."
                )
        for c in meta.boolean_columns:
            if not pd.api.types.is_bool_dtype(df[c]):
                raise TypeError(
                    f"Feature matrix contract violation: boolean column '{c}' has dtype '{df[c].dtype}', expected bool."
                )
        for c in meta.categorical_columns:
            if not isinstance(df[c].dtype, pd.CategoricalDtype):
                raise TypeError(
                    f"Feature matrix contract violation: categorical column '{c}' has dtype '{df[c].dtype}', expected CategoricalDtype."
                )


def load_gold_split(
    split_name: str,
    release_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.Series, pd.Series]:
    """Load and join a specific Gold split with strict 1:1 conservation and SAFE-01 guard.

    Args:
        split_name: 'train_fit', 'train_stop', or 'validation'.
        release_dir: Directory of the Gold release. Defaults to GREL_20261112_foundation_w3.

    Returns:
        tuple of (X_df, y_array, case_ids_series, date_decision_series)

    Raises:
        PermissionError: If split_name is 'test' (SAFE-01).
        ValueError: If split_name is invalid or row counts fail conservation check.
    """
    if split_name.lower() in ("test", "test_scaffold"):
        raise PermissionError(
            "SAFE-01 Violation: Direct access to TEST split is strictly prohibited."
        )

    if split_name not in SPLIT_ROW_COUNTS:
        raise ValueError(
            f"Invalid split_name '{split_name}'. Allowed: {list(SPLIT_ROW_COUNTS.keys())}"
        )

    if release_dir is not None:
        # Fail closed: an explicitly requested release must never silently fall back to another release.
        r_dir = Path(release_dir)
        if not r_dir.exists():
            raise FileNotFoundError(f"Explicit release_dir not found: {r_dir}")
    else:
        r_dir = DEFAULT_GOLD_RELEASE
    if release_dir is None and not r_dir.exists():
        candidates = [
            DEFAULT_GOLD_RELEASE_W4,
            Path(r"credit-risk-data\03_gold\foundation\releases\GREL_20261112_foundation_w4"),
            Path(r"C:\Users\Quynh Anh\Desktop\ĐA2\credit-risk-data\03_gold\foundation\releases\GREL_20261112_foundation_w4"),
            DEFAULT_GOLD_RELEASE_W3,
            Path(r"..\credit-risk-data\03_gold\foundation\releases\GREL_20261112_foundation_w3"),
            Path(r"credit-risk-data\03_gold\foundation\releases\GREL_20261112_foundation_w3"),
            DEFAULT_GOLD_RELEASE_W2,
            Path(r"..\credit-risk-data\03_gold\foundation\releases\GREL_20261112_foundation_w2"),
        ]
        found = False
        for c in candidates:
            if c.exists():
                r_dir = c
                found = True
                break
        if not found:
            raise FileNotFoundError(f"Gold release directory not found at {r_dir}")

    scaffold_path = r_dir / "scaffolds" / f"{split_name}_scaffold.parquet"
    labels_path = r_dir / "labels" / "gold_labels.parquet"

    for p in [scaffold_path, labels_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required artifact missing: {p}")

    # Determine available feature groups in release
    ft_dir = r_dir / "feature_tables"
    available_groups = [
        d.name for d in ft_dir.iterdir() if d.is_dir() and (d / f"{split_name}.parquet").exists()
    ]
    # Keep consistent order
    group_order = [
        "d01_applprev",
        "d02_bureau_summary",
        "d03_profile",
        "d04_bureau_b",
        "d05_bureau_a",
        "d06_person",
        "d07_static_app",
        "d08_cashflow_liquidity",
        "d09_financial_ratios",
    ]
    groups_to_join = [g for g in group_order if g in available_groups]

    scaffold_sql = str(scaffold_path).replace("\\", "/")
    labels_sql = str(labels_path).replace("\\", "/")

    join_clauses: list[str] = []
    select_clauses: list[str] = [
        "s.case_id",
        "l.target",
        "l.date_decision",
    ]

    for g in groups_to_join:
        g_path = ft_dir / g / f"{split_name}.parquet"
        g_sql = str(g_path).replace("\\", "/")
        join_clauses.append(f"LEFT JOIN read_parquet('{g_sql}') {g} ON s.case_id = {g}.case_id")
        select_clauses.append(f"{g}.* EXCLUDE (case_id)")

    query = f"""
    SELECT 
        {', '.join(select_clauses)}
    FROM read_parquet('{scaffold_sql}') s
    JOIN read_parquet('{labels_sql}') l ON s.case_id = l.case_id
    {' '.join(join_clauses)}
    ORDER BY s.case_id ASC
    """

    con = duckdb.connect()
    scaffold_ids = con.execute(
        f"SELECT case_id FROM read_parquet('{scaffold_sql}') ORDER BY case_id ASC"
    ).fetchnumpy()["case_id"]

    df = con.execute(query).fetchdf()

    expected_rows = SPLIT_ROW_COUNTS[split_name]
    if len(df) != expected_rows:
        raise ValueError(
            f"Row conservation violation for {split_name}: expected {expected_rows}, got {len(df)}"
        )

    # AC-01 Hardening: Strict uniqueness and 1:1 scaffold key bijection
    if not df["case_id"].is_unique:
        duplicates_count = df["case_id"].duplicated().sum()
        raise ValueError(
            f"Primary key uniqueness violation for {split_name}: {duplicates_count} duplicate case_ids detected!"
        )

    if not np.array_equal(df["case_id"].to_numpy(), scaffold_ids):
        raise ValueError(
            f"Scaffold bijection violation for {split_name}: Joined case_id sequence does not exactly match input scaffold!"
        )

    if df["target"].isna().any():
        null_target_count = int(df["target"].isna().sum())
        raise ValueError(
            f"Target integrity violation for {split_name}: {null_target_count} NULL targets detected after join!"
        )

    case_ids = df["case_id"]
    targets = df["target"].to_numpy(dtype=np.int32)
    date_decision = df["date_decision"]

    # Determine wave based on joined groups
    is_wave4 = "d08_cashflow_liquidity" in groups_to_join
    is_wave3 = "d04_bureau_b" in groups_to_join
    wave_num = 4 if is_wave4 else (3 if is_wave3 else 2)
    meta = get_feature_metadata(wave=wave_num)

    # Only select columns that exist in df
    feature_cols = [c for c in meta.all_feature_columns if c in df.columns]
    x_df = df[feature_cols].copy()

    return x_df, targets, case_ids, date_decision


@dataclass
class DatasetMatrices:
    """Preprocessed and encoded feature matrices ready for model training."""

    X_fit: pd.DataFrame
    y_fit: np.ndarray
    case_ids_fit: pd.Series
    dates_fit: pd.Series

    X_stop: pd.DataFrame
    y_stop: np.ndarray
    case_ids_stop: pd.Series
    dates_stop: pd.Series

    X_val: pd.DataFrame
    y_val: np.ndarray
    case_ids_val: pd.Series
    dates_val: pd.Series

    # Combined TRAIN (fit + stop = 1,070,762 rows) for Protocol B
    X_train_combined: pd.DataFrame
    y_train_combined: np.ndarray
    case_ids_train_combined: pd.Series

    category_vocabularies: dict[str, list[str]]
    feature_names: list[str]
    release_id: str = "GREL_20261112_foundation_w4"


def prepare_dataset_matrices(
    release_dir: Path | str | None = None,
    wave: int | None = None,
) -> DatasetMatrices:
    """Load all authorized splits, fit categorical encodings on train_fit only, and assemble matrices.

    Guarantees:
    - Categorical categories are learned strictly on `train_fit`.
    - Unseen categories in `train_stop` or `validation` are mapped to NaN (missing category).
    - Features are converted to LightGBM native `category` dtype.
    - Zero row dropping or target leakage.
    """
    X_fit, y_fit, ids_fit, dates_fit = load_gold_split("train_fit", release_dir)
    X_stop, y_stop, ids_stop, dates_stop = load_gold_split("train_stop", release_dir)
    X_val, y_val, ids_val, dates_val = load_gold_split("validation", release_dir)

    if wave is not None:
        wave_num = wave
    else:  # legacy heuristic
        wave_num = 4 if len(X_fit.columns) > 115 else (3 if len(X_fit.columns) > 50 else 2)
    meta = get_feature_metadata(wave=wave_num)
    cat_vocab: dict[str, list[str]] = {}

    for col in meta.categorical_columns:
        if col not in X_fit.columns:
            continue
        # Determine vocabulary strictly from train_fit
        unique_vals = [
            str(val)
            for val in X_fit[col].dropna().unique()
            if str(val).strip() != ""
        ]
        unique_vals.sort()
        cat_vocab[col] = unique_vals

        # Apply CategoricalDtype with strict vocabulary
        cat_type = pd.CategoricalDtype(categories=unique_vals, ordered=False)

        # In pandas, mask values not in vocabulary with NaN before categorical conversion
        X_fit[col] = X_fit[col].astype(str).where(X_fit[col].isin(unique_vals), other=np.nan).astype(cat_type)
        X_stop[col] = X_stop[col].astype(str).where(X_stop[col].isin(unique_vals), other=np.nan).astype(cat_type)
        X_val[col] = X_val[col].astype(str).where(X_val[col].isin(unique_vals), other=np.nan).astype(cat_type)

    # Boolean columns cast to bool
    for col in meta.boolean_columns:
        if col in X_fit.columns:
            X_fit[col] = X_fit[col].astype(bool)
            X_stop[col] = X_stop[col].astype(bool)
            X_val[col] = X_val[col].astype(bool)

    # Construct combined TRAIN (Protocol B: 1,070,762 rows)
    X_train_combined = pd.concat([X_fit, X_stop], axis=0, ignore_index=True)
    y_train_combined = np.concatenate([y_fit, y_stop], axis=0)
    ids_train_combined = pd.concat([ids_fit, ids_stop], axis=0, ignore_index=True)

    expected_combined = SPLIT_ROW_COUNTS["train_fit"] + SPLIT_ROW_COUNTS["train_stop"]
    if len(X_train_combined) != expected_combined:
        raise ValueError(
            f"Combined train row conservation failed: expected {expected_combined}, got {len(X_train_combined)}"
        )

    return DatasetMatrices(
        X_fit=X_fit,
        y_fit=y_fit,
        case_ids_fit=ids_fit,
        dates_fit=dates_fit,
        X_stop=X_stop,
        y_stop=y_stop,
        case_ids_stop=ids_stop,
        dates_stop=dates_stop,
        X_val=X_val,
        y_val=y_val,
        case_ids_val=ids_val,
        dates_val=dates_val,
        X_train_combined=X_train_combined,
        y_train_combined=y_train_combined,
        case_ids_train_combined=ids_train_combined,
        category_vocabularies=cat_vocab,
        feature_names=list(X_fit.columns),
        release_id=Path(release_dir).name if release_dir else DEFAULT_GOLD_RELEASE.name,
    )
