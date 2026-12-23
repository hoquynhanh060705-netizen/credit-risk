"""Unit tests for Challenger LightGBM Training and Benchmark Pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from credit_risk.mlops.metrics import compute_credit_risk_metrics
from credit_risk.models.dataset import (
    CATEGORICAL_COLUMNS,
    BOOLEAN_COLUMNS,
    SPLIT_ROW_COUNTS,
    get_feature_metadata,
    load_gold_split,
    prepare_dataset_matrices,
)
from credit_risk.models.train_challenger import train_challenger, run_dual_protocol_training, DatasetMatrices


def test_feature_metadata_counts():
    """Verify that the Gold features are accurately categorized across waves."""
    meta2 = get_feature_metadata(wave=2)
    assert len(meta2.all_feature_columns) == 44
    assert len(meta2.categorical_columns) == 6
    assert len(meta2.boolean_columns) == 3
    assert len(meta2.numeric_columns) == 35

    meta3 = get_feature_metadata(wave=3)
    assert len(meta3.all_feature_columns) == 110
    assert len(meta3.categorical_columns) == 9
    assert len(meta3.boolean_columns) == 5

    meta4 = get_feature_metadata(wave=4)
    assert len(meta4.all_feature_columns) == 134
    assert len(meta4.categorical_columns) == 9
    assert len(meta4.boolean_columns) == 8


def test_safe_01_boundary_enforcement():
    """Ensure that any attempt to load 'test' split raises PermissionError under SAFE-01."""
    with pytest.raises(PermissionError, match="SAFE-01"):
        load_gold_split("test")

    with pytest.raises(PermissionError, match="SAFE-01"):
        load_gold_split("test_scaffold")


def test_invalid_split_raises():
    """Ensure invalid split names raise ValueError."""
    with pytest.raises(ValueError, match="Invalid split_name"):
        load_gold_split("unknown_split")


def test_categorical_leakage_isolation():
    """Ensure unseen categories in validation are converted to NaN without mutating vocabulary."""
    fit_series = pd.Series(["A", "B", "A", "C"], name="category_col")
    val_series = pd.Series(["A", "NEW_UNSEEN", "B", None], name="category_col")

    # Vocabulary learned strictly on fit
    vocab = sorted(fit_series.dropna().unique().tolist())
    assert vocab == ["A", "B", "C"]

    cat_type = pd.CategoricalDtype(categories=vocab, ordered=False)
    encoded_val = val_series.astype(str).where(val_series.isin(vocab), other=np.nan).astype(cat_type)

    # NEW_UNSEEN must become NaN!
    assert pd.isna(encoded_val[1])
    assert encoded_val[0] == "A"
    assert encoded_val[2] == "B"
    assert pd.isna(encoded_val[3])


def test_prepare_dataset_matrices_execution_path():
    """Execute the full real data pipeline path and verify 1:1 row conservation & category types (AC-01, AC-03)."""
    matrices = prepare_dataset_matrices()

    # Exact row counts
    assert len(matrices.X_fit) == SPLIT_ROW_COUNTS["train_fit"]
    assert len(matrices.X_stop) == SPLIT_ROW_COUNTS["train_stop"]
    assert len(matrices.X_val) == SPLIT_ROW_COUNTS["validation"]
    assert len(matrices.X_train_combined) == SPLIT_ROW_COUNTS["train_fit"] + SPLIT_ROW_COUNTS["train_stop"]

    # 1:1 Primary key uniqueness
    assert matrices.case_ids_fit.is_unique
    assert matrices.case_ids_stop.is_unique
    assert matrices.case_ids_val.is_unique

    # Disjoint splits
    set_fit = set(matrices.case_ids_fit)
    set_stop = set(matrices.case_ids_stop)
    set_val = set(matrices.case_ids_val)
    assert set_fit.isdisjoint(set_stop)
    assert set_fit.isdisjoint(set_val)
    assert set_stop.isdisjoint(set_val)

    # Target validity
    assert not np.isnan(matrices.y_fit).any()
    assert not np.isnan(matrices.y_stop).any()
    assert not np.isnan(matrices.y_val).any()
    assert set(np.unique(matrices.y_val)).issubset({0, 1})

    # Categorical dtypes enforced
    meta = get_feature_metadata(wave=4)
    for col in meta.categorical_columns:
        assert isinstance(matrices.X_fit[col].dtype, pd.CategoricalDtype)
        assert isinstance(matrices.X_val[col].dtype, pd.CategoricalDtype)


def test_challenger_training_on_synthetic_data(tmp_path: Path):
    """Test full training workflow on synthetic mock matrices."""
    rng = np.random.RandomState(42)
    n_fit = 200
    n_stop = 80
    n_val = 100

    meta = get_feature_metadata()
    cols = meta.all_feature_columns

    def make_mock_df(n: int) -> pd.DataFrame:
        data = {}
        for c in cols:
            if c in meta.categorical_columns:
                data[c] = pd.Series(rng.choice(["type_a", "type_b"], size=n), dtype="category")
            elif c in meta.boolean_columns:
                data[c] = rng.choice([True, False], size=n)
            else:
                data[c] = rng.randn(n)
        return pd.DataFrame(data)

    X_fit = make_mock_df(n_fit)
    y_fit = rng.choice([0, 1], size=n_fit, p=[0.95, 0.05])
    if y_fit.sum() == 0:
        y_fit[0] = 1

    X_stop = make_mock_df(n_stop)
    y_stop = rng.choice([0, 1], size=n_stop, p=[0.95, 0.05])
    if y_stop.sum() == 0:
        y_stop[0] = 1

    X_val = make_mock_df(n_val)
    y_val = rng.choice([0, 1], size=n_val, p=[0.95, 0.05])
    if y_val.sum() == 0:
        y_val[0] = 1

    mock_matrices = DatasetMatrices(
        X_fit=X_fit,
        y_fit=y_fit,
        case_ids_fit=pd.Series(range(n_fit)),
        dates_fit=pd.Series(["2020-01-01"] * n_fit),
        X_stop=X_stop,
        y_stop=y_stop,
        case_ids_stop=pd.Series(range(n_fit, n_fit + n_stop)),
        dates_stop=pd.Series(["2020-02-01"] * n_stop),
        X_val=X_val,
        y_val=y_val,
        case_ids_val=pd.Series(range(n_fit + n_stop, n_fit + n_stop + n_val)),
        dates_val=pd.Series(["2020-03-01"] * n_val),
        X_train_combined=pd.concat([X_fit, X_stop], axis=0, ignore_index=True),
        y_train_combined=np.concatenate([y_fit, y_stop]),
        case_ids_train_combined=pd.Series(range(n_fit + n_stop)),
        category_vocabularies={},
        feature_names=cols,
    )

    fast_params = {
        "n_estimators": 10,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "min_child_samples": 5,
        "random_state": 42,
        "verbosity": -1,
    }

    # Test Dual Protocol and Model Identity Separation (AC-04, AC-07)
    res_dict = run_dual_protocol_training(
        dataset=mock_matrices,
        output_dir=tmp_path,
    )

    assert "clean_3way" in res_dict
    assert "sample_parity" in res_dict

    # model.txt MUST match clean_3way exactly (canonical identity)
    model_txt = tmp_path / "model.txt"
    model_clean = tmp_path / "model_clean_3way.txt"
    model_parity = tmp_path / "model_sample_parity.txt"

    assert model_txt.exists()
    assert model_clean.exists()
    assert model_parity.exists()

    # Byte-exact identity check: model.txt MUST equal model_clean_3way.txt
    assert model_txt.read_bytes() == model_clean.read_bytes()
    assert res_dict["clean_3way"].validation_metrics["roc_auc"] >= 0.0
