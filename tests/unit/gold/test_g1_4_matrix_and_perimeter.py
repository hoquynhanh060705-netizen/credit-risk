"""G1.4: fail-closed Gold loader and label-separated V5 model matrices (synthetic Gold release, runs in seconds)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.gold.contracts import GoldManifestIntegrityError
from credit_risk.gold.storage import verify_gold_manifest_artifacts
from credit_risk.models import dataset
from credit_risk.models.dataset import (
    get_feature_metadata,
    load_gold_split,
    validate_feature_matrix_contract,
)
from credit_risk.models.matrix_builder import build_model_matrix_v5, cast_v5_numeric

RELEASE_ID = "GREL_SYNTH_W4"
SPLIT_ROWS = {"train_fit": 8, "train_stop": 4, "validation": 4}
META = get_feature_metadata(wave=4)
CASE_BASE = {"train_fit": 1000, "train_stop": 2000, "validation": 3000}
# Per-column categorical values: validation adds an unseen level ("UNSEEN") and omits "B".
CATS = {c: ["A", "B", "C"] for c in META.categorical_columns}


def _write_release(root: Path) -> Path:
    rel = root / RELEASE_ID
    for d in ("scaffolds", "labels", "feature_tables/d08_cashflow_liquidity"):
        (rel / d).mkdir(parents=True)
    rng = np.random.default_rng(7)
    labels = []
    for split, n in SPLIT_ROWS.items():
        ids = [CASE_BASE[split] + i for i in range(n)]
        dates = [f"2020-01-{i + 1:02d}" for i in range(n)]
        pq.write_table(
            pa.table({"case_id": ids, "date_decision": dates, "internal_subsplit": [split.upper()] * n}),
            rel / "scaffolds" / f"{split}_scaffold.parquet",
        )
        labels.append(pd.DataFrame({"case_id": ids, "target": [i % 2 for i in range(n)], "date_decision": dates}))
        data: dict[str, list] = {"case_id": ids}
        for c in META.numeric_columns:
            vals = rng.normal(size=n).round(3).tolist()
            vals[0] = None  # NaN must survive the float32 cast
            data[c] = vals
        for c in META.categorical_columns:
            if split == "validation":
                data[c] = ["A", "UNSEEN", "C", None][:n]
            else:
                data[c] = [CATS[c][i % 3] for i in range(n)]
        for c in META.boolean_columns:
            data[c] = [bool(i % 2) for i in range(n)]
        pq.write_table(pa.table(data), rel / "feature_tables" / "d08_cashflow_liquidity" / f"{split}.parquet")
    pq.write_table(pa.Table.from_pandas(pd.concat(labels, ignore_index=True), preserve_index=False), rel / "labels" / "gold_labels.parquet")
    artifacts = {
        p.relative_to(rel).as_posix(): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in sorted(rel.rglob("*.parquet"))
    }
    (rel / "gold_release_manifest.json").write_text(
        json.dumps({"gold_release_id": RELEASE_ID, "artifacts": artifacts}), encoding="utf-8"
    )
    return rel


@pytest.fixture
def release(tmp_path: Path, monkeypatch) -> Path:
    for split, n in SPLIT_ROWS.items():
        monkeypatch.setitem(dataset.SPLIT_ROW_COUNTS, split, n)
    return _write_release(tmp_path)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _build(release: Path, out: Path, mirror: Path | None = None) -> dict:
    return build_model_matrix_v5(release, RELEASE_ID, _sha(release / "gold_release_manifest.json"), out, mirror)


def test_explicit_missing_release_dir_fails_closed(tmp_path: Path) -> None:
    missing = tmp_path / "GREL_DOES_NOT_EXIST"
    # Must raise even though the default W4 release (a valid fallback) may exist on this machine.
    with pytest.raises(FileNotFoundError, match="Explicit release_dir not found"):
        load_gold_split("train_fit", release_dir=missing)


def test_matrix_x_y_separation_and_134_columns(release: Path, tmp_path: Path) -> None:
    _build(release, tmp_path / "out")
    assert len(META.all_feature_columns) == 134
    for split in SPLIT_ROWS:
        x = pq.read_table(tmp_path / "out" / f"X_{split}_v2.parquet")
        y = pq.read_table(tmp_path / "out" / f"y_{split}_v2.parquet")
        assert x.column_names == ["case_id"] + META.all_feature_columns
        assert not {"target", "date_decision"} & set(x.column_names)
        assert y.column_names == ["case_id", "target", "date_decision"]
        assert x.schema.field("case_id").type == pa.int64() and y.schema.field("target").type == pa.int32()


def test_parquet_roundtrip_preserves_categorical_dtype(release: Path, tmp_path: Path) -> None:
    manifest = _build(release, tmp_path / "out")
    vocab = json.loads((tmp_path / "out" / "categorical_vocabulary_v2.json").read_text(encoding="utf-8"))
    xv = pd.read_parquet(tmp_path / "out" / "X_validation_v2.parquet")
    assert manifest["rows"] == SPLIT_ROWS
    for col in META.categorical_columns:
        assert isinstance(xv[col].dtype, pd.CategoricalDtype)
        assert xv[col].cat.categories.tolist() == vocab[col] == ["A", "B", "C"]  # "B" absent from validation, kept
    assert xv[META.categorical_columns[0]].iloc[1] is np.nan or pd.isna(xv[META.categorical_columns[0]].iloc[1])  # UNSEEN -> NaN
    assert all(xv[c].dtype == np.float32 for c in META.numeric_columns)
    assert all(xv[c].dtype == bool for c in META.boolean_columns)


def test_bidirectional_case_id_conservation(release: Path, tmp_path: Path) -> None:
    _build(release, tmp_path / "out")
    for split, n in SPLIT_ROWS.items():
        scaffold = set(pq.read_table(release / "scaffolds" / f"{split}_scaffold.parquet", columns=["case_id"]).column(0).to_pylist())
        for prefix in ("X", "y"):
            ids = pq.read_table(tmp_path / "out" / f"{prefix}_{split}_v2.parquet", columns=["case_id"]).column(0).to_pylist()
            assert len(ids) == n and set(ids) == scaffold


def test_vocab_determinism_sha256(release: Path, tmp_path: Path) -> None:
    a = _build(release, tmp_path / "a")
    b = _build(release, tmp_path / "b")
    assert a["vocab_sha256"] == b["vocab_sha256"]
    assert (tmp_path / "a" / "categorical_vocabulary_v2.json").read_bytes() == (tmp_path / "b" / "categorical_vocabulary_v2.json").read_bytes()
    assert {k: v["sha256"] for k, v in a["files"].items()} == {k: v["sha256"] for k, v in b["files"].items()}


def test_shared_cast_v5_numeric_parity(release: Path, tmp_path: Path) -> None:
    _build(release, tmp_path / "out")
    raw_x, *_ = load_gold_split("validation", release_dir=release)
    serving = cast_v5_numeric(raw_x, META.numeric_columns)  # independent (serving-path) call of the shared function
    built = pd.read_parquet(tmp_path / "out" / "X_validation_v2.parquet")
    for col in META.numeric_columns:
        assert serving[col].dtype == np.float32 and built[col].dtype == np.float32
        np.testing.assert_array_equal(serving[col].to_numpy(), built[col].to_numpy())  # NaN-aware equality
    assert np.isnan(built[META.numeric_columns[0]].iloc[0])  # NaN preserved

    # wrong manifest hash -> fail closed
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_model_matrix_v5(release, RELEASE_ID, "0" * 64, tmp_path / "bad")


def test_tampered_gold_artifact_fails_closed(release: Path, tmp_path: Path) -> None:
    """R13: editing one payload value (same schema/rows) leaves the manifest file untouched but must still fail."""
    assert verify_gold_manifest_artifacts(release)["artifacts_verified"] == len(list(release.rglob("*.parquet")))

    target = release / "feature_tables" / "d08_cashflow_liquidity" / "train_fit.parquet"
    table = pq.read_table(target)
    col = META.numeric_columns[1]
    values = table.column(col).to_pylist()
    values[3] = 123456.789  # tamper one cell
    tampered = table.set_column(table.schema.get_field_index(col), col, pa.array(values, type=table.schema.field(col).type))
    assert tampered.schema == table.schema and tampered.num_rows == table.num_rows
    pq.write_table(tampered, target)

    with pytest.raises(GoldManifestIntegrityError, match="SHA-256 mismatch"):
        verify_gold_manifest_artifacts(release)
    with pytest.raises(GoldManifestIntegrityError, match="SHA-256 mismatch"):  # manifest-file SHA still matches
        _build(release, tmp_path / "out")
    assert not (tmp_path / "out" / "X_train_fit_v2.parquet").exists()  # nothing was loaded or written

    target.unlink()  # a missing payload is also rejected
    with pytest.raises(GoldManifestIntegrityError, match="missing on disk"):
        verify_gold_manifest_artifacts(release)


# ---------------------------------------------------------------------------
# Data Contracts & Invariants: Join Cardinality & Feature Matrix Schema Tests
# ---------------------------------------------------------------------------

def test_n_feature_table_join_cardinality_explosion_fails_closed(release: Path) -> None:
    """If a feature table produces duplicate rows (1:N join explosion), load_gold_split fails closed."""
    target = release / "feature_tables" / "d08_cashflow_liquidity" / "train_fit.parquet"
    table = pq.read_table(target)
    # Join explosion duplicating case_id 1000: LEFT JOIN explodes row count (8 -> 9), row conservation check fires
    duplicated_rows = pa.concat_tables([table, table.slice(0, 1)])
    pq.write_table(duplicated_rows, target)
    with pytest.raises(ValueError, match="Row conservation violation for train_fit: expected 8, got 9"):
        load_gold_split("train_fit", release_dir=release)


def test_validate_feature_matrix_contract_positive(release: Path, tmp_path: Path) -> None:
    """Positive test: Valid matrix produced by build_model_matrix_v5 conforms to contract."""
    _build(release, tmp_path / "out")
    x = pd.read_parquet(tmp_path / "out" / "X_train_fit_v2.parquet")
    # Must pass without raising any exception
    validate_feature_matrix_contract(x, expected_rows=SPLIT_ROWS["train_fit"], wave=4)


def test_n_feature_matrix_contract_catches_duplicate_case_id(release: Path, tmp_path: Path) -> None:
    """Contract fails closed if case_id contains duplicates."""
    _build(release, tmp_path / "out")
    x = pd.read_parquet(tmp_path / "out" / "X_train_fit_v2.parquet")
    x_dup = pd.concat([x, x.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="case_id uniqueness breached"):
        validate_feature_matrix_contract(x_dup, wave=4)


def test_n_feature_matrix_contract_catches_forbidden_target_leak(release: Path, tmp_path: Path) -> None:
    """Contract fails closed if target or target_amount is leaked into feature matrix."""
    _build(release, tmp_path / "out")
    x = pd.read_parquet(tmp_path / "out" / "X_train_fit_v2.parquet")
    x["target"] = 0
    with pytest.raises(ValueError, match="forbidden column.*target"):
        validate_feature_matrix_contract(x, wave=4)


def test_n_feature_matrix_contract_catches_missing_columns(release: Path, tmp_path: Path) -> None:
    """Contract fails closed if required features are omitted from the 134-feature contract."""
    _build(release, tmp_path / "out")
    x = pd.read_parquet(tmp_path / "out" / "X_train_fit_v2.parquet")
    x_missing = x.drop(columns=[META.numeric_columns[0]])
    with pytest.raises(ValueError, match="missing.*required feature column"):
        validate_feature_matrix_contract(x_missing, wave=4)


def test_n_feature_matrix_contract_catches_dtype_corruption(release: Path, tmp_path: Path) -> None:
    """Contract fails closed if a numeric column is corrupted with non-float dtype (e.g. string)."""
    _build(release, tmp_path / "out")
    x = pd.read_parquet(tmp_path / "out" / "X_train_fit_v2.parquet")
    x[META.numeric_columns[0]] = "corrupt_string"
    with pytest.raises(TypeError, match="expected float"):
        validate_feature_matrix_contract(x, wave=4)


def test_n_feature_matrix_contract_catches_non_integer_case_id(release: Path, tmp_path: Path) -> None:
    """F-01: Contract fails closed if case_id is float64 or string despite being unique and non-null."""
    _build(release, tmp_path / "out")
    x = pd.read_parquet(tmp_path / "out" / "X_train_fit_v2.parquet")

    # Case 1: float64 case_id (e.g. [1001.0, 1002.0, ...])
    x_float = x.copy()
    x_float["case_id"] = x_float["case_id"].astype("float64")
    with pytest.raises(TypeError, match="case_id.*must be integer type"):
        validate_feature_matrix_contract(x_float, wave=4)

    # Case 2: string case_id (e.g. ['1001', '1002', ...])
    x_str = x.copy()
    x_str["case_id"] = x_str["case_id"].astype(str)
    with pytest.raises(TypeError, match="case_id.*must be integer type"):
        validate_feature_matrix_contract(x_str, wave=4)


def test_n_feature_matrix_contract_catches_uncategorized_column(release: Path, tmp_path: Path) -> None:
    """F-02: Contract fails closed if a categorical column is not encoded to CategoricalDtype."""
    _build(release, tmp_path / "out")
    x = pd.read_parquet(tmp_path / "out" / "X_train_fit_v2.parquet")
    cat_col = META.categorical_columns[0]
    # Corrupt to plain object/string (e.g. ['A', 'B', 'C'])
    x[cat_col] = x[cat_col].astype("object")
    with pytest.raises(TypeError, match=f"categorical column '{cat_col}'.*expected CategoricalDtype"):
        validate_feature_matrix_contract(x, wave=4)


