"""The B1-B3 verdicts rest on `compare` and the Bronze view: prove both can see a difference."""

import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[2] / "scripts"))
from benchmark_phase2 import canonical_view_sql, compare  # noqa: E402


def _write(tmp_path: Path, name: str, **columns) -> str:
    path = tmp_path / f"{name}.parquet"
    pd.DataFrame(columns).to_parquet(path, index=False)
    return str(path)


def test_compare_reports_values_nulls_rows_and_schema(tmp_path: Path) -> None:
    a = _write(tmp_path, "a", case_id=[1, 2, 3], x=[1.0, None, 3.0])
    same = compare(a, _write(tmp_path, "same", case_id=[3, 1, 2], x=[3.0, 1.0, None]), ["case_id"])
    assert same["identical"] and same["rows"] == [3, 3]

    value = compare(a, _write(tmp_path, "v", case_id=[1, 2, 3], x=[1.0, None, 3.5]), ["case_id"])
    assert not value["identical"] and value["mismatched_values"] == {"x": 1}
    assert value["max_rel_diff"] == {"x": 0.5 / 3.0}

    null = compare(a, _write(tmp_path, "n", case_id=[1, 2, 3], x=[1.0, 2.0, 3.0]), ["case_id"])
    assert not null["identical"] and null["null_counts_differ"] == {"x": [1, 0]}

    rows = compare(a, _write(tmp_path, "r", case_id=[1, 2], x=[1.0, None]), ["case_id"])
    assert not rows["identical"] and rows["unmatched_keys"] == 1

    schema = compare(a, _write(tmp_path, "s", case_id=[1, 2, 3], y=[1.0, None, 3.0]), ["case_id"])
    assert not schema["identical"] and not schema["schema_equal"]


def test_compare_at_float32_ignores_only_sub_float32_noise(tmp_path: Path) -> None:
    a = _write(tmp_path, "a", case_id=[1], x=[0.1 + 0.2])
    b = _write(tmp_path, "b", case_id=[1], x=[0.3])
    assert not compare(a, b, ["case_id"])["identical"]
    assert compare(a, b, ["case_id"], as_float32=True)["identical"]
    c = _write(tmp_path, "c", case_id=[1], x=[0.3001])
    assert not compare(a, c, ["case_id"], as_float32=True)["identical"]


def test_canonical_view_casts_and_nulls_non_finite_values(tmp_path: Path) -> None:
    src = str(tmp_path / "bronze.parquet")  # written by DuckDB: pandas would turn NaN into NULL
    duckdb.sql("SELECT * FROM (VALUES (1, 'nan'::DOUBLE, 'a'), (2, 'inf'::DOUBLE, 'b'), (3, 2.0, 'c')) t(case_id, x, extra)").write_parquet(src)
    contract = {"case_id": "BIGINT", "x": "DOUBLE"}
    safe = duckdb.sql(canonical_view_sql([src], contract, safe_null=True)).df()
    assert list(safe.columns) == ["case_id", "x"] and safe["x"].isna().sum() == 2
    raw = duckdb.sql(canonical_view_sql([src], contract, safe_null=False) + " WHERE isnan(x) OR isinf(x)").fetchall()
    assert len(raw) == 2
