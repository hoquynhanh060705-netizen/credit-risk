"""T3 publisher: byte copies, projections, contract gate on all 9 groups, reconstruction window (PLAN V3 §2.5, R02)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from pit1_fixtures import N, case_ids, publish

from credit_risk.gold import feature_contract as fc
from credit_risk.gold import release_pit1 as rp
from credit_risk.gold.contracts import GOLD_SUBSPLITS, SUBSPLIT_TO_STEM
from credit_risk.gold.storage import GoldReleaseAlreadyExistsError, compute_file_sha256


def parquet_types(path, cols):
    schema = pq.ParquetFile(path).schema
    # physical type + whether it is a string; DuckDB adds an Int(64) annotation that pyarrow leaves implicit (same data)
    return {schema.column(i).name: (schema.column(i).physical_type, "String" in str(schema.column(i).logical_type))
            for i in range(len(schema.names)) if schema.column(i).name in cols}


def feature_file(root, group, sub):
    return root / "feature_tables" / group / f"{SUBSPLIT_TO_STEM[sub]}.parquet"


def test_unchanged_groups_are_byte_copies(tmp_path, monkeypatch):
    _, parent, new, _ = publish(tmp_path, monkeypatch)
    for group in rp.FEATURE_GROUPS:
        if group in rp.REWRITTEN_GROUPS:
            continue
        for sub in GOLD_SUBSPLITS:
            assert compute_file_sha256(feature_file(new, group, sub)) == compute_file_sha256(feature_file(parent, group, sub))
    for sub in GOLD_SUBSPLITS:  # scaffolds and labels are copied too
        name = f"scaffolds/{SUBSPLIT_TO_STEM[sub]}_scaffold.parquet"
        assert compute_file_sha256(new / name) == compute_file_sha256(parent / name)


def test_byte_copied_groups_still_pass_contract_gate(tmp_path, monkeypatch):
    with pytest.raises(fc.FeatureContractError):
        publish(tmp_path, monkeypatch, extra={"d05_bureau_a": "cba_rogue_snapshot"})  # d05 is a byte copy: only the gate can see this
    root = tmp_path / "data" / "03_gold" / "foundation"
    assert not (root / "releases" / "PIT1_TEST").exists() and not list((root / "_staging").iterdir())


def test_rewritten_groups_keep_values_order_dtypes(tmp_path, monkeypatch):
    _, parent, new, _ = publish(tmp_path, monkeypatch)
    by_group = rp.physical_columns_by_group()
    for sub in GOLD_SUBSPLITS:
        for group in rp.REWRITTEN_GROUPS:
            cols = ["case_id"] + [c for c in by_group[group] if c != fc.RECON]
            old_t, new_t = (pq.read_table(feature_file(r, group, sub), columns=cols) for r in (parent, new))
            assert new_t.column_names == old_t.column_names  # order
            assert new_t.equals(old_t.cast(new_t.schema))  # values, NaN-aware (Arrow string vs large_string is the writer, not the data)
            assert parquet_types(feature_file(new, group, sub), cols) == parquet_types(feature_file(parent, group, sub), cols)  # bool, str, double
        d07 = pq.read_table(feature_file(new, "d07_static_app", sub))
        assert d07.column_names[-1] == fc.RECON and d07.column("case_id").to_pylist() == list(case_ids(sub))
        assert d07.column(fc.RECON).to_pylist() == list(np.arange(N) % 3)


def test_hard_block_columns_absent(tmp_path, monkeypatch):
    _, _, new, manifest = publish(tmp_path, monkeypatch)
    for group in rp.FEATURE_GROUPS:
        for sub in GOLD_SUBSPLITS:
            assert not set(pq.read_schema(feature_file(new, group, sub)).names) & fc.HARD_BLOCKED
    assert manifest["physical_feature_count"] == 126 and manifest["test_rows"] == 0 and manifest["pit_certification"] == "NONE"
    assert manifest["feature_contract_sha256"] == fc.contract_sha256() and manifest["profiles"] == fc.profile_sha256s()
    assert manifest["parent_gold_release_id"] == "PARENT_W4" and len(manifest["parent_manifest_sha256"]) == 64


def test_unknown_column_fails_before_rename(tmp_path, monkeypatch):
    with pytest.raises(fc.FeatureContractError):
        publish(tmp_path, monkeypatch, extra={"d03_profile": "mystery_feature"})  # a projection must not silently drop it
    root = tmp_path / "data" / "03_gold" / "foundation"
    assert not (root / "releases" / "PIT1_TEST").exists() and not list((root / "_staging").iterdir())


def test_existing_release_not_overwritten(tmp_path, monkeypatch):
    resolver, _, new, _ = publish(tmp_path, monkeypatch)
    before = compute_file_sha256(new / "gold_release_manifest.json")
    auth = rp.Pit1Authorization.synthetic(tmp_path / "data")
    with pytest.raises(GoldReleaseAlreadyExistsError):
        rp.publish_gold_pit1_release("PIT1_TEST", "PARENT_W4", "SREL_TEST", resolver, None, auth)
    assert compute_file_sha256(new / "gold_release_manifest.json") == before


def test_recon_counts_window():
    import duckdb
    from credit_risk.models import v5_pit_remediation as R
    con = duckdb.connect()
    con.execute("CREATE TABLE src AS SELECT * FROM (VALUES (1,'2019-02-28'),(1,'2019-03-01'),(1,'2019-03-02'),(1,'2019-03-31'),"
                "(1,'2019-04-01'),(1,NULL),(2,'2019-03-31')) t(case_id, creationdate_885D)")
    ids = pd.DataFrame({"case_id": [1, 2, 3], "t0": [date(2019, 3, 31)] * 3})
    out = R.reconstruct(con, ids)
    # T0-30 (03-01) and 03-02 count; T0-31 (02-28), T0 itself, after T0 and NULL do not; absent case = 0
    assert out[fc.RECON].tolist() == [2, 0, 0] and out["case_id"].tolist() == [1, 2, 3]
