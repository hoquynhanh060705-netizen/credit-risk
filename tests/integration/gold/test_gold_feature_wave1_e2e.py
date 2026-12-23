"""End-to-End Integration Tests for Gold Feature Wave 1 Release Publication & Readers."""

from __future__ import annotations

from pathlib import Path
import duckdb
import pytest

from credit_risk.gold.contracts import (
    CHRONOLOGY_DISCLAIMER_CONSTANT,
    TEMPORAL_PIT_STATUS_CONSTANT,
    GoldManifestIntegrityError,
    GoldReleaseNotCommittedError,
)
from credit_risk.gold.feature_wave1 import (
    publish_gold_wave1_release,
    read_d01_applprev_features,
)
from credit_risk.gold.lifecycle import (
    read_gold_feature_table,
    read_gold_labels,
    verify_gold_foundation_release,
)
from credit_risk.gold.storage import GoldStorageResolver
from credit_risk.silver.storage import SilverStorageResolver
from tests.unit.gold.test_gold_feature_wave1 import _build_synthetic_wave1_silver_release


def test_gold_wave1_e2e_publication_and_readers(tmp_path: Path) -> None:
    """E2E verification of Wave 1 publication, schema footers, and fail-closed readers."""
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    gold_res = GoldStorageResolver(data_root=tmp_path)
    silver_rel_id = "SREL_E2E_W1_01"
    gold_rel_id = "GREL_E2E_W1_01"

    _build_synthetic_wave1_silver_release(silver_res, silver_rel_id)

    # 1. Publish Wave 1
    publish_gold_wave1_release(
        gold_release_id=gold_rel_id,
        silver_release_id=silver_rel_id,
        gold_resolver=gold_res,
        silver_resolver=silver_res,
    )

    # 2. Verify release status and manifest constants
    verified = verify_gold_foundation_release(gold_rel_id, gold_res)
    assert verified["status"] == "COMMITTED"
    assert verified["temporal_pit_status"] == TEMPORAL_PIT_STATUS_CONSTANT
    assert verified["chronology_disclaimer"] == CHRONOLOGY_DISCLAIMER_CONSTANT
    assert verified["feature_groups"] == ["d01_applprev"]

    con = duckdb.connect()
    try:
        # 3. Read feature tables across subsplits
        tf_rel = read_d01_applprev_features(gold_rel_id, "TRAIN_FIT", gold_res, con=con)
        ts_rel = read_d01_applprev_features(gold_rel_id, "TRAIN_STOP", gold_res, con=con)
        val_rel = read_d01_applprev_features(gold_rel_id, "VALIDATION", gold_res, con=con)

        assert "target" not in tf_rel.columns
        assert "target_amount" not in tf_rel.columns
        assert tf_rel.count("*").fetchone()[0] == 5
        assert ts_rel.count("*").fetchone()[0] == 1
        assert val_rel.count("*").fetchone()[0] == 1

        # Check expected schema: 1 case_id + 2 flags/counts + 4 vars * 5 metrics = 23 columns
        cols = set(tf_rel.columns)
        assert len(cols) == 23
        assert "has_d01_applprev_records" in cols
        assert "d01_applprev_record_count" in cols
        for metric in ["nonnull_count", "sum", "avg", "min", "max"]:
            assert f"d01_applprev_annuity_853A_{metric}" in cols
            assert f"d01_applprev_credamount_590A_{metric}" in cols
            assert f"d01_applprev_currdebt_94A_{metric}" in cols
            assert f"d01_applprev_actualdpd_943P_{metric}" in cols
    finally:
        con.close()

    # 4. Tamper detection: modify a parquet file and assert fail-closed
    layout = gold_res.get_layout(gold_res.get_release_dir(gold_rel_id))
    feat_file = layout.get_feature_file("d01_applprev", "VALIDATION")
    orig_bytes = feat_file.read_bytes()
    feat_file.write_bytes(orig_bytes + b"_tampered_data")

    with pytest.raises(GoldManifestIntegrityError, match="SHA256 mismatch"):
        read_d01_applprev_features(gold_rel_id, "VALIDATION", gold_res)

    # 5. Restore file and assert clean read passes
    feat_file.write_bytes(orig_bytes)
    verify_gold_foundation_release(gold_rel_id, gold_res)

    # 6. Unlink marker and assert reader fails-closed
    layout.success_marker_file.unlink()
    with pytest.raises(GoldReleaseNotCommittedError, match="Missing _SUCCESS_GOLD_FOUNDATION"):
        read_d01_applprev_features(gold_rel_id, "VALIDATION", gold_res)
