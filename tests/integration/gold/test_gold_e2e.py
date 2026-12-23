"""End-to-End Integration Tests for Gold Foundation Release Publication & Readers."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from credit_risk.gold import (
    CHRONOLOGY_DISCLAIMER_CONSTANT,
    TEMPORAL_PIT_STATUS_CONSTANT,
    ForbiddenGoldSplitError,
    GoldFeatureGroupSpec,
    GoldManifestIntegrityError,
    GoldReleaseNotCommittedError,
    GoldStorageResolver,
    publish_gold_foundation_release,
    read_gold_feature_table,
    read_gold_labels,
    verify_gold_foundation_release,
)
from credit_risk.silver.storage import SilverStorageResolver
from tests.unit.gold.test_gold_foundation import _build_synthetic_full_silver_release


def test_gold_foundation_e2e_publish_and_fail_closed_readers(tmp_path: Path) -> None:
    """E2E verification of AC-01..AC-06 across full release publication and fail-closed reads."""
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    gold_res = GoldStorageResolver(data_root=tmp_path)
    silver_rel_id = "SREL_E2E_GOLD_01"
    gold_rel_id = "GREL_E2E_GOLD_01"

    _build_synthetic_full_silver_release(silver_res, silver_rel_id)

    spec = GoldFeatureGroupSpec(
        feature_group_name="applprev_summary",
        source_table_name="applprev_1",
        numeric_columns=("annuity_853A",),
        pit_date_columns=("creationdate_885D",),
        requires_pit_filter=True,
    )

    manifest = publish_gold_foundation_release(
        gold_release_id=gold_rel_id,
        silver_release_id=silver_rel_id,
        gold_resolver=gold_res,
        silver_resolver=silver_res,
        feature_group_specs=[spec],
    )

    assert manifest["gold_release_id"] == gold_rel_id
    assert manifest["source_silver_release_id"] == silver_rel_id
    assert manifest["status"] == "COMMITTED"
    assert manifest["temporal_pit_status"] == TEMPORAL_PIT_STATUS_CONSTANT
    assert manifest["chronology_disclaimer"] == CHRONOLOGY_DISCLAIMER_CONSTANT

    verified = verify_gold_foundation_release(gold_rel_id, gold_res)
    assert verified["status"] == "COMMITTED"

    con = duckdb.connect()
    try:
        # Read feature tables across all 3 physical subsplits
        tf_rel = read_gold_feature_table(
            gold_rel_id, "applprev_summary", "TRAIN_FIT", gold_res, con=con
        )
        ts_rel = read_gold_feature_table(
            gold_rel_id, "applprev_summary", "TRAIN_STOP", gold_res, con=con
        )
        val_rel = read_gold_feature_table(
            gold_rel_id, "applprev_summary", "VALIDATION", gold_res, con=con
        )

        assert "target" not in tf_rel.columns
        assert tf_rel.count("*").fetchone()[0] == 5
        assert ts_rel.count("*").fetchone()[0] == 1
        assert val_rel.count("*").fetchone()[0] == 1

        # Read isolated labels with allowlist
        lbl_train = read_gold_labels(
            gold_rel_id, ["TRAIN_FIT", "TRAIN_STOP"], gold_res, con=con
        )
        assert lbl_train.count("*").fetchone()[0] == 6

        lbl_all = read_gold_labels(
            gold_rel_id, ["TRAIN", "VALIDATION"], gold_res, con=con
        )
        assert lbl_all.count("*").fetchone()[0] == 7

        # Reject reading labels with QUARANTINED_INTERNAL_TEST
        with pytest.raises(ForbiddenGoldSplitError):
            read_gold_labels(
                gold_rel_id, ["QUARANTINED_INTERNAL_TEST"], gold_res, con=con
            )
    finally:
        con.close()

    # Tamper with a feature parquet file -> verify_gold_foundation_release and reader must fail-closed
    layout = gold_res.get_layout(gold_res.get_release_dir(gold_rel_id))
    val_feat_file = layout.get_feature_file("applprev_summary", "VALIDATION")
    orig_bytes = val_feat_file.read_bytes()
    val_feat_file.write_bytes(orig_bytes + b"corrupt")

    with pytest.raises(GoldManifestIntegrityError, match="SHA256 mismatch"):
        read_gold_feature_table(gold_rel_id, "applprev_summary", "VALIDATION", gold_res)

    # Restore bytes, then delete _SUCCESS_GOLD_FOUNDATION marker -> reader must fail-closed
    val_feat_file.write_bytes(orig_bytes)
    verify_gold_foundation_release(gold_rel_id, gold_res)

    layout.success_marker_file.unlink()
    with pytest.raises(
        GoldReleaseNotCommittedError, match="Missing _SUCCESS_GOLD_FOUNDATION"
    ):
        read_gold_feature_table(gold_rel_id, "applprev_summary", "VALIDATION", gold_res)
