"""T1 (integration, metadata only): every column of the 9 groups of `GREL_20261118_foundation_w4_rev1` is in the contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from credit_risk.gold.feature_contract import CONTRACT, RECON

RELEASE = Path(__file__).resolve().parents[3].parent / "credit-risk-data" / "03_gold" / "foundation" / "releases" / "GREL_20261118_foundation_w4_rev1"


@pytest.mark.skipif(not RELEASE.is_dir(), reason="w4_rev1 release not on this machine")
def test_contract_matches_w4_rev1_parquet_schemas():
    import pyarrow.parquet as pq
    by_group: dict[str, list[str]] = {}
    for c in CONTRACT:
        if c.name != RECON:
            by_group.setdefault(c.group, []).append(c.name)
    groups = sorted(p.name for p in (RELEASE / "feature_tables").iterdir())
    assert groups == sorted(by_group) and len(groups) == 9
    for g in groups:
        for split in ("train_fit", "train_stop", "validation"):
            names = [n for n in pq.read_schema(RELEASE / "feature_tables" / g / f"{split}.parquet").names if n != "case_id"]
            assert names == by_group[g], (g, split)
