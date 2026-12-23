"""Synthetic Gold parent release for the pit1 tests (never touches real data)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.gold import feature_contract as fc
from credit_risk.gold import release_pit1 as rp
from credit_risk.gold.contracts import GOLD_SUBSPLITS, SUBSPLIT_TO_STEM
from credit_risk.gold.release_pit1 import FEATURE_GROUPS
from credit_risk.gold.storage import GoldStorageResolver, compute_file_sha256
from credit_risk.models.dataset import get_feature_metadata

BASE_IDS = {"TRAIN_FIT": 0, "TRAIN_STOP": 100, "VALIDATION": 200}
DATES = {"TRAIN_FIT": "2019-03-15", "TRAIN_STOP": "2019-11-15", "VALIDATION": "2020-02-15"}
N = 6


def case_ids(sub: str) -> np.ndarray:
    return np.arange(1, N + 1, dtype="int64") + BASE_IDS[sub]


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)


def group_frame(group: str, sub: str, extra: Mapping[str, str] | None = None) -> pd.DataFrame:
    meta = get_feature_metadata(wave=4)
    df = pd.DataFrame({"case_id": case_ids(sub)})
    for k, c in enumerate(c for c in fc.CONTRACT if c.group == group and c.name != fc.RECON):
        if c.name in meta.boolean_columns:
            df[c.name] = np.arange(N) % 2 == 0
        elif c.name in meta.categorical_columns:
            df[c.name] = [f"cat{i % 3}" for i in range(N)]
        else:
            col = np.arange(N, dtype="float64") * 1.5 + k
            col[0] = np.nan if k % 3 == 0 else col[0]
            df[c.name] = col
    if extra and group in extra:
        df[extra[group]] = np.arange(N, dtype="float64")
    return df


def make_parent_release(data_root: Path, release_id: str = "PARENT_W4", extra: Mapping[str, str] | None = None,
                        silver_release_id: str = "SREL_TEST", subsplit_labels: Mapping[str, str] | None = None) -> tuple[GoldStorageResolver, Path]:
    """Committed Gold release with 3 splits x 9 groups; `extra` = {group: rogue column} injected into the feature tables."""
    resolver = GoldStorageResolver(data_root=data_root)
    root = resolver.get_release_dir(release_id)
    layout = resolver.get_layout(root)
    for d in (layout.labels_dir, layout.scaffolds_dir, layout.feature_tables_dir, layout.diagnostics_dir):
        d.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict] = {}

    def register(path: Path) -> None:
        artifacts[path.relative_to(root).as_posix()] = {"sha256": compute_file_sha256(path), "rows": pq.ParquetFile(path).metadata.num_rows,
                                                        "size_bytes": path.stat().st_size}

    _write(pd.DataFrame({"case_id": np.concatenate([case_ids(s) for s in GOLD_SUBSPLITS]), "target": 0,
                         "date_decision": np.concatenate([[DATES[s]] * N for s in GOLD_SUBSPLITS])}), layout.labels_file)
    register(layout.labels_file)
    for sub in GOLD_SUBSPLITS:
        _write(pd.DataFrame({"case_id": case_ids(sub), "date_decision": DATES[sub], "internal_subsplit": (subsplit_labels or {}).get(sub, sub)}),
               layout.get_scaffold_file(sub))
        register(layout.get_scaffold_file(sub))
        for group in FEATURE_GROUPS:
            _write(group_frame(group, sub, extra), layout.get_feature_file(group, sub))
            register(layout.get_feature_file(group, sub))
    for path in (layout.pit_audit_file, layout.mnar_summary_file):
        _write(pd.DataFrame({"group": ["x"], "n": [1]}), path)
        register(path)
    (layout.diagnostics_dir / "wave3_wave4_pit_filter_counts.json").write_text("{}", encoding="utf-8")
    layout.manifest_file.write_text(json.dumps({"gold_release_id": release_id, "source_silver_release_id": silver_release_id, "status": "COMMITTED",
                                                "temporal_pit_status": "T", "chronology_disclaimer": "C", "artifacts": artifacts}), encoding="utf-8")
    layout.success_marker_file.write_text("{}", encoding="utf-8")
    return resolver, root


def patch_publisher(monkeypatch) -> None:
    recon = {s: pd.DataFrame({"case_id": case_ids(s), fc.RECON: (np.arange(N) % 3).astype("int64")}) for s in GOLD_SUBSPLITS}
    monkeypatch.setattr(rp, "verify_upstream_silver_release", lambda *a, **k: None)
    monkeypatch.setattr(rp, "resolve_silver_split_map_path", lambda *a, **k: None)
    monkeypatch.setattr(rp, "verify_scaffolds_and_labels_against_split_map", lambda **k: None)
    monkeypatch.setattr(rp, "_reconstruct_all", lambda *a, **k: recon)


def publish(tmp_path: Path, monkeypatch, extra=None, release_id: str = "PIT1_TEST", subsplit_labels=None):
    data_root = tmp_path / "data"
    resolver, parent = make_parent_release(data_root, extra=extra, subsplit_labels=subsplit_labels)
    patch_publisher(monkeypatch)
    auth = rp.Pit1Authorization.synthetic(data_root)
    manifest = rp.publish_gold_pit1_release(release_id, "PARENT_W4", "SREL_TEST", resolver, None, auth)
    return resolver, parent, resolver.get_release_dir(release_id), manifest
