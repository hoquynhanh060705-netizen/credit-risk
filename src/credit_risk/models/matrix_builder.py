"""Model matrix V5 builder: label-separated X/y Parquet matrices from a pinned Gold release (G1.4).

Fail-closed: the Gold release id and manifest SHA-256 must match the lock, categorical vocabulary is learned on
`train_fit` only, and splits are processed one at a time to keep RAM low.
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from credit_risk.gold.storage import verify_gold_manifest_artifacts
from credit_risk.models import dataset
from credit_risk.models.dataset import (
    CATEGORICAL_COLUMNS_W4,
    get_feature_metadata,
    load_gold_split,
    validate_feature_matrix_contract,
)

SPLITS: tuple[str, ...] = ("train_fit", "train_stop", "validation")
VOCAB_FILE = "categorical_vocabulary_v2.json"
MANIFEST_FILE = "matrix_manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cast_v5_numeric(df: pd.DataFrame, numeric_columns: Sequence[str]) -> pd.DataFrame:
    """Pure shared cast (training matrix and V5 serving): numeric columns -> float32, NaN preserved."""
    return df.astype({c: np.float32 for c in numeric_columns})


def fit_vocabulary(x_fit: pd.DataFrame, categorical_columns: Sequence[str]) -> dict[str, list[str]]:
    """Alphabetically sorted vocabulary per categorical column, from the given (train_fit) frame only."""
    vocab: dict[str, list[str]] = {}
    for col in sorted(categorical_columns):
        vocab[col] = sorted({str(v) for v in x_fit[col].dropna().unique() if str(v).strip() != ""})
    return vocab


def vocab_sha256(vocab: dict[str, list[str]]) -> str:
    return hashlib.sha256(json.dumps(vocab, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def encode_features(
    x: pd.DataFrame, vocab: dict[str, list[str]], numeric: Sequence[str], booleans: Sequence[str]
) -> pd.DataFrame:
    """Apply the frozen vocabulary (unseen -> NaN), bool casts and the shared float32 cast."""
    out = cast_v5_numeric(x, numeric)
    for col, cats in vocab.items():
        s = x[col].astype("object")
        out[col] = s.where(s.isin(cats), other=np.nan).astype(pd.CategoricalDtype(categories=cats, ordered=False))
    for col in booleans:
        out[col] = x[col].astype(bool)
    return out


def build_model_matrix_v5(
    gold_release_dir: Path,
    expected_release_id: str,
    expected_manifest_sha256: str,
    output_dir: Path,
    vocab_mirror_path: Path | None = None,
) -> dict[str, Any]:
    """Write X_<split>_v2 / y_<split>_v2 Parquet files, the vocabulary and `matrix_manifest.json`.

    `vocab_mirror_path` (optional directory) receives copies of the vocabulary and the matrix manifest.
    """
    gold_release_dir = Path(gold_release_dir)
    output_dir = Path(output_dir)
    manifest_path = gold_release_dir / "gold_release_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Gold release manifest not found: {manifest_path}")
    actual_sha = _sha256(manifest_path)
    release_id = json.loads(manifest_path.read_text(encoding="utf-8")).get("gold_release_id")
    if release_id != expected_release_id:
        raise ValueError(f"Gold release id mismatch: expected {expected_release_id!r}, found {release_id!r}")
    if actual_sha != expected_manifest_sha256:
        raise ValueError(f"Gold manifest SHA-256 mismatch: expected {expected_manifest_sha256}, found {actual_sha}")

    verify_gold_manifest_artifacts(gold_release_dir)  # every payload file, before any split is loaded

    meta = get_feature_metadata(wave=4)
    if len(meta.all_feature_columns) != 134:
        raise ValueError(f"Wave 4 metadata must define 134 features, got {len(meta.all_feature_columns)}")
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab: dict[str, list[str]] | None = None
    files: dict[str, dict[str, Any]] = {}
    rows: dict[str, int] = {}

    for split in SPLITS:  # sequential: one split in memory at a time
        x, y, ids, dates = load_gold_split(split, release_dir=gold_release_dir)
        if list(x.columns) != meta.all_feature_columns:
            raise ValueError(f"{split}: feature columns differ from the 134 Wave 4 predictors")
        scaffold = gold_release_dir / "scaffolds" / f"{split}_scaffold.parquet"
        if "internal_subsplit" in pq.read_schema(scaffold).names:
            subs = pq.read_table(scaffold, columns=["internal_subsplit"]).column(0).unique().to_pylist()
            if subs != [split.upper()]:
                raise ValueError(f"{split}: scaffold subsplits {subs} are not exactly [{split.upper()!r}] (TEST leak?)")

        if split == "train_fit":
            vocab = fit_vocabulary(x, CATEGORICAL_COLUMNS_W4)
            vocab_path = output_dir / VOCAB_FILE
            vocab_path.write_text(json.dumps(vocab, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        assert vocab is not None

        x_enc = encode_features(x, vocab, meta.numeric_columns, meta.boolean_columns)
        x_out = pd.concat([ids.astype("int64").rename("case_id"), x_enc[meta.all_feature_columns]], axis=1)
        validate_feature_matrix_contract(x_out, expected_rows=dataset.SPLIT_ROW_COUNTS[split], wave=4)
        y_out = pd.DataFrame(
            {"case_id": ids.astype("int64"), "target": y.astype(np.int32), "date_decision": dates.astype(str)}
        )
        x_path, y_path = output_dir / f"X_{split}_v2.parquet", output_dir / f"y_{split}_v2.parquet"
        x_out.to_parquet(x_path, index=False, compression="zstd")
        y_out.to_parquet(y_path, index=False, compression="zstd")
        rows[split] = len(x_out)
        files[x_path.name] = {"sha256": _sha256(x_path), "rows": len(x_out)}
        files[y_path.name] = {"sha256": _sha256(y_path), "rows": len(y_out)}
        del x, y, ids, dates, x_enc, x_out, y_out
        gc.collect()

    for split, n in rows.items():
        if n != dataset.SPLIT_ROW_COUNTS[split]:
            raise ValueError(f"{split}: row count {n} != expected {dataset.SPLIT_ROW_COUNTS[split]}")

    matrix_manifest: dict[str, Any] = {
        "gold_release_id": expected_release_id,
        "gold_manifest_sha256": actual_sha,
        "feature_count": len(meta.all_feature_columns),
        "rows": rows,
        "test_rows": 0,
        "categorical_vocabulary_file": VOCAB_FILE,
        "vocab_sha256": vocab_sha256(vocab),
        "categorical_vocabulary_file_sha256": _sha256(output_dir / VOCAB_FILE),
        "files": files,
    }
    (output_dir / MANIFEST_FILE).write_text(json.dumps(matrix_manifest, indent=2, sort_keys=True), encoding="utf-8")

    if vocab_mirror_path is not None:
        mirror = Path(vocab_mirror_path)
        mirror.mkdir(parents=True, exist_ok=True)
        for name in (VOCAB_FILE, MANIFEST_FILE):
            shutil.copy2(output_dir / name, mirror / name)
    return matrix_manifest
