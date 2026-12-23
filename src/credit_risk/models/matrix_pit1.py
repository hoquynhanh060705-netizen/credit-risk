"""pit1 model matrix: ONE matrix of the 126 physical columns; a profile only selects columns at load time (PLAN T4, R03).

Both entry points need a Pit1Authorization of stage G3 (or G4 for loading) and refuse any other profile than the three trainable ones.
Nothing here reads the legacy 134-column release; the Gold manifest, contract pin and split perimeter are re-verified first.
"""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from credit_risk.gold import feature_contract as fc
from credit_risk.gold.contracts import GOLD_SUBSPLITS
from credit_risk.gold.release_pit1 import FEATURE_GROUPS, Pit1Authorization, Pit1AuthorizationError
from credit_risk.gold.storage import verify_gold_manifest_artifacts
from credit_risk.models import dataset
from credit_risk.models.dataset import DatasetMatrices, get_feature_metadata
from credit_risk.models.matrix_builder import SPLITS, _sha256, encode_features, fit_vocabulary, vocab_sha256

VOCAB_FILE = "categorical_vocabulary_pit1.json"
MANIFEST_FILE = "matrix_manifest.json"


def _sql(path: Path) -> str:
    return Path(path).resolve().as_posix()


def _load_split(release_dir: Path, split: str, expected_rows: int) -> tuple[pd.DataFrame, np.ndarray, pd.Series, pd.Series]:
    scaffold, labels = release_dir / "scaffolds" / f"{split}_scaffold.parquet", release_dir / "labels" / "gold_labels.parquet"
    if "internal_subsplit" in pq.read_schema(scaffold).names:  # TEST-leak guard: the scaffold holds exactly this split
        subs = pq.read_table(scaffold, columns=["internal_subsplit"]).column(0).unique().to_pylist()
        if subs != [split.upper()]:
            raise ValueError(f"{split}: scaffold subsplits {subs} are not exactly [{split.upper()!r}]")
    joins = " ".join(f"LEFT JOIN read_parquet('{_sql(release_dir / 'feature_tables' / g / f'{split}.parquet')}') {g} ON s.case_id = {g}.case_id"
                     for g in FEATURE_GROUPS)
    select = ", ".join(["s.case_id", "l.target", "l.date_decision", *(f"{g}.* EXCLUDE (case_id)" for g in FEATURE_GROUPS)])
    con = duckdb.connect()
    try:
        ids = con.execute(f"SELECT case_id FROM read_parquet('{_sql(scaffold)}') ORDER BY case_id").fetchnumpy()["case_id"]
        df = con.execute(f"SELECT {select} FROM read_parquet('{_sql(scaffold)}') s JOIN read_parquet('{_sql(labels)}') l ON s.case_id = l.case_id "
                         f"{joins} ORDER BY s.case_id").fetchdf()
    finally:
        con.close()
    if len(df) != expected_rows or not df["case_id"].is_unique or not np.array_equal(df["case_id"].to_numpy(), ids):
        raise ValueError(f"{split}: row conservation / uniqueness / scaffold bijection violated ({len(df)} rows, expected {expected_rows})")
    if df["target"].isna().any():
        raise ValueError(f"{split}: NULL targets after the join")
    if sorted(df.columns[3:]) != sorted(fc.PHYSICAL_COLUMNS):  # the reconstructed count sits inside d07; the matrix puts it last
        raise ValueError(f"{split}: joined columns differ from the 126 physical contract columns")
    return df[list(fc.PHYSICAL_COLUMNS)].copy(), df["target"].to_numpy(dtype=np.int32), df["case_id"], df["date_decision"]


def build_model_matrix_pit1(gold_release_dir: Path, expected_release_id: str, expected_manifest_sha256: str, output_dir: Path,
                            auth: Pit1Authorization, expected_rows: Mapping[str, int] | None = None) -> dict[str, Any]:
    auth.assert_stage("G3")
    gold_release_dir, output_dir = Path(gold_release_dir), Path(output_dir)
    auth.assert_output(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"matrix output directory already exists (outputs are immutable): {output_dir}")
    expected_rows = dict(dataset.SPLIT_ROW_COUNTS if expected_rows is None else expected_rows)
    fc.validate_lineage(fc.CONTRACT)
    manifest_path = gold_release_dir / "gold_release_manifest.json"
    gold_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha = _sha256(manifest_path)
    if gold_manifest.get("gold_release_id") != expected_release_id or sha != expected_manifest_sha256:
        raise ValueError("Gold release id or manifest SHA-256 differs from the pinned values")
    if gold_manifest.get("feature_contract_sha256") != fc.contract_sha256() or gold_manifest.get("profiles") != fc.profile_sha256s():
        raise ValueError("feature contract / profile SHA-256 of the release differs from the current contract")
    verify_gold_manifest_artifacts(gold_release_dir)

    meta = get_feature_metadata(wave=4)
    cats = [c for c in meta.categorical_columns if c in fc.PHYSICAL_COLUMNS]
    bools = [c for c in meta.boolean_columns if c in fc.PHYSICAL_COLUMNS]
    numeric = [c for c in fc.PHYSICAL_COLUMNS if c not in cats and c not in bools]  # includes the reconstructed count
    output_dir.mkdir(parents=True)
    try:
        vocab: dict[str, list[str]] | None = None
        files: dict[str, dict[str, Any]] = {}
        rows: dict[str, int] = {}
        for split in SPLITS:  # sequential: one split in memory at a time
            x, y, ids, dates = _load_split(gold_release_dir, split, expected_rows[split])
            if split == "train_fit":
                vocab = fit_vocabulary(x, cats)
                (output_dir / VOCAB_FILE).write_text(json.dumps(vocab, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
            x_enc = encode_features(x, vocab, numeric, bools)
            x_out = pd.concat([ids.astype("int64").rename("case_id"), x_enc[list(fc.PHYSICAL_COLUMNS)]], axis=1)
            y_out = pd.DataFrame({"case_id": ids.astype("int64"), "target": y.astype(np.int32), "date_decision": dates.astype(str)})
            x_path, y_path = output_dir / f"X_{split}_pit1.parquet", output_dir / f"y_{split}_pit1.parquet"
            x_out.to_parquet(x_path, index=False, compression="zstd")
            y_out.to_parquet(y_path, index=False, compression="zstd")
            rows[split] = len(x_out)
            files[x_path.name] = {"sha256": _sha256(x_path), "rows": len(x_out)}
            files[y_path.name] = {"sha256": _sha256(y_path), "rows": len(y_out)}
            del x, y, ids, dates, x_enc, x_out, y_out
            gc.collect()
        manifest = {"gold_release_id": expected_release_id, "gold_manifest_sha256": sha, "feature_contract_sha256": fc.contract_sha256(),
                    "feature_count": len(fc.PHYSICAL_COLUMNS), "profiles": fc.profile_sha256s(),
                    "profile_columns": {k: list(v) for k, v in fc.PROFILES.items()}, "risk_labels": {c: fc.risk_label(c) for c in fc.PHYSICAL_COLUMNS},
                    "pit_certification": "NONE", "rows": rows, "test_rows": 0, "categorical_vocabulary_file": VOCAB_FILE,
                    "vocab_sha256": vocab_sha256(vocab), "categorical_vocabulary_file_sha256": _sha256(output_dir / VOCAB_FILE), "files": files}
        (output_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)  # a failed build leaves nothing behind (outputs are immutable)
        raise
    return manifest


def load_verified_pit1_matrices(matrix_dir: Path, lock_path: Path, profile_id: str, auth: Pit1Authorization) -> DatasetMatrices:
    if auth.stage not in ("G3", "G4"):
        raise Pit1AuthorizationError(f"authorization is for stage {auth.stage}; matrices are loaded in G3 or G4")
    columns = list(fc.assert_profile_allowed(profile_id))  # ORIGINAL_134, STRICT and unknown names are refused
    matrix_dir = Path(matrix_dir)
    pinned = (json.loads(Path(lock_path).read_text(encoding="utf-8")).get("matrix") or {}).get("manifest_sha256")
    if not pinned or _sha256(matrix_dir / MANIFEST_FILE) != pinned:
        raise ValueError("matrix manifest SHA-256 differs from gold_pit1_lock.json")
    manifest = json.loads((matrix_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest["feature_contract_sha256"] != fc.contract_sha256() or manifest["profiles"] != fc.profile_sha256s() or manifest["test_rows"] != 0:
        raise ValueError("matrix was built from a different contract, or reports test rows")
    expected = {name: meta["sha256"] for name, meta in manifest["files"].items()}
    expected[manifest["categorical_vocabulary_file"]] = manifest["categorical_vocabulary_file_sha256"]
    for name, sha in expected.items():
        path = matrix_dir / name
        if not path.is_file() or _sha256(path) != sha:
            raise ValueError(f"SHA-256 mismatch or missing file for '{name}' (matrix tampered?)")
    vocab = json.loads((matrix_dir / manifest["categorical_vocabulary_file"]).read_text(encoding="utf-8"))
    cats = [c for c in vocab if c in columns]
    loaded = {}
    for split in SPLITS:
        x = pd.read_parquet(matrix_dir / f"X_{split}_pit1.parquet")
        y = pd.read_parquet(matrix_dir / f"y_{split}_pit1.parquet")
        if not np.array_equal(x["case_id"].to_numpy(), y["case_id"].to_numpy()) or len(x) != manifest["rows"][split]:
            raise ValueError(f"{split}: X and y are not 1:1 in identical order, or the row count differs from the manifest")
        case_ids = x["case_id"]
        x = x[columns].copy()
        for col in cats:
            x[col] = x[col].astype(object).astype(pd.CategoricalDtype(categories=vocab[col], ordered=False))
        loaded[split] = (x, y["target"].to_numpy(dtype=np.int32), case_ids, y["date_decision"])
    (xf, yf, idf, df), (xs, ys, ids, ds), (xv, yv, idv, dv) = (loaded[s] for s in SPLITS)
    return DatasetMatrices(X_fit=xf, y_fit=yf, case_ids_fit=idf, dates_fit=df, X_stop=xs, y_stop=ys, case_ids_stop=ids, dates_stop=ds,
                           X_val=xv, y_val=yv, case_ids_val=idv, dates_val=dv, X_train_combined=None, y_train_combined=None,
                           case_ids_train_combined=None, category_vocabularies={c: vocab[c] for c in cats}, feature_names=columns,
                           release_id=manifest["gold_release_id"])
