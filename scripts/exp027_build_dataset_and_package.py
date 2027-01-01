"""DEC-EXP-027 Stage 2 Local Builder: Union Non-TEST Dataset, Feature Group Stats, Repo Zip & Kaggle Notebook.

Strictly READ-ONLY over:
  - `01_bronze` shards pinned in `DATA_LOCK.json` (verified SHA-256)
  - `02_features/cohort_tabular/FREL_20261229_p1_3` (verified cohort release — immutable)
  - `02_features/representation_extracts/EREL_20261229_p1_4` (verified extract release — immutable)
  - `models/bundles/lgbm_106_comp106_v1` (frozen M0 bundle)
  - `04_predictions/PRED_20261229_lgbm106_comp106` (frozen M0 predictions for DeLong)

Writes ONLY to:
  - `data/kaggle_packages/dec_exp_027_pit_v2/` (Private Kaggle Dataset, `test_rows = 0`)
  - `scripts/experiments/kaggle_exp027_pit_v2_ablation.ipynb` (automated Kaggle CPU notebook)
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from credit_risk.features.builders_pit_v2 import (  # noqa: E402
    compute_builders_v2_formula_hash,
    compute_feature_group_stats_train_fit,
    materialize_exp027_union_for_split,
)
from credit_risk.features.manifest import verify_cohort_manifest, verify_extract_manifest  # noqa: E402
from credit_risk.features.on_demand import compute_odt_formula_hash  # noqa: E402
from credit_risk.features.pit_policy import compute_pit_policy_v2_hash  # noqa: E402
from credit_risk.features.pit_v2_contract import (  # noqa: E402
    CONTRACTS_V2_BY_NAME,
    DEC_ID_EXP027,
    EXPERIMENT_LABEL_EXP027,
    PIT_CERTIFICATION_EXP027,
    PROMOTION_STATUS_EXP027,
    T0_SUFFIX,
    compute_contract_v2_sha256,
    export_contract_v2_json,
    get_union_exp027_parquet_columns,
)
from credit_risk.features.sources import (  # noqa: E402
    DEFAULT_DUCKDB_CONFIG,
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    build_feature_source_view,
    sql_quote,
)
from credit_risk.gold.contracts import assert_no_forbidden_label_columns_in_parquet  # noqa: E402

DATA_ROOT = REPO_ROOT.parent / "credit-risk-data"
FREL_DIR = DATA_ROOT / "02_features" / "cohort_tabular" / "FREL_20261229_p1_3"
EREL_DIR = DATA_ROOT / "02_features" / "representation_extracts" / "EREL_20261229_p1_4"
PRED_M0_DIR = DATA_ROOT / "04_predictions" / "PRED_20261229_lgbm106_comp106"
SPLIT_MAP = (
    DATA_ROOT
    / "02_silver"
    / "home_credit_2024"
    / "releases"
    / "SREL_20261110_train_v2"
    / "diagnostics"
    / "pinned_case_split_map.parquet"
)
DATA_LOCK = REPO_ROOT / "DATA_LOCK.json"
KAGGLE_RUNNER_PY = REPO_ROOT / "scripts" / "experiments" / "kaggle_exp027_pit_v2_ablation.py"
KAGGLE_NOTEBOOK_IPYNB = REPO_ROOT / "scripts" / "experiments" / "kaggle_exp027_pit_v2_ablation.ipynb"
OUT_PKG_DIR = REPO_ROOT / "data" / "kaggle_packages" / "dec_exp_027_pit_v2"

SPLITS = (("TRAIN_FIT", "train_fit"), ("TRAIN_STOP", "train_stop"), ("VALIDATION", "validation"))
GB = 1024 ** 3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "UNKNOWN"


def package_repo_source_zip(dest_zip: Path) -> dict[str, Any]:
    """Bundle `src/credit_risk/` cleanly (excluding __pycache__ & .pyc) for direct Kaggle import."""
    src_root = REPO_ROOT / "src"
    pkg_dir = src_root / "credit_risk"
    count = 0
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            zf.write(p, arcname=p.relative_to(src_root).as_posix())
            count += 1
    return {"py_files": count, "bytes": dest_zip.stat().st_size, "sha256": sha256_file(dest_zip)}


def fit_train_fit_vocabulary(train_fit_df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    """Fit sorted non-empty string vocabulary STRICTLY on TRAIN_FIT (MDT)."""
    vocab: dict[str, list[str]] = {}
    for col in sorted(cat_cols):
        s = train_fit_df[col]
        obs = s.dropna().astype(str).map(str.strip)
        cats = sorted({v for v in obs.tolist() if v != ""})
        vocab[col] = cats
    return vocab


def write_union_parquet_typed(
    df: pd.DataFrame,
    out_path: Path,
    vocab: dict[str, list[str]],
    chunk_rows: int = 200_000,
) -> None:
    """Write union DataFrame in row-group chunks (int64 case_id, dictionary categories, float32 numerics) for <2.5GB USS."""
    fields: list[pa.Field] = []
    cat_meta: dict[str, tuple[list[str], dict[str, int], pa.DataType]] = {}
    for col in df.columns:
        if col == "case_id":
            fields.append(pa.field(col, pa.int64()))
            continue
        base_name = col.removesuffix(T0_SUFFIX)
        spec = CONTRACTS_V2_BY_NAME[base_name]
        if spec.dtype == "category":
            cats = vocab[base_name]
            idx_type = pa.int8() if len(cats) <= 127 else (pa.int16() if len(cats) <= 32767 else pa.int32())
            cat_meta[col] = (cats, {c: i for i, c in enumerate(cats)}, idx_type)
            fields.append(pa.field(col, pa.dictionary(idx_type, pa.string())))
        else:
            fields.append(pa.field(col, pa.float32()))
    schema = pa.schema(fields)
    n_total = len(df)
    with pq.ParquetWriter(out_path, schema, compression="zstd") as writer:
        for start in range(0, n_total, chunk_rows):
            end = min(start + chunk_rows, n_total)
            sub = df.iloc[start:end]
            arrays: list[pa.Array] = []
            for col in df.columns:
                if col == "case_id":
                    arrays.append(pa.array(sub[col].to_numpy(dtype=np.int64), type=pa.int64()))
                elif col in cat_meta:
                    cats, c_map, idx_type = cat_meta[col]
                    raw = sub[col].tolist()
                    indices = [
                        c_map.get(str(v).strip()) if (v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip() != "") else None
                        for v in raw
                    ]
                    arrays.append(
                        pa.DictionaryArray.from_arrays(
                            pa.array(indices, type=idx_type),
                            pa.array(cats, type=pa.string()),
                        )
                    )
                else:
                    arr = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
                    arrays.append(pa.array(arr, type=pa.float32()))
            writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
            del arrays, sub
    assert_no_forbidden_label_columns_in_parquet(out_path)


def build_kaggle_notebook(notebook_path: Path) -> None:
    """Generate automated Kaggle CPU notebook wrapping `kaggle_exp027_pit_v2_ablation.py`."""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "exp027-header",
                "metadata": {},
                "source": [
                    "# DEC-EXP-027 — PIT Policy V2 Extended Feature Recovery Ablation (Kaggle CPU)\n",
                    "\n",
                    "**Governance:** `POST-LOCKBOX EXPLORATORY` | `pit_certification: NONE` | `promotion: NONE` | `test_rows = 0`\n",
                    "\n",
                    "**Scope (6 LightGBM fits, seed=42, locked `DEC-EXP-023` protocol):**\n",
                    "- `E27-A` (49, offset=0d, 6/6 mono): `APP-Reconstructed-Strict` (Zero-Host-Trust floor)\n",
                    "- `E27-B0` (68, offset=0d, 6/6 mono): `APP-ProviderBacked-T0` (staleness sensitivity control)\n",
                    "- `E27-B` (68, offset=+14d, 6/6 mono): `APP-ProviderBacked-Clean`\n",
                    "- `E27-C` (75, offset=+14d, 6/6 mono): `APP-ProviderBacked + Pure-Active-D2 (< M0)`\n",
                    "- `E27-D` (199 = 193 MIT + 6 ODT, offset=+14d, 8/8 mono): `APP-Extended-V2` (Application Candidate)\n",
                    "- `E27-D-RES` (253 = 199 + 54 Research-Only, offset=+14d, 8/8 mono): `RES-Extended-V2`\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "exp027-locate",
                "metadata": {},
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import json\n",
                    "\n",
                    "manifests = sorted(Path('/kaggle/input').rglob('dataset_manifest.json'))\n",
                    "assert manifests, 'Attach private Kaggle Dataset dec_exp_027_pit_v2 first!'\n",
                    "DATASET_DIR = manifests[0].parent\n",
                    "RUNNER_PY = DATASET_DIR / 'kaggle_exp027_pit_v2_ablation.py'\n",
                    "assert RUNNER_PY.is_file(), f'Missing runner script: {RUNNER_PY}'\n",
                    "meta = json.loads(manifests[0].read_text(encoding='utf-8'))\n",
                    "print('Dataset:', DATASET_DIR)\n",
                    "print('DEC:', meta['dec_id'], '| test_rows:', meta['test_rows'], '| files:', len(meta['files']))\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "exp027-run",
                "metadata": {},
                "outputs": [],
                "source": [
                    "import subprocess, sys\n",
                    "OUT_DIR = Path('/kaggle/working/dec_exp_027_outputs')\n",
                    "cmd = [\n",
                    "    sys.executable,\n",
                    "    str(RUNNER_PY),\n",
                    "    '--dataset-dir', str(DATASET_DIR),\n",
                    "    '--output-dir', str(OUT_DIR),\n",
                    "]\n",
                    "print('Running:', ' '.join(cmd))\n",
                    "res = subprocess.run(cmd, check=True)\n",
                    "print('Completed with exit code:', res.returncode)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "exp027-summary",
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pandas as pd\n",
                    "metrics = json.loads((OUT_DIR / 'ablation_metrics.json').read_text(encoding='utf-8'))\n",
                    "rows = []\n",
                    "for k, m in metrics['models'].items():\n",
                    "    rows.append({\n",
                    "        'model': k, 'n_feat': m['n_features'], 'val_auc': m['val_roc_auc'],\n",
                    "        'val_ap': m['val_ap_pr_auc'], 'ece10': m['val_ece10'], 'psi': m['score_psi_stop_to_val'],\n",
                    "        'matched_badrate': m['matched_coverage_134828']['bad_rate'],\n",
                    "        'whatif_max_viol': m['whatif_summary']['worst_violation_rate'],\n",
                    "    })\n",
                    "display(pd.DataFrame(rows))\n",
                    "print('AC-10 p1_empl_tenure_t0d drift:', metrics.get('ac10_drift_audit'))\n",
                ],
            },
        ],
    }
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    t0 = time.monotonic()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss / GB
    peak_uss = proc.memory_full_info().uss / GB

    def _track() -> None:
        nonlocal peak_rss, peak_uss
        peak_rss = max(peak_rss, proc.memory_info().rss / GB)
        peak_uss = max(peak_uss, proc.memory_full_info().uss / GB)

    # 1. Fail-closed verification of immutable upstream P1 artifacts
    source_lock_sha = sha256_file(DATA_LOCK)
    frel_manifest = verify_cohort_manifest(FREL_DIR, expected_source_lock_sha256=source_lock_sha, expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256)
    erel_manifest = verify_extract_manifest(EREL_DIR, expected_source_lock_sha256=source_lock_sha, expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256)
    if frel_manifest.get("test_rows", -1) != 0 or erel_manifest.get("test_rows", -1) != 0:
        raise PermissionError("SAFE-01 violation in upstream FREL/EREL manifest")

    OUT_PKG_DIR.parent.mkdir(parents=True, exist_ok=True)
    staging = OUT_PKG_DIR.parent / f".staging_{OUT_PKG_DIR.name}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    duckdb_tmp = OUT_PKG_DIR.parent / f".duckdb_tmp_{OUT_PKG_DIR.name}"
    if duckdb_tmp.exists():
        shutil.rmtree(duckdb_tmp, ignore_errors=True)
    duckdb_tmp.mkdir(parents=True, exist_ok=True)

    def _new_duckdb_con() -> duckdb.DuckDBPyConnection:
        c = duckdb.connect()
        for k, v in DEFAULT_DUCKDB_CONFIG.items():
            c.execute(f"SET {k} = {sql_quote(v) if isinstance(v, str) else v}")
        c.execute("SET memory_limit = '1200MB'")
        c.execute("SET threads = 2")
        c.execute(f"SET temp_directory = {sql_quote(duckdb_tmp)}")
        return c

    p2_parquet = FREL_DIR / "p2_depth2.parquet"
    e08_parquet = EREL_DIR / "e08_static.parquet"
    frel_d03 = FREL_DIR / "d03_profile.parquet"

    contract_json = export_contract_v2_json()
    cat_cols = list(contract_json["summary"]["e27_d_categories"])
    vocab: dict[str, list[str]] | None = None
    split_audits: dict[str, Any] = {}
    row_counts: dict[str, int] = {}
    age_parity_mismatches: dict[str, int] = {}
    stats_sha = ""

    try:
        for split_name, stem in SPLITS:
            t_sp = time.perf_counter()
            print(f"[{split_name}] Materializing 293-col union frame under PIT Policy V2...", flush=True)
            con = _new_duckdb_con()
            try:
                df, audit = materialize_exp027_union_for_split(
                    con,
                    split_name=split_name,
                    split_map_path=SPLIT_MAP,
                    p2_depth2_parquet=p2_parquet,
                    e08_static_parquet=e08_parquet,
                    repo_root=REPO_ROOT,
                    data_lock_path=DATA_LOCK,
                    expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
                    expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
                    n_cba2_partitions=8,
                )
                _track()

                # Load authorized y_<split> directly from Bronze base (case_id, target, date_decision)
                v_y, _ = build_feature_source_view(
                    con,
                    "base",
                    split_map_path=SPLIT_MAP,
                    expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
                    expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
                    allowed_splits=(split_name,),
                    view_name=f"_e27_y_{stem}",
                    columns=("case_id", "target", "date_decision"),
                    data_lock_path=DATA_LOCK,
                    repo_root=REPO_ROOT,
                )
                y_df = con.execute(
                    f"SELECT CAST(case_id AS BIGINT) AS case_id, CAST(target AS INTEGER) AS target, "
                    f"TRY_CAST(CAST(date_decision AS VARCHAR) AS DATE) AS date_decision "
                    f"FROM {v_y} ORDER BY case_id ASC"
                ).df()
                if not np.array_equal(df["case_id"].to_numpy(dtype=np.int64), y_df["case_id"].to_numpy(dtype=np.int64)):
                    raise RuntimeError(f"{split_name}: X/y case_id alignment mismatch")
                if y_df["target"].isna().any():
                    raise ValueError(f"{split_name}: NULL targets found")

                # AC-03: verify applicant_age exact parity against FREL d03_profile (offset=0, future DOB blocked)
                frel_age_df = con.execute(
                    f"SELECT CAST(d.case_id AS BIGINT) AS case_id, CAST(d.applicant_age AS FLOAT) AS frel_age "
                    f"FROM read_parquet({sql_quote(frel_d03)}) d "
                    f"INNER JOIN {v_y} b ON d.case_id = b.case_id ORDER BY d.case_id ASC"
                ).df()
            finally:
                con.close()
                gc.collect()
            _track()
            a_new = df["applicant_age"].to_numpy(dtype=np.float32)
            a_old = frel_age_df["frel_age"].to_numpy(dtype=np.float32)
            age_mis = int(np.sum(~(np.isclose(a_new, a_old, atol=0.0, equal_nan=True))))
            age_parity_mismatches[stem] = age_mis
            if age_mis != 0:
                raise RuntimeError(f"{split_name}: applicant_age parity mismatch vs FREL d03_profile ({age_mis} rows)")

            if split_name == "TRAIN_FIT":
                vocab = fit_train_fit_vocabulary(df, cat_cols)
                (staging / "categorical_vocabulary_exp027.json").write_text(
                    json.dumps(vocab, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                fg_stats = compute_feature_group_stats_train_fit(df, y_df["date_decision"])
                stats_path = staging / "feature_group_stats.json"
                stats_path.write_text(json.dumps(fg_stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                stats_sha = sha256_file(stats_path)
                _track()

            assert vocab is not None
            x_out = staging / f"X_{stem}_exp027.parquet"
            y_out = staging / f"y_{stem}_exp027.parquet"
            write_union_parquet_typed(df, x_out, vocab)
            pq.write_table(
                pa.Table.from_pandas(y_df, preserve_index=False),
                y_out,
                compression="zstd",
            )
            row_counts[stem] = int(len(df))
            audit["runtime_sec"] = round(time.perf_counter() - t_sp, 2)
            split_audits[stem] = audit
            print(
                f"  [{split_name}] DONE: rows={len(df):,}, cols={len(df.columns)}, "
                f"odt_diff={audit['odt_batch_vs_single_max_diff']}, age_mis={age_mis}, "
                f"time={audit['runtime_sec']}s, USS={proc.memory_full_info().uss / GB:.2f} GB",
                flush=True,
            )
            del df, y_df, frel_age_df
            gc.collect()
            _track()

        # Copy frozen M0 predictions (if present) for reference DeLong comparison
        m0_val_src = PRED_M0_DIR / "predictions_validation.parquet"
        if m0_val_src.is_file():
            shutil.copy2(m0_val_src, staging / "ref_m0_predictions_validation.parquet")

        # Write Feature Contract V2 JSON, repo zip, and runner script
        (staging / "feature_contract_v2.json").write_text(
            json.dumps(contract_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        zip_meta = package_repo_source_zip(staging / "credit_risk_src.zip")
        if KAGGLE_RUNNER_PY.is_file():
            shutil.copy2(KAGGLE_RUNNER_PY, staging / KAGGLE_RUNNER_PY.name)

        # Build complete SHA-256 dataset_manifest.json
        files_meta: dict[str, dict[str, Any]] = {}
        for fp in sorted(staging.iterdir()):
            if fp.is_file():
                files_meta[fp.name] = {
                    "sha256": sha256_file(fp),
                    "bytes": fp.stat().st_size,
                }
        vocab_sha = files_meta["categorical_vocabulary_exp027.json"]["sha256"]
        manifest = {
            "schema_version": "DEC-EXP-027-dataset-v1",
            "dec_id": DEC_ID_EXP027,
            "experiment_label": EXPERIMENT_LABEL_EXP027,
            "pit_certification": PIT_CERTIFICATION_EXP027,
            "promotion": PROMOTION_STATUS_EXP027,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head": current_git_head(),
            "test_rows": 0,
            "union_columns_count": len(get_union_exp027_parquet_columns()),
            "rows": row_counts,
            "hashes": {
                "source_lock_sha256": source_lock_sha,
                "split_map_sha256": PINNED_SPLIT_MAP_SHA256,
                "frel_payload_digest_sha256": frel_manifest["hashes"]["payload_digest_sha256"],
                "erel_payload_digest_sha256": erel_manifest["hashes"]["payload_digest_sha256"],
                "pit_policy_v2_hash": compute_pit_policy_v2_hash(),
                "odt_formula_hash": compute_odt_formula_hash(),
                "contract_v2_sha256": compute_contract_v2_sha256(),
                "builders_v2_formula_hash": compute_builders_v2_formula_hash(),
                "feature_stats_sha256": stats_sha,
                "vocab_sha256": vocab_sha,
                "credit_risk_src_zip_sha256": zip_meta["sha256"],
            },
            "age_parity_vs_frel_mismatches": age_parity_mismatches,
            "split_audits": split_audits,
            "resources": {
                "peak_rss_gb": round(peak_rss, 3),
                "peak_uss_gb": round(peak_uss, 3),
                "total_runtime_sec": round(time.monotonic() - t0, 2),
            },
            "files": files_meta,
        }
        (staging / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        # Windows-safe publication: rename if absent, else replace payload files first and manifest LAST
        if not OUT_PKG_DIR.exists():
            staging.rename(OUT_PKG_DIR)
        else:
            staged_names = {p.name for p in staging.iterdir() if p.is_file()}
            for old_fp in OUT_PKG_DIR.iterdir():
                if old_fp.is_file() and old_fp.name not in staged_names:
                    old_fp.unlink()
            for fp in sorted(staging.iterdir()):
                if fp.is_file() and fp.name != "dataset_manifest.json":
                    fp.replace(OUT_PKG_DIR / fp.name)
            (staging / "dataset_manifest.json").replace(OUT_PKG_DIR / "dataset_manifest.json")
            shutil.rmtree(staging, ignore_errors=True)

        build_kaggle_notebook(KAGGLE_NOTEBOOK_IPYNB)
        total_mb = sum(p.stat().st_size for p in OUT_PKG_DIR.iterdir() if p.is_file()) / (1024 ** 2)
        print(
            f"\n[PASS] DEC-EXP-027 Kaggle Package built at {OUT_PKG_DIR}\n"
            f"  Files: {len(files_meta) + 1} | Total Size: {total_mb:.1f} MB | "
            f"Peak RSS: {peak_rss:.3f} GB | Peak USS: {peak_uss:.3f} GB | "
            f"Runtime: {time.monotonic() - t0:.1f}s | test_rows: 0"
        )
        return 0
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if duckdb_tmp.exists():
            shutil.rmtree(duckdb_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
