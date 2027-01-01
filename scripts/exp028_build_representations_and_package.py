"""DEC-EXP-028 Stage 1 Local Builder: Materialize `EREL_20270102_pit_v2` & Package Kaggle Multi-Rep Dataset.

Strictly READ-ONLY over:
  - `01_bronze` shards pinned in `DATA_LOCK.json` (verified SHA-256)
  - `data/kaggle_packages/dec_exp_027_pit_v2/` (verified PIT V2 compatibility & SHA-256)
  - `../results/dec_exp_027_outputs/models/{E27-D,E27-D-RES}/predictions_*.parquet` (frozen baselines)

Writes ONLY to:
  - `../credit-risk-data/02_features/representation_extracts/EREL_20270102_pit_v2/` (versioned immutable release)
  - `data/kaggle_packages/dec_exp_028_multi_rep/` (Private Kaggle Dataset, `test_rows = 0`)
  - `scripts/experiments/kaggle_exp028_multi_rep_runner.ipynb` (Kaggle GPU T4/P100 notebook)
"""

from __future__ import annotations

import argparse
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
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from credit_risk.features.builders_representations_v2 import (  # noqa: E402
    compute_rep_builders_v2_hash,
    materialize_erel_pit_v2_cohort,
    verify_e27_pit_v2_compatibility,
)
from credit_risk.features.pit_policy import compute_pit_policy_v2_hash  # noqa: E402
from credit_risk.features.representation_contracts import (  # noqa: E402
    DEC_ID_EXP028,
    EREL_V2_RELEASE_ID,
    EXPERIMENT_LABEL_EXP028,
    PIT_CERTIFICATION_EXP028,
    PROMOTION_STATUS_EXP028,
    compute_representation_contract_hash,
    export_representation_contracts_json,
)
from credit_risk.features.sources import (  # noqa: E402
    DEFAULT_DUCKDB_CONFIG,
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    sql_quote,
)

DATA_ROOT = REPO_ROOT.parent / "credit-risk-data"
SPLIT_MAP = (
    DATA_ROOT
    / "02_silver"
    / "home_credit_2024"
    / "releases"
    / "SREL_20261110_train_v2"
    / "diagnostics"
    / "pinned_case_split_map.parquet"
)
EREL_V2_OUT_DIR = DATA_ROOT / "02_features" / "representation_extracts" / EREL_V2_RELEASE_ID
E27_PKG_DIR = REPO_ROOT / "data" / "kaggle_packages" / "dec_exp_027_pit_v2"
E27_RESULTS_DIR = REPO_ROOT.parent / "results" / "dec_exp_027_outputs"
DATA_LOCK = REPO_ROOT / "DATA_LOCK.json"
KAGGLE_RUNNER_PY = REPO_ROOT / "scripts" / "experiments" / "kaggle_exp028_multi_rep_runner.py"
KAGGLE_NOTEBOOK_IPYNB = REPO_ROOT / "scripts" / "experiments" / "kaggle_exp028_multi_rep_runner.ipynb"
OUT_PKG_DIR = REPO_ROOT / "data" / "kaggle_packages" / "dec_exp_028_multi_rep"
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
    src_root = REPO_ROOT / "src"
    pkg_dir = src_root / "credit_risk"
    count = 0
    tree_entries: list[list[str]] = []
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(src_root).as_posix()
            zf.write(p, arcname=rel)
            tree_entries.append([rel, sha256_file(p)])
            count += 1
    src_tree_sha = hashlib.sha256(json.dumps(tree_entries, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"py_files": count, "bytes": dest_zip.stat().st_size, "sha256": sha256_file(dest_zip), "src_tree_sha256": src_tree_sha}


def _windows_safe_publish(staging: Path, target: Path, commit_marker: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    staged_names = {p.name for p in staging.iterdir() if p.is_file()}
    for old_fp in target.iterdir():
        if old_fp.is_file() and old_fp.name not in staged_names:
            old_fp.unlink()
    for fp in sorted(staging.iterdir()):
        if fp.is_file() and fp.name != commit_marker:
            fp.replace(target / fp.name)
    (staging / commit_marker).replace(target / commit_marker)
    shutil.rmtree(staging, ignore_errors=True)


def _load_and_verify_existing_erel(erel_dir: Path) -> dict[str, Any]:
    m_path = erel_dir / "extract_manifest_v2.json"
    if not m_path.is_file():
        raise FileNotFoundError(f"Cannot --reuse-erel: missing {m_path}")
    m = json.loads(m_path.read_text(encoding="utf-8"))
    if m.get("test_rows") != 0:
        raise PermissionError(f"SAFE-01 violation in existing EREL manifest: test_rows={m.get('test_rows')}")
    live_hashes = {
        "pit_policy_v2_hash": compute_pit_policy_v2_hash(),
        "representation_contract_sha256": compute_representation_contract_hash(),
        "rep_builders_v2_hash": compute_rep_builders_v2_hash(),
        "split_map_sha256": PINNED_SPLIT_MAP_SHA256,
    }
    mismatches = {k: {"expected": v, "actual": m.get("hashes", {}).get(k)} for k, v in live_hashes.items() if m.get("hashes", {}).get(k) != v}
    if mismatches:
        raise ValueError(f"Cannot --reuse-erel (live hash mismatch): {mismatches}")
    for fname, meta in m["files"].items():
        fp = erel_dir / fname
        if not fp.is_file() or sha256_file(fp) != meta["sha256"]:
            raise ValueError(f"Cannot --reuse-erel (file SHA-256 mismatch): {fname}")
    return m


def build_kaggle_notebook(notebook_path: Path) -> None:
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
                "id": "exp028-header",
                "metadata": {},
                "source": [
                    "# DEC-EXP-028 — Multi-Representation Credit Risk Modeling (Kaggle GPU T4/P100)\n",
                    "\n",
                    "**Governance:** `POST-LOCKBOX EXPLORATORY` | `pit_certification: NONE` | `promotion: NONE` | `test_rows = 0`\n",
                    "\n",
                    "**Attach BOTH Private Kaggle Datasets:**\n",
                    "1. `dec-exp-027-pit-v2` (Tabular 199/253 `X_*_exp027.parquet`, `y_*_exp027.parquet`)\n",
                    "2. `dec-exp-028-multi-rep` (`EREL_20270102_pit_v2` Sequence/Set/Graph extracts + frozen `E27-D`/`E27-D-RES` predictions + runner)\n",
                    "\n",
                    "**Models (3-fold Expanding-Window Temporal OOF with 30d embargo + Full-TRAIN_FIT, Zero Pickle `.npz`):**\n",
                    "- `E27-D-OOF` (3-fold LGBM OOF only; frozen `E27-D` 0.824377 & `E27-D-RES` 0.835711 untouched)\n",
                    "- `E28-A` (Logistic Regression 199), `E28-B` (TabM-mini+PLE 199, 3 seeds)\n",
                    "- `E28-C` (Dual-Stream GRU), `E28-D` (Attention-DeepSets), `E28-E` (2-Hop HeteroEgoGNN), `E28-F` (Temporal OOF Logit Stack)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "exp028-locate",
                "metadata": {},
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import json\n",
                    "\n",
                    "e27_manifests = [p for p in sorted(Path('/kaggle/input').rglob('dataset_manifest.json')) if json.loads(p.read_text(encoding='utf-8')).get('dec_id') == 'DEC-EXP-027']\n",
                    "e28_manifests = [p for p in sorted(Path('/kaggle/input').rglob('dataset_manifest.json')) if json.loads(p.read_text(encoding='utf-8')).get('dec_id') == 'DEC-EXP-028']\n",
                    "assert e27_manifests, 'Attach Private Kaggle Dataset dec-exp-027-pit-v2!'\n",
                    "assert e28_manifests, 'Attach Private Kaggle Dataset dec-exp-028-multi-rep!'\n",
                    "E27_DIR = e27_manifests[0].parent\n",
                    "E28_DIR = e28_manifests[0].parent\n",
                    "RUNNER_PY = E28_DIR / 'kaggle_exp028_multi_rep_runner.py'\n",
                    "assert RUNNER_PY.is_file(), f'Missing runner: {RUNNER_PY}'\n",
                    "print('E27_DIR:', E27_DIR)\n",
                    "print('E28_DIR:', E28_DIR)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "exp028-run",
                "metadata": {},
                "outputs": [],
                "source": [
                    "import subprocess, sys\n",
                    "OUT_DIR = Path('/kaggle/working/dec_exp_028_outputs')\n",
                    "cmd = [\n",
                    "    sys.executable, str(RUNNER_PY),\n",
                    "    '--e27-dataset-dir', str(E27_DIR),\n",
                    "    '--e28-dataset-dir', str(E28_DIR),\n",
                    "    '--output-dir', str(OUT_DIR),\n",
                    "    '--resume',\n",
                    "]\n",
                    "print('Running:', ' '.join(cmd))\n",
                    "res = subprocess.run(cmd, check=True)\n",
                    "print('Completed with exit code:', res.returncode)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "exp028-summary",
                "metadata": {},
                "outputs": [],
                "source": [
                    "import json, pandas as pd\n",
                    "metrics = json.loads((OUT_DIR / 'ablation_metrics.json').read_text(encoding='utf-8'))\n",
                    "rows = []\n",
                    "for k, m in metrics['models'].items():\n",
                    "    rows.append({\n",
                    "        'model': k, 'level': m.get('comparison_level'), 'val_auc': m['val_roc_auc'],\n",
                    "        'val_ap': m['val_ap_pr_auc'], 'ece10': m['val_ece10'], 'psi': m['score_psi_stop_to_val'],\n",
                    "        'matched_br': m['matched_coverage_134828']['bad_rate'],\n",
                    "    })\n",
                    "display(pd.DataFrame(rows))\n",
                    "print('Holm-Bonferroni (m=7):', json.dumps(metrics['holm_bonferroni'], indent=2))\n",
                ],
            },
        ],
    }
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="DEC-EXP-028 Stage 1 Local Builder & Kaggle Packager")
    parser.add_argument(
        "--reuse-erel",
        action="store_true",
        help="Reuse existing EREL_20270102_pit_v2 only after fail-closed live-hash + SHA-256 verification.",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss / GB
    peak_uss = proc.memory_full_info().uss / GB

    def _track() -> None:
        nonlocal peak_rss, peak_uss
        peak_rss = max(peak_rss, proc.memory_info().rss / GB)
        peak_uss = max(peak_uss, proc.memory_full_info().uss / GB)

    # 1. Fail-closed PIT V2 compatibility audit of reused DEC-EXP-027 Tabular package
    print("[1/4] Verifying DEC-EXP-027 Tabular PIT V2 compatibility...", flush=True)
    e27_compat = verify_e27_pit_v2_compatibility(
        E27_PKG_DIR,
        data_lock_path=DATA_LOCK,
        expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
        verify_file_hashes=True,
    )
    print(f"  [PASS] E27 package verified ({e27_compat['verified_files']} files, test_rows=0)", flush=True)

    # Verify frozen E27-D & E27-D-RES predictions exist
    frozen_refs = {
        "ref_e27_d_predictions_train_stop.parquet": E27_RESULTS_DIR / "models" / "E27-D" / "predictions_train_stop_seed42.parquet",
        "ref_e27_d_predictions_validation.parquet": E27_RESULTS_DIR / "models" / "E27-D" / "predictions_validation_seed42.parquet",
        "ref_e27_d_res_predictions_train_stop.parquet": E27_RESULTS_DIR / "models" / "E27-D-RES" / "predictions_train_stop_seed42.parquet",
        "ref_e27_d_res_predictions_validation.parquet": E27_RESULTS_DIR / "models" / "E27-D-RES" / "predictions_validation_seed42.parquet",
    }
    missing_refs = [k for k, p in frozen_refs.items() if not p.is_file()]
    if missing_refs:
        raise FileNotFoundError(f"Missing frozen DEC-EXP-027 baseline prediction files: {missing_refs}")

    # 2. Materialize (or fail-closed verify & reuse) versioned EREL_20270102_pit_v2
    EREL_V2_OUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    erel_staging = EREL_V2_OUT_DIR.parent / f".staging_{EREL_V2_RELEASE_ID}"
    duckdb_tmp = OUT_PKG_DIR.parent / f".duckdb_tmp_{DEC_ID_EXP028.lower()}"
    pkg_staging = OUT_PKG_DIR.parent / f".staging_{OUT_PKG_DIR.name}"
    if pkg_staging.exists():
        shutil.rmtree(pkg_staging, ignore_errors=True)
    pkg_staging.mkdir(parents=True, exist_ok=True)

    try:
        if args.reuse_erel:
            print(f"[2/4] Verifying & reusing existing {EREL_V2_RELEASE_ID}...", flush=True)
            erel_manifest = _load_and_verify_existing_erel(EREL_V2_OUT_DIR)
            _track()
            print(f"  [PASS] Verified existing {EREL_V2_RELEASE_ID} ({len(erel_manifest['files'])} files, test_rows=0)", flush=True)
        else:
            print(f"[2/4] Materializing {EREL_V2_RELEASE_ID} under PIT Policy V2...", flush=True)
            for d in (erel_staging, duckdb_tmp):
                if d.exists():
                    shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True, exist_ok=True)
            con = duckdb.connect()
            try:
                for k, v in DEFAULT_DUCKDB_CONFIG.items():
                    con.execute(f"SET {k} = {sql_quote(v) if isinstance(v, str) else v}")
                con.execute("SET memory_limit = '1500MB'")
                con.execute("SET threads = 2")
                con.execute(f"SET temp_directory = {sql_quote(duckdb_tmp)}")

                erel_manifest = materialize_erel_pit_v2_cohort(
                    con,
                    out_dir=erel_staging,
                    split_map_path=SPLIT_MAP,
                    allowed_splits=("TRAIN_FIT", "TRAIN_STOP", "VALIDATION"),
                    repo_root=REPO_ROOT,
                    data_lock_path=DATA_LOCK,
                    expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
                    expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
                    n_partitions=8,
                )
                _track()
            finally:
                con.close()
                gc.collect()

            _windows_safe_publish(erel_staging, EREL_V2_OUT_DIR, "extract_manifest_v2.json")
            print(
                f"  [PASS] {EREL_V2_RELEASE_ID} published ({erel_manifest['anchor_cases']:,} cases, "
                f"ap={erel_manifest['audits']['seq_applprev_pit_v2']['n_events']:,}, "
                f"mon={erel_manifest['audits']['seq_cba2_monthly']['rows']:,}, "
                f"set={erel_manifest['audits']['set_bureau_contracts_active']['rows']:,}, "
                f"pay={erel_manifest['audits']['graph_payment_months_active']['rows']:,}, "
                f"USS={proc.memory_full_info().uss / GB:.2f} GB)",
                flush=True,
            )

        # 3. Assemble Kaggle Multi-Rep Package (extracts + frozen baseline refs + contracts + repo zip + runner)
        print("[3/4] Assembling Kaggle Private Dataset package...", flush=True)
        for fname in erel_manifest["files"]:
            shutil.copy2(EREL_V2_OUT_DIR / fname, pkg_staging / fname)
        shutil.copy2(EREL_V2_OUT_DIR / "extract_manifest_v2.json", pkg_staging / "extract_manifest_v2.json")
        for dst_name, src_p in frozen_refs.items():
            shutil.copy2(src_p, pkg_staging / dst_name)

        (pkg_staging / "representation_contracts_v2.json").write_text(
            json.dumps(export_representation_contracts_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (pkg_staging / "e27_compatibility_audit.json").write_text(
            json.dumps(e27_compat, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        zip_meta = package_repo_source_zip(pkg_staging / "credit_risk_src.zip")
        shutil.copy2(KAGGLE_RUNNER_PY, pkg_staging / KAGGLE_RUNNER_PY.name)

        files_meta = {
            fp.name: {"sha256": sha256_file(fp), "bytes": fp.stat().st_size}
            for fp in sorted(pkg_staging.iterdir())
            if fp.is_file()
        }
        _track()
        ds_manifest = {
            "schema_version": "DEC-EXP-028-dataset-v1",
            "dec_id": DEC_ID_EXP028,
            "release_id": EREL_V2_RELEASE_ID,
            "experiment_label": EXPERIMENT_LABEL_EXP028,
            "pit_certification": PIT_CERTIFICATION_EXP028,
            "promotion": PROMOTION_STATUS_EXP028,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head": current_git_head(),
            "test_rows": 0,
            "anchor_cases": erel_manifest["anchor_cases"],
            "hashes": {
                "source_lock_sha256": sha256_file(DATA_LOCK),
                "split_map_sha256": PINNED_SPLIT_MAP_SHA256,
                "pit_policy_v2_hash": compute_pit_policy_v2_hash(),
                "representation_contract_sha256": compute_representation_contract_hash(),
                "rep_builders_v2_hash": compute_rep_builders_v2_hash(),
                "e27_contract_v2_sha256": e27_compat["hashes"]["contract_v2_sha256"],
                "credit_risk_src_zip_sha256": zip_meta["sha256"],
                "src_tree_sha256": zip_meta["src_tree_sha256"],
            },
            "audits": erel_manifest["audits"],
            "resources": {
                "peak_rss_gb": round(peak_rss, 3),
                "peak_uss_gb": round(peak_uss, 3),
                "total_runtime_sec": round(time.monotonic() - t0, 2),
            },
            "files": files_meta,
        }
        (pkg_staging / "dataset_manifest.json").write_text(json.dumps(ds_manifest, indent=2) + "\n", encoding="utf-8")

        OUT_PKG_DIR.parent.mkdir(parents=True, exist_ok=True)
        _windows_safe_publish(pkg_staging, OUT_PKG_DIR, "dataset_manifest.json")

        # 4. Build Kaggle GPU Notebook
        print("[4/4] Generating Kaggle GPU notebook...", flush=True)
        build_kaggle_notebook(KAGGLE_NOTEBOOK_IPYNB)

        total_mb = sum(p.stat().st_size for p in OUT_PKG_DIR.iterdir() if p.is_file()) / (1024 ** 2)
        print(
            f"\n[PASS] DEC-EXP-028 Multi-Rep Package built at {OUT_PKG_DIR}\n"
            f"  Files: {len(files_meta) + 1} | Total Size: {total_mb:.1f} MB | "
            f"Peak RSS: {peak_rss:.3f} GB | Peak USS: {peak_uss:.3f} GB | "
            f"Runtime: {time.monotonic() - t0:.1f}s | test_rows: 0"
        )
        return 0
    finally:
        for d in (erel_staging, pkg_staging, duckdb_tmp):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
