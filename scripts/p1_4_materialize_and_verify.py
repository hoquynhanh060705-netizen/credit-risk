"""P1.4 Real-Cohort Materialization, Parity Verification, Reproducibility & Resource Benchmark.

Executes P1.4A (`cba_contract_t0` + `e08_static` single pass), P1.4B (`applprev_t0`),
P1.4D (`extract_manifest.json` + atomic publish to `EREL_20261229_p1_4`), `e08_8` Virtual
Feature View check, P1.3 regression check, reproducibility check, and parity against
independent B3 & E08 baselines in isolated subprocesses (`DuckDB 1500MB, threads=2`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import duckdb
import psutil
import pyarrow.parquet as pq

from credit_risk.features.builders import (
    CohortBuildContext,
    compute_pit_policy_hash,
    compute_tabular_formula_hash,
)
from credit_risk.features.cache import SPLIT_TO_STEM, verify_cached_matrix
from credit_risk.features.depth2_e08 import (
    CBA_FEATURE_NAMES,
    E08_8_FEATURES,
    E08_D_CBA,
    compute_e08_formula_hash,
    extract_cba_and_e08_static_cohort,
)
from credit_risk.features.manifest import (
    atomic_publish_directory,
    compute_file_sha256,
    load_and_verify_extract_diagnostics,
    verify_cohort_manifest,
    verify_extract_integrity_and_ordering,
    verify_extract_manifest,
    write_extract_manifest,
)
from credit_risk.features.sequence_extract import (
    APPLPREV_EVENT_COLUMNS,
    audit_applprev_pit_parquet,
    compute_applprev_formula_hash,
    extract_applprev_t0_cohort,
)
from credit_risk.features.sources import (
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    sql_quote,
)
from credit_risk.features.views import create_profile_feature_view

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "credit-risk-data"
RELEASE = "SREL_20261110_train_v2"
SPLIT_MAP = DATA / "02_silver/home_credit_2024/releases" / RELEASE / "diagnostics/pinned_case_split_map.parquet"
DATA_LOCK = ROOT / "DATA_LOCK.json"

P1_3_COHORT_DIR = DATA / "02_features/cohort_tabular/FREL_20261229_p1_3"
CACHE_ROOT = DATA / "03_training_datasets"
EXTRACT_BASE = DATA / "02_features/representation_extracts"
EXTRACT_RELEASE_ID = "EREL_20261229_p1_4"
EXTRACT_DIR = EXTRACT_BASE / EXTRACT_RELEASE_ID

B3_CBA_DIR = ROOT / ".tmp/phase2_bench/cba_bronze"
B3_APPLPREV_DIR = ROOT / ".tmp/phase2_bench/applprev_bronze"
E08_GNN_DIR = ROOT / "models/challenger_v5/hetero_gnn"

WORK = ROOT / ".tmp/p1_4_run"
OUT_JSON = ROOT / "reports/benchmarks/phase2/p1_4_extracts_and_e08.json"
OUT_MD = ROOT / "reports/benchmarks/phase2/p1_4_extracts_and_e08.md"

SPLITS = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION")
RESOURCE_BUDGET_USS_GB = 3.5


class ResourceMonitor:
    """Measure Peak RSS, Peak USS, and DuckDB temp spill concurrently."""

    def __init__(self, spill_dir: Path) -> None:
        self.proc = psutil.Process()
        self.spill = spill_dir
        self.rss = 0
        self.uss = 0
        self.spilled = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while True:
            mem = self.proc.memory_full_info()
            self.rss = max(self.rss, mem.rss)
            self.uss = max(self.uss, mem.uss)
            try:
                self.spilled = max(self.spilled, sum(p.stat().st_size for p in self.spill.rglob("*") if p.is_file()))
            except OSError:
                pass
            if self.done.wait(0.15):
                return

    def stop(self) -> dict[str, float]:
        self.done.set()
        self.thread.join()
        return {
            "peak_rss_gb": round(self.rss / 1024**3, 3),
            "peak_uss_gb": round(self.uss / 1024**3, 3),
            "peak_spill_mb": round(self.spilled / 1024**2, 1),
        }


def _make_con(spill_dir: Path, *, preserve_insertion_order: bool = True) -> duckdb.DuckDBPyConnection:
    spill_dir.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(
        config={
            "memory_limit": "1500MB",
            "threads": 2,
            "preserve_insertion_order": preserve_insertion_order,
            "temp_directory": str(spill_dir),
            "max_temp_directory_size": "20GB",
        }
    )


def _ctx() -> CohortBuildContext:
    return CohortBuildContext(
        split_map_path=SPLIT_MAP,
        expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
        expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
        data_lock_path=DATA_LOCK,
        repo_root=ROOT,
    )


def _run_e08_worker(out_dir: Path, report_path: Path) -> None:
    spill_dir = WORK / f"_spill_e08_{out_dir.name}"
    if spill_dir.exists():
        shutil.rmtree(spill_dir, ignore_errors=True)
    mon = ResourceMonitor(spill_dir)
    t0 = time.perf_counter()
    con = _make_con(spill_dir)
    try:
        res = extract_cba_and_e08_static_cohort(
            con,
            _ctx(),
            cba_contract_out_path=out_dir / "cba_contract_t0.parquet",
            e08_static_out_path=out_dir / "e08_static.parquet",
            n_partitions=8,
            run_independent_audit=True,
        )
    finally:
        con.close()
        shutil.rmtree(spill_dir, ignore_errors=True)
    res["runtime_sec"] = round(time.perf_counter() - t0, 2)
    res["resources"] = mon.stop()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")


def _run_applprev_worker(out_dir: Path, report_path: Path) -> None:
    spill_dir = WORK / f"_spill_applprev_{out_dir.name}"
    if spill_dir.exists():
        shutil.rmtree(spill_dir, ignore_errors=True)
    mon = ResourceMonitor(spill_dir)
    t0 = time.perf_counter()
    con = _make_con(spill_dir)
    try:
        res = extract_applprev_t0_cohort(
            con,
            _ctx(),
            out_dir / "applprev_t0.parquet",
            run_audit=True,
        )
    finally:
        con.close()
        shutil.rmtree(spill_dir, ignore_errors=True)
    res["runtime_sec"] = round(time.perf_counter() - t0, 2)
    res["resources"] = mon.stop()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")


def _spawn_worker(worker: str, out_dir: Path, report_path: Path) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        worker,
        "--out-dir",
        str(out_dir),
        "--report-path",
        str(report_path),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(report_path.read_text(encoding="utf-8"))


def _compare_keyed_tables(
    con: duckdb.DuckDBPyConnection,
    *,
    name: str,
    new_sql: str,
    base_sql: str,
    key_cols: tuple[str, ...],
    value_cols: tuple[str, ...],
) -> dict[str, Any]:
    """Compare key coverage, NULL masks, exact diffs, and max_abs_diff using DuckDB SQL."""
    join_cond = " AND ".join(f"n.{k} = b.{k}" for k in key_cols)
    key_missing = con.execute(
        f"""
        WITH n AS ({new_sql}), b AS ({base_sql})
        SELECT
            (SELECT COUNT(*) FROM n) AS new_rows,
            (SELECT COUNT(*) FROM b) AS base_rows,
            (SELECT COUNT(*) FROM n ANTI JOIN b USING ({', '.join(key_cols)})) AS extra_in_new,
            (SELECT COUNT(*) FROM b ANTI JOIN n USING ({', '.join(key_cols)})) AS missing_in_new
        """
    ).fetchone()
    new_rows, base_rows, extra_in_new, missing_in_new = (int(x) for x in key_missing)

    null_mismatches: dict[str, int] = {}
    value_mismatches: dict[str, int] = {}
    max_abs_diffs: dict[str, float] = {}
    con.execute(f"CREATE OR REPLACE TEMP VIEW _cmp_new AS {new_sql}")
    con.execute(f"CREATE OR REPLACE TEMP VIEW _cmp_base AS {base_sql}")
    col_types = {r[0]: str(r[1]).upper() for r in con.execute("DESCRIBE SELECT * FROM _cmp_new").fetchall()}

    for col in value_cols:
        ctype = col_types.get(col, "")
        is_numeric = any(tok in ctype for tok in ("INT", "FLOAT", "DOUBLE", "DECIMAL", "HUGEINT", "REAL"))
        max_abs_expr = (
            f'COALESCE(MAX(ABS(CAST(n."{col}" AS DOUBLE) - CAST(b."{col}" AS DOUBLE))) '
            f'FILTER (WHERE n."{col}" IS NOT NULL AND b."{col}" IS NOT NULL), 0.0)'
            if is_numeric
            else "0.0::DOUBLE"
        )
        stats = con.execute(
            f"""
            SELECT
                COUNT(*) FILTER (WHERE (n."{col}" IS NULL) <> (b."{col}" IS NULL)) AS null_diff,
                COUNT(*) FILTER (
                    WHERE (n."{col}" IS NOT NULL AND b."{col}" IS NOT NULL)
                      AND n."{col}" IS DISTINCT FROM b."{col}"
                ) AS val_diff,
                {max_abs_expr} AS max_abs
            FROM _cmp_new n
            JOIN _cmp_base b ON {join_cond}
            """
        ).fetchone()
        nd, vd, mad = int(stats[0]), int(stats[1]), float(stats[2])
        if nd:
            null_mismatches[col] = nd
        if vd:
            value_mismatches[col] = vd
        if mad > 0.0:
            max_abs_diffs[col] = mad

    con.execute("DROP VIEW IF EXISTS _cmp_new")
    con.execute("DROP VIEW IF EXISTS _cmp_base")

    passed = (
        new_rows == base_rows
        and extra_in_new == 0
        and missing_in_new == 0
        and not null_mismatches
        and not value_mismatches
    )
    return {
        "name": name,
        "passed": passed,
        "new_rows": new_rows,
        "base_rows": base_rows,
        "extra_in_new": extra_in_new,
        "missing_in_new": missing_in_new,
        "null_mismatches": null_mismatches,
        "value_mismatches": value_mismatches,
        "max_abs_diffs": max_abs_diffs,
    }


def _check_schema(parquet_path: Path, expected_types: dict[str, str]) -> dict[str, Any]:
    sch = pq.read_schema(parquet_path)
    actual = {field.name: str(field.type) for field in sch}
    mismatches = {
        col: {"expected": exp, "actual": actual.get(col)}
        for col, exp in expected_types.items()
        if actual.get(col) != exp
    }
    return {"passed": not mismatches, "actual_types": actual, "mismatches": mismatches}


def build_skipped_repro_state() -> dict[str, Any]:
    """Fail-closed representation for skipped reproducibility checks (never reports PASS=True)."""
    return {
        "skipped": True,
        "e08_static": {"passed": None, "status": "NOT_RUN"},
        "cba_contract_t0": {"passed": None, "status": "NOT_RUN"},
        "applprev_t0": {"passed": None, "status": "NOT_RUN"},
    }


def _verify_all(
    extract_dir: Path,
    workers_meta: dict[str, Any] | None = None,
    *,
    skip_repro: bool = False,
) -> dict[str, Any]:
    spill_dir = WORK / "_spill_verify"
    if spill_dir.exists():
        shutil.rmtree(spill_dir, ignore_errors=True)
    con = _make_con(spill_dir)
    try:
        # 1. Verify Extract Manifest against LIVE DATA_LOCK, split_map, pit_policy, formula hashes, and attached diagnostics
        live_lock_sha = compute_file_sha256(DATA_LOCK)
        manifest = verify_extract_manifest(
            extract_dir,
            expected_source_lock_sha256=live_lock_sha,
            expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            expected_pit_policy_hash=compute_pit_policy_hash(),
            expected_e08_formula_hash=compute_e08_formula_hash(),
            expected_applprev_formula_hash=compute_applprev_formula_hash(),
            required_files=("cba_contract_t0.parquet", "e08_static.parquet", "applprev_t0.parquet"),
            require_diagnostics=True,
        )
        if workers_meta is None:
            workers_meta = load_and_verify_extract_diagnostics(extract_dir, manifest)

        # 2. Schema, unique keys, ordering contract, and direct live PIT checks on the Parquet files
        cba_path = extract_dir / "cba_contract_t0.parquet"
        static_path = extract_dir / "e08_static.parquet"
        prev_path = extract_dir / "applprev_t0.parquet"

        integrity_and_ordering = verify_extract_integrity_and_ordering(
            con,
            extract_dir,
            expected_static_rows=sum(PINNED_AUTHORIZED_COHORT_COUNTS.values()),
            fail_on_error=False,
        )
        live_applprev_audit = audit_applprev_pit_parquet(con, prev_path)

        schemas = {
            "cba_contract_t0": _check_schema(
                cba_path,
                {"case_id": "int64", "rn": "int64", **{f"x{i}": "float" for i in range(E08_D_CBA)}},
            ),
            "e08_static": _check_schema(
                static_path,
                {
                    "case_id": "int64",
                    "date_decision": "date32[day]",
                    "WEEK_NUM": "int64",
                    "total_nodes": "int32",
                    **{c: "float" for c in E08_8_FEATURES},
                },
            ),
            "applprev_t0": _check_schema(
                prev_path,
                {
                    "case_id": "int64",
                    "num_group1": "int64",
                    "cdays": "int32",
                    "t0days": "int32",
                    **{c: "float" for c in APPLPREV_EVENT_COLUMNS[4:]},
                },
            ),
        }

        # 3. Parity checks against independent B3 & E08 baselines
        parity: dict[str, Any] = {}
        parity["b3_cba_contract_t0"] = _compare_keyed_tables(
            con,
            name="b3_cba_contract_t0",
            new_sql=f"SELECT * FROM read_parquet({sql_quote(cba_path)})",
            base_sql=f"SELECT * FROM read_parquet({sql_quote(B3_CBA_DIR / 'cba_contract_t0.parquet')})",
            key_cols=("case_id", "rn"),
            value_cols=tuple(f"x{i}" for i in range(E08_D_CBA)),
        )
        parity["b3_cba_static_t0"] = _compare_keyed_tables(
            con,
            name="b3_cba_static_t0",
            new_sql=f"SELECT case_id, total_nodes, {', '.join(E08_8_FEATURES)} FROM read_parquet({sql_quote(static_path)})",
            base_sql=f"SELECT * FROM read_parquet({sql_quote(B3_CBA_DIR / 'cba_static_t0.parquet')})",
            key_cols=("case_id",),
            value_cols=("total_nodes", *E08_8_FEATURES),
        )
        for split in SPLITS:
            stem = SPLIT_TO_STEM[split]
            parity[f"e08_static_{stem}"] = _compare_keyed_tables(
                con,
                name=f"e08_static_{stem}",
                new_sql=(
                    f"SELECT s.case_id, {', '.join(E08_8_FEATURES)} "
                    f"FROM read_parquet({sql_quote(static_path)}) s "
                    f"JOIN read_parquet({sql_quote(SPLIT_MAP)}) m ON s.case_id = m.case_id "
                    f"WHERE m.internal_subsplit = '{split}'"
                ),
                base_sql=f"SELECT * FROM read_parquet({sql_quote(E08_GNN_DIR / f'features_{stem}_e08_static.parquet')})",
                key_cols=("case_id",),
                value_cols=E08_8_FEATURES,
            )

        parity["b3_applprev_t0"] = _compare_keyed_tables(
            con,
            name="b3_applprev_t0",
            new_sql=f"SELECT * FROM read_parquet({sql_quote(prev_path)})",
            base_sql=f"SELECT * FROM read_parquet({sql_quote(B3_APPLPREV_DIR / 'applprev_t0.parquet')})",
            key_cols=("case_id", "cdays", "num_group1"),
            value_cols=("t0days", *APPLPREV_EVENT_COLUMNS[4:]),
        )
        # Verify exact row-by-row sort order parity on applprev_t0
        order_diff = int(
            con.execute(
                f"""
                WITH n AS (SELECT row_number() OVER () AS idx, case_id, cdays, num_group1 FROM read_parquet({sql_quote(prev_path)})),
                     b AS (SELECT row_number() OVER () AS idx, case_id, cdays, num_group1 FROM read_parquet({sql_quote(B3_APPLPREV_DIR / 'applprev_t0.parquet')}))
                SELECT COUNT(*) FROM n JOIN b USING (idx)
                WHERE n.case_id <> b.case_id OR n.cdays <> b.cdays OR n.num_group1 <> b.num_group1
                """
            ).fetchone()[0]
        )
        parity["b3_applprev_t0"]["row_order_mismatches"] = order_diff
        parity["b3_applprev_t0"]["passed"] = parity["b3_applprev_t0"]["passed"] and order_diff == 0

        # 4. Virtual Feature View `e08_8` verification (1,297,556 x 8 FLOAT features, zero TEST rows)
        t_v = time.perf_counter()
        v_e08 = create_profile_feature_view(
            con,
            profile_name="e08_8",
            cohort_dir=P1_3_COHORT_DIR,
            extract_dir=extract_dir,
            split_map_path=SPLIT_MAP,
            data_lock_path=DATA_LOCK,
        )
        view_count = int(con.execute(f"SELECT COUNT(*) FROM {v_e08}").fetchone()[0])
        view_types = {
            r[0]: r[1]
            for r in con.execute(f"DESCRIBE SELECT * FROM {v_e08}").fetchall()
        }
        view_parity = _compare_keyed_tables(
            con,
            name="e08_8_virtual_view",
            new_sql=f"SELECT * FROM {v_e08}",
            base_sql=f"SELECT case_id, {', '.join(E08_8_FEATURES)} FROM read_parquet({sql_quote(static_path)})",
            key_cols=("case_id",),
            value_cols=E08_8_FEATURES,
        )
        e08_view_check = {
            "passed": view_count == 1_297_556 and len(view_types) == 9 and view_parity["passed"],
            "rows": view_count,
            "columns": list(view_types.keys()),
            "dtypes": view_types,
            "runtime_sec": round(time.perf_counter() - t_v, 3),
            "parity": view_parity,
        }

        # 5. Reproducibility checks in clean temp dir using isolated subprocesses
        if skip_repro:
            repro = build_skipped_repro_state()
        else:
            repro_dir = WORK / "repro_verify"
            if repro_dir.exists():
                shutil.rmtree(repro_dir, ignore_errors=True)
            repro_e08_meta = _spawn_worker("e08", repro_dir, WORK / "repro_e08_meta.json")
            repro_prev_meta = _spawn_worker("applprev", repro_dir, WORK / "repro_prev_meta.json")

            repro = {
                "skipped": False,
                "e08_static": _compare_keyed_tables(
                    con,
                    name="repro_e08_static",
                    new_sql=f"SELECT * FROM read_parquet({sql_quote(repro_dir / 'e08_static.parquet')})",
                    base_sql=f"SELECT * FROM read_parquet({sql_quote(static_path)})",
                    key_cols=("case_id",),
                    value_cols=("date_decision", "WEEK_NUM", "total_nodes", *E08_8_FEATURES),
                ),
                "cba_contract_t0": _compare_keyed_tables(
                    con,
                    name="repro_cba_contract_t0",
                    new_sql=f"SELECT * FROM read_parquet({sql_quote(repro_dir / 'cba_contract_t0.parquet')})",
                    base_sql=f"SELECT * FROM read_parquet({sql_quote(cba_path)})",
                    key_cols=("case_id", "rn"),
                    value_cols=tuple(f"x{i}" for i in range(E08_D_CBA)),
                ),
                "applprev_t0": _compare_keyed_tables(
                    con,
                    name="repro_applprev_t0",
                    new_sql=f"SELECT * FROM read_parquet({sql_quote(repro_dir / 'applprev_t0.parquet')})",
                    base_sql=f"SELECT * FROM read_parquet({sql_quote(prev_path)})",
                    key_cols=("case_id", "cdays", "num_group1"),
                    value_cols=("t0days", *APPLPREV_EVENT_COLUMNS[4:]),
                ),
                "e08_runtime_sec": repro_e08_meta["runtime_sec"],
                "applprev_runtime_sec": repro_prev_meta["runtime_sec"],
            }
            shutil.rmtree(repro_dir, ignore_errors=True)

        # 6. P1.3 Regression verification (must remain untouched & valid against live DATA_LOCK)
        verify_cohort_manifest(
            P1_3_COHORT_DIR,
            expected_source_lock_sha256=live_lock_sha,
            expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            expected_pit_policy_hash=compute_pit_policy_hash(),
            expected_tabular_formula_hash=compute_tabular_formula_hash(),
            expected_p2_formula_hash=None,
        )
        p1_3_cache_checks = {}
        for prof in ("pit1_comp_124", "comp_106"):
            matches = [d for d in sorted(CACHE_ROOT.glob(f"{prof}_*")) if (d / "matrix_manifest.json").is_file()]
            if not matches:
                raise FileNotFoundError(f"No P1.3 cached matrix manifest found under {CACHE_ROOT} for profile '{prof}'")
            for cache_dir in matches:
                verify_cached_matrix(
                    cache_dir,
                    profile_name=prof,
                    cohort_dir=P1_3_COHORT_DIR,
                    split_map_path=SPLIT_MAP,
                    data_lock_path=DATA_LOCK,
                    repo_root=ROOT,
                )
            p1_3_cache_checks[prof] = [d.name for d in matches]
        p1_3_regression = {"passed": True, "cohort_manifest_ok": True, "cached_profiles": p1_3_cache_checks}
    finally:
        con.close()
        shutil.rmtree(spill_dir, ignore_errors=True)

    # Audit & Resource Gates
    e08_meta = workers_meta["e08"]
    prev_meta = workers_meta["applprev"]
    audit_gate = (
        e08_meta["node_audit"].get("closed_nodes_with_post_t0_repayment", -1) == 0
        and e08_meta["node_audit"].get("nodes_with_start_ge_t0", -1) == 0
        and e08_meta["node_audit"].get("nodes_d2_not_before_t0", -1) == 0
        and e08_meta["independent_pit_audit"].get("d2_act_violations", -1) == 0
        and e08_meta["independent_pit_audit"].get("d2_cls_violations", -1) == 0
        and prev_meta["audit"].get("cdays_ge_t0_violations", -1) == 0
        and prev_meta["audit"].get("unmasked_post_t0_debt_violations", -1) == 0
        and live_applprev_audit.get("cdays_ge_t0_violations", -1) == 0
        and live_applprev_audit.get("unmasked_post_t0_debt_violations", -1) == 0
    )
    peak_uss = max(
        e08_meta["resources"]["peak_uss_gb"],
        prev_meta["resources"]["peak_uss_gb"],
    )
    failures: list[str] = []
    if not audit_gate:
        failures.append("PIT audit violations != 0")
    if not integrity_and_ordering["passed"]:
        failures.append("Extract unique-key or ordering contract check failed")
    for k, s in schemas.items():
        if not s["passed"]:
            failures.append(f"Schema check failed: {k}")
    for k, p in parity.items():
        if not p["passed"]:
            failures.append(f"Parity check failed: {k}")
    if not e08_view_check["passed"]:
        failures.append("e08_8 Virtual View check failed")
    if not repro.get("skipped", False):
        for k in ("e08_static", "cba_contract_t0", "applprev_t0"):
            if not repro[k]["passed"]:
                failures.append(f"Reproducibility failed: {k}")
    if peak_uss >= RESOURCE_BUDGET_USS_GB:
        failures.append(f"Peak USS {peak_uss} GB >= budget {RESOURCE_BUDGET_USS_GB} GB")

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "release_id": EXTRACT_RELEASE_ID,
        "extract_dir": str(extract_dir),
        "acceptance_passed": len(failures) == 0,
        "failures": failures,
        "manifest": manifest,
        "workers": workers_meta,
        "integrity_and_ordering": integrity_and_ordering,
        "live_applprev_audit": live_applprev_audit,
        "schemas": schemas,
        "parity": parity,
        "e08_8_virtual_view": e08_view_check,
        "reproducibility": {k: v for k, v in repro.items()},
        "p1_3_regression": p1_3_regression,
        "resource_summary": {
            "e08_peak_rss_gb": e08_meta["resources"]["peak_rss_gb"],
            "e08_peak_uss_gb": e08_meta["resources"]["peak_uss_gb"],
            "e08_peak_spill_mb": e08_meta["resources"]["peak_spill_mb"],
            "e08_runtime_sec": e08_meta["runtime_sec"],
            "applprev_peak_rss_gb": prev_meta["resources"]["peak_rss_gb"],
            "applprev_peak_uss_gb": prev_meta["resources"]["peak_uss_gb"],
            "applprev_peak_spill_mb": prev_meta["resources"]["peak_spill_mb"],
            "applprev_runtime_sec": prev_meta["runtime_sec"],
            "max_peak_uss_gb": peak_uss,
            "uss_budget_gb": RESOURCE_BUDGET_USS_GB,
        },
    }


def _write_markdown_report(result: dict[str, Any]) -> None:
    lines = [
        "# Phase 2 P1.4 — Representation Extracts (`EREL_20261229_p1_4`), `e08_8` & Parity Report",
        "",
        f"- **Generated (UTC):** `{result['generated_at_utc']}`",
        f"- **Release:** `{result['release_id']}` (`{result['extract_dir']}`)",
        f"- **Acceptance Passed:** `{result['acceptance_passed']}`",
        f"- **Failures:** `{result['failures']}`",
        "",
        "## 1. Resource & Runtime (DuckDB 1500MB, 2 threads, isolated subprocesses)",
        "",
        "| Worker | Peak RSS (GB) | Peak USS (GB) | Peak Spill (MB) | Runtime (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| P1.4A (`cba_contract_t0` + `e08_static`) | {result['resource_summary']['e08_peak_rss_gb']} | {result['resource_summary']['e08_peak_uss_gb']} | {result['resource_summary']['e08_peak_spill_mb']} | {result['resource_summary']['e08_runtime_sec']} |",
        f"| P1.4B (`applprev_t0`) | {result['resource_summary']['applprev_peak_rss_gb']} | {result['resource_summary']['applprev_peak_uss_gb']} | {result['resource_summary']['applprev_peak_spill_mb']} | {result['resource_summary']['applprev_runtime_sec']} |",
        "",
        "## 2. Independent PIT Audit",
        "",
        f"- **E08 Node Audit:** `{json.dumps(result['workers']['e08']['node_audit'])}`",
        f"- **E08 Independent D2/D1 Audit:** `{json.dumps(result['workers']['e08']['independent_pit_audit'])}`",
        f"- **APPLPREV Audit:** `{json.dumps(result['workers']['applprev']['audit'])}`",
        "",
        "## 3. Parity vs Independent Baselines",
        "",
        "| Baseline Check | Passed | New Rows | Base Rows | Null Mismatches | Value Mismatches | Max Abs Diff |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for name, p in result["parity"].items():
        lines.append(
            f"| `{name}` | `{p['passed']}` | {p['new_rows']:,} | {p['base_rows']:,} | `{p['null_mismatches']}` | `{p['value_mismatches']}` | `{p['max_abs_diffs']}` |"
        )
    repro_summary = (
        "NOT_RUN (`--skip-repro`)"
        if result["reproducibility"].get("skipped", False)
        else (
            f"`e08_static={result['reproducibility']['e08_static']['passed']}`, "
            f"`cba_contract_t0={result['reproducibility']['cba_contract_t0']['passed']}`, "
            f"`applprev_t0={result['reproducibility']['applprev_t0']['passed']}`"
        )
    )
    lines.extend(
        [
            "",
            "## 4. `e08_8` Virtual View, Reproducibility & P1.3 Regression",
            "",
            f"- **`e08_8` Virtual View:** `passed={result['e08_8_virtual_view']['passed']}`, rows={result['e08_8_virtual_view']['rows']:,}, cols={len(result['e08_8_virtual_view']['columns'])}, runtime={result['e08_8_virtual_view']['runtime_sec']}s",
            f"- **Integrity & Ordering Contract:** `passed={result['integrity_and_ordering']['passed']}`, `cba_contract_t0`: `{result['integrity_and_ordering']['cba_contract_t0']}`, `applprev_t0`: `{result['integrity_and_ordering']['applprev_t0']}`",
            f"- **Reproducibility:** {repro_summary}",
            f"- **P1.3 Regression:** `passed={result['p1_3_regression']['passed']}`",
        ]
    )
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def publish_with_staging_gate(
    staging_dir: Path,
    target_dir: Path,
    *,
    verify_fn: Any,
    allow_replace: bool = False,
) -> dict[str, Any]:
    """Verify completely on `staging_dir` BEFORE atomic publish so prior releases stay intact on FAIL."""
    result = verify_fn(staging_dir)
    if not result.get("acceptance_passed", False):
        raise RuntimeError(
            f"Staging verification FAILED; aborting atomic publish to preserve prior release: {result.get('failures')}"
        )
    published = atomic_publish_directory(staging_dir, target_dir, allow_replace=allow_replace)
    verify_extract_manifest(published, require_diagnostics=True)
    result["extract_dir"] = str(published)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("e08", "applprev"), default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-repro", action="store_true")
    parser.add_argument("--allow-replace", action="store_true")
    args = parser.parse_args()

    if args.worker == "e08":
        _run_e08_worker(args.out_dir, args.report_path)
        return 0
    if args.worker == "applprev":
        _run_applprev_worker(args.out_dir, args.report_path)
        return 0

    WORK.mkdir(parents=True, exist_ok=True)

    if not args.verify_only:
        e08_report = WORK / "p1_4a_e08_worker.json"
        prev_report = WORK / "p1_4b_applprev_worker.json"
        staging = EXTRACT_BASE / f"_staging_{EXTRACT_RELEASE_ID}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)

        e08_meta = _spawn_worker("e08", staging, e08_report)
        prev_meta = _spawn_worker("applprev", staging, prev_report)

        write_extract_manifest(
            staging,
            release_id=EXTRACT_RELEASE_ID,
            source_lock_sha256=compute_file_sha256(DATA_LOCK),
            split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            pit_policy_hash=compute_pit_policy_hash(),
            e08_formula_hash=compute_e08_formula_hash(),
            applprev_formula_hash=compute_applprev_formula_hash(),
            included_extracts=("cba_contract_t0", "e08_static", "applprev_t0"),
            expected_static_rows=sum(PINNED_AUTHORIZED_COHORT_COUNTS.values()),
            diagnostics={"e08": e08_meta, "applprev": prev_meta},
        )
        result = publish_with_staging_gate(
            staging,
            EXTRACT_DIR,
            verify_fn=lambda s_dir: _verify_all(
                s_dir,
                {"e08": e08_meta, "applprev": prev_meta},
                skip_repro=args.skip_repro,
            ),
            allow_replace=args.allow_replace,
        )
    else:
        # Never depends on `.tmp/` worker JSONs; reads `extract_diagnostics.json` from the release itself
        # and re-verifies all Parquet files directly.
        result = _verify_all(EXTRACT_DIR, workers_meta=None, skip_repro=args.skip_repro)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    _write_markdown_report(result)
    if not result["acceptance_passed"]:
        raise RuntimeError(f"P1.4 verification FAILED: {result['failures']}")
    print(f"P1.4 verification PASSED: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
