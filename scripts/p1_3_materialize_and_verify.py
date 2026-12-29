"""P1.3 Real-Cohort Materialization, Parity Verification, Reproducibility & Resource Benchmark.

Runs each phase in an isolated subprocess bounded by DuckDB memory_limit=1500MB, threads=1
(preserve_insertion_order=True for deterministic IEEE floating-point reductions), measuring
Peak RSS, Peak USS, Peak Spill, and D-P1-02 parity across all authorized splits.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import duckdb
import numpy as np
import psutil
import pyarrow.parquet as pq

from credit_risk.features.builders import (
    TABULAR_FEATURE_GROUPS,
    CohortBuildContext,
    build_tabular_group,
    compute_pit_policy_hash,
    compute_tabular_formula_hash,
)
from credit_risk.features.cache import build_cached_split_matrices, verify_cached_matrix
from credit_risk.features.depth2_e08 import P2_28_FEATURES, build_p2_depth2_cohort, compute_p2_formula_hash
from credit_risk.features.manifest import atomic_publish_directory, compute_file_sha256, verify_cohort_manifest, write_cohort_manifest
from credit_risk.features.registry import get_feature_profile
from credit_risk.features.sources import PINNED_AUTHORIZED_COHORT_COUNTS, PINNED_SPLIT_MAP_SHA256, sql_quote
from credit_risk.features.views import create_profile_feature_view

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "credit-risk-data"
RELEASE = "SREL_20261110_train_v2"
SPLIT_MAP = DATA / "02_silver/home_credit_2024/releases" / RELEASE / "diagnostics/pinned_case_split_map.parquet"
GOLD_COMPLETION = ROOT / "data/processed/gold_pit1_completion"
P2_BASELINE_DIR = ROOT / "models/challenger_v5/depth2"

COHORT_BASE = DATA / "02_features/cohort_tabular"
COHORT_RELEASE_ID = "FREL_20261229_p1_3"
COHORT_DIR = COHORT_BASE / COHORT_RELEASE_ID
CACHE_ROOT = DATA / "03_training_datasets"
WORK = ROOT / ".tmp/p1_3_run"
OUT_JSON = ROOT / "reports/benchmarks/phase2/p1_3_parity_and_resources.json"
OUT_MD = ROOT / "reports/benchmarks/phase2/p1_3_parity_and_resources.md"

SPLITS = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION")
SPLIT_TO_STEM = {"TRAIN_FIT": "train_fit", "TRAIN_STOP": "train_stop", "VALIDATION": "validation"}


class ResourceMonitor:
    """Measure Peak RSS, Peak USS, and DuckDB spill concurrently."""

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


def _make_con(spill_dir: Path) -> duckdb.DuckDBPyConnection:
    spill_dir.mkdir(parents=True, exist_ok=True)
    # Single-thread deterministic aggregation preserves exact IEEE floating-point order & 0-ULP reproducibility.
    return duckdb.connect(
        config={
            "memory_limit": "1500MB",
            "threads": 1,
            "preserve_insertion_order": True,
            "temp_directory": str(spill_dir),
            "max_temp_directory_size": "20GB",
        }
    )


def _compare_relations(
    con: duckdb.DuckDBPyConnection,
    rel_new: str,
    rel_base: str,
    cols: list[str],
    dtypes_by_name: dict[str, str],
    *,
    allow_p2_stddev_ulp_tolerance: bool = False,
) -> dict[str, Any]:
    """D-P1-02 parity check across rows, case_id alignment, NULL masks, exact non-float & float32 values."""
    n_new = int(con.execute(f"SELECT COUNT(*) FROM {rel_new}").fetchone()[0])
    n_base = int(con.execute(f"SELECT COUNT(*) FROM {rel_base}").fetchone()[0])
    anti_1 = int(con.execute(f"SELECT COUNT(*) FROM {rel_new} a ANTI JOIN {rel_base} b ON a.case_id = b.case_id").fetchone()[0])
    anti_2 = int(con.execute(f"SELECT COUNT(*) FROM {rel_base} a ANTI JOIN {rel_new} b ON a.case_id = b.case_id").fetchone()[0])

    joined = f"{rel_new} a JOIN {rel_base} b ON a.case_id = b.case_id"
    null_diffs: dict[str, int] = {}
    exact_diffs: dict[str, int] = {}
    f32_diffs: dict[str, int] = {}
    max_abs_f32_delta = 0.0

    # Batch comparisons in chunks of 40 columns to stay light inside DuckDB 1500MB
    for i in range(0, len(cols), 40):
        chunk = cols[i : i + 40]
        exprs: list[str] = []
        for c in chunk:
            exprs.append(f'COUNT(*) FILTER (WHERE (a."{c}" IS NULL) <> (b."{c}" IS NULL))')
            if dtypes_by_name[c] == "float32":
                exprs.append(
                    f'COUNT(*) FILTER (WHERE CAST(a."{c}" AS FLOAT) IS DISTINCT FROM CAST(b."{c}" AS FLOAT))'
                )
            else:
                exprs.append(
                    f'COUNT(*) FILTER (WHERE CAST(a."{c}" AS VARCHAR) IS DISTINCT FROM CAST(b."{c}" AS VARCHAR))'
                    if dtypes_by_name[c] == "category"
                    else f'COUNT(*) FILTER (WHERE a."{c}" IS DISTINCT FROM b."{c}")'
                )
        row = con.execute(f"SELECT {', '.join(exprs)} FROM {joined}").fetchone()
        for j, c in enumerate(chunk):
            nd = int(row[2 * j])
            vd = int(row[2 * j + 1])
            if nd > 0:
                null_diffs[c] = nd
            if vd > 0:
                if dtypes_by_name[c] == "float32":
                    f32_diffs[c] = vd
                else:
                    exact_diffs[c] = vd

    if f32_diffs:
        for c in f32_diffs:
            d = con.execute(
                f'SELECT MAX(ABS(CAST(a."{c}" AS DOUBLE) - CAST(b."{c}" AS DOUBLE))) FROM {joined} WHERE a."{c}" IS NOT NULL AND b."{c}" IS NOT NULL'
            ).fetchone()[0]
            if d is not None:
                max_abs_f32_delta = max(max_abs_f32_delta, float(d))

    unaccepted_f32_diffs = dict(f32_diffs)
    tolerated_cells: list[dict[str, Any]] = []
    if f32_diffs and allow_p2_stddev_ulp_tolerance:
        eps_f64 = float(np.finfo(np.float64).eps)
        unaccepted_f32_diffs = {}
        for c, cnt in f32_diffs.items():
            if not c.endswith("_parent_mean_std"):
                unaccepted_f32_diffs[c] = cnt
                continue
            mean_col = c.replace("_parent_mean_std", "_parent_mean_mean")
            diff_rows = con.execute(
                f'SELECT a.case_id, CAST(a."{c}" AS FLOAT), CAST(b."{c}" AS FLOAT), CAST(b."{mean_col}" AS FLOAT) '
                f'FROM {joined} WHERE CAST(a."{c}" AS FLOAT) IS DISTINCT FROM CAST(b."{c}" AS FLOAT)'
            ).fetchall()
            bad_for_col = 0
            for cid, va, vb, vm in diff_rows:
                if va is None or vb is None:
                    bad_for_col += 1
                    continue
                delta = abs(float(va) - float(vb))
                ulp_f32 = float(np.spacing(np.float32(max(abs(va), abs(vb)))))
                tol_mean = eps_f64 * abs(float(vm or 0.0))
                bound = max(ulp_f32, tol_mean)
                if delta <= bound:
                    tolerated_cells.append(
                        {"case_id": int(cid), "column": c, "delta": delta, "bound": bound}
                    )
                else:
                    bad_for_col += 1
            if bad_for_col > 0:
                unaccepted_f32_diffs[c] = bad_for_col

    passed = (
        n_new == n_base
        and anti_1 == 0
        and anti_2 == 0
        and not null_diffs
        and not exact_diffs
        and not unaccepted_f32_diffs
    )
    return {
        "new_rows": n_new,
        "base_rows": n_base,
        "anti_join_mismatches": anti_1 + anti_2,
        "null_mask_mismatches": null_diffs,
        "exact_nonfloat_mismatches": exact_diffs,
        "float32_mismatches": f32_diffs,
        "unaccepted_float32_mismatches": unaccepted_f32_diffs,
        "tolerated_stddev_pop_cells": tolerated_cells,
        "max_abs_float32_delta": max_abs_f32_delta,
        "passed": passed,
    }


def _child_entrypoint(task: str, arg: str, out_json: Path) -> None:
    spill = WORK / f"spill_{task}_{arg}".replace("/", "_")
    shutil.rmtree(spill, ignore_errors=True)
    mon = ResourceMonitor(spill)
    con = _make_con(spill)
    t0 = time.perf_counter()
    ctx = CohortBuildContext(
        split_map_path=SPLIT_MAP,
        expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
        expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
        data_lock_path="DATA_LOCK.json",
        repo_root=ROOT,
    )
    try:
        if task == "tabular":
            res = build_tabular_group(con, arg, ctx, Path(sys.argv[sys.argv.index("--dir") + 1]))
        elif task == "p2":
            out_dir = Path(sys.argv[sys.argv.index("--dir") + 1])
            res = build_p2_depth2_cohort(
                con, ctx, out_dir / "p2_depth2.parquet", out_dir / "p2_diagnostics.parquet", n_partitions=8, verify_pit=True
            )
        elif task == "cache":
            c_dir = build_cached_split_matrices(
                con,
                profile_name=arg,
                cohort_dir=COHORT_DIR,
                split_map_path=SPLIT_MAP,
                output_root=CACHE_ROOT,
                repo_root=ROOT,
            )
            m = verify_cached_matrix(
                c_dir,
                profile_name=arg,
                cohort_dir=COHORT_DIR,
                split_map_path=SPLIT_MAP,
                data_lock_path="DATA_LOCK.json",
                repo_root=ROOT,
            )
            res = {"profile": arg, "cache_dir": str(c_dir), "cache_key": m["cache_key"], "rows": m["rows"]}
        elif task == "parity_tabular":
            profile_name = arg
            prof = get_feature_profile(profile_name)
            cols = list(prof.column_names)
            dtypes = prof.dtypes_by_name
            split_results: dict[str, Any] = {}
            for sub in SPLITS:
                stem = SPLIT_TO_STEM[sub]
                v_name = create_profile_feature_view(
                    con,
                    profile_name=profile_name,
                    cohort_dir=COHORT_DIR,
                    split_map_path=SPLIT_MAP,
                    allowed_splits=(sub,),
                    data_lock_path="DATA_LOCK.json",
                    repo_root=ROOT,
                )
                base_pq = GOLD_COMPLETION / "matrix" / f"X_{stem}_pit1_completion.parquet"
                con.execute(f"CREATE OR REPLACE TEMP VIEW base_tbl AS SELECT * FROM read_parquet({sql_quote(base_pq)})")
                t_read = time.perf_counter()
                _ = con.execute(f"SELECT case_id, {', '.join(f'\"{c}\"' for c in cols)} FROM {v_name} ORDER BY case_id").to_arrow_reader(65536).read_all()
                view_read_s = round(time.perf_counter() - t_read, 2)
                cmp_view = _compare_relations(con, v_name, "base_tbl", cols, dtypes)
                cmp_view["view_read_seconds"] = view_read_s

                if profile_name in ("pit1_comp_124", "comp_106"):
                    c_dir_p = Path(sys.argv[sys.argv.index("--dir") + 1])
                    c_pq = c_dir_p / f"X_{stem}.parquet"
                    t_c = time.perf_counter()
                    _ = pq.read_table(c_pq)
                    cache_read_s = round(time.perf_counter() - t_c, 2)
                    con.execute(f"CREATE OR REPLACE TEMP VIEW cache_tbl AS SELECT * FROM read_parquet({sql_quote(c_pq)})")
                    cmp_cache = _compare_relations(con, "cache_tbl", "base_tbl", cols, dtypes)
                    cmp_cache["cache_read_seconds"] = cache_read_s
                    # Compare y_<stem>.parquet vs y_<stem>_pit1_completion.parquet
                    y_new = c_dir_p / f"y_{stem}.parquet"
                    y_base = GOLD_COMPLETION / "matrix" / f"y_{stem}_pit1_completion.parquet"
                    y_diff = int(
                        con.execute(
                            f"SELECT COUNT(*) FROM read_parquet({sql_quote(y_new)}) a FULL OUTER JOIN read_parquet({sql_quote(y_base)}) b "
                            f"ON a.case_id = b.case_id WHERE a.target IS DISTINCT FROM b.target OR a.case_id IS NULL OR b.case_id IS NULL"
                        ).fetchone()[0]
                    )
                    cmp_cache["y_mismatches"] = y_diff
                    cmp_cache["passed"] = cmp_cache["passed"] and (y_diff == 0)
                else:
                    cmp_cache = None

                split_results[stem] = {"view_vs_baseline": cmp_view, "cache_vs_baseline": cmp_cache}
            res = {"profile": profile_name, "splits": split_results}
        elif task == "parity_p2":
            dtypes = {c: "float32" for c in P2_28_FEATURES}
            cols = list(P2_28_FEATURES)
            p2_splits: dict[str, Any] = {}
            for sub in SPLITS:
                stem = SPLIT_TO_STEM[sub]
                v_p2 = create_profile_feature_view(
                    con,
                    profile_name="p2_28",
                    cohort_dir=COHORT_DIR,
                    split_map_path=SPLIT_MAP,
                    allowed_splits=(sub,),
                    data_lock_path="DATA_LOCK.json",
                    repo_root=ROOT,
                )
                base_pq = P2_BASELINE_DIR / f"features_{stem}_p2_depth2.parquet"
                con.execute(f"CREATE OR REPLACE TEMP VIEW base_p2 AS SELECT * FROM read_parquet({sql_quote(base_pq)})")
                p2_splits[stem] = _compare_relations(
                    con, v_p2, "base_p2", cols, dtypes, allow_p2_stddev_ulp_tolerance=True
                )
            res = {"profile": "p2_28", "splits": p2_splits}
        else:
            raise ValueError(f"Unknown task '{task}'")

        payload = {**res, "seconds": round(time.perf_counter() - t0, 2), **mon.stop()}
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    finally:
        con.close()
        shutil.rmtree(spill, ignore_errors=True)


def _run_step(task: str, arg: str, extra_dir: Path | None = None, tag: str = "") -> dict[str, Any]:
    out_json = WORK / f"{task}_{arg}{tag}.json".replace("/", "_")
    out_json.unlink(missing_ok=True)
    cmd = [sys.executable, __file__, "--child", task, arg, "--out", str(out_json)]
    if extra_dir is not None:
        cmd.extend(["--dir", str(extra_dir)])
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess failed: {task} {arg} (exit={proc.returncode})")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    if "--child" in sys.argv:
        idx = sys.argv.index("--child")
        _child_entrypoint(sys.argv[idx + 1], sys.argv[idx + 2], Path(sys.argv[sys.argv.index("--out") + 1]))
        return

    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    verify_only = "--verify-only" in sys.argv
    data_lock_sha = compute_file_sha256(ROOT / "DATA_LOCK.json")

    if verify_only:
        prior = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        resources = dict(prior["resources"])
        caches = dict(prior["caches"])
        repro = dict(prior["reproducibility"])
        pit_v = dict(prior["p2_pit_violations"])
        cohort_manifest = verify_cohort_manifest(
            COHORT_DIR,
            expected_source_lock_sha256=data_lock_sha,
            expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            expected_pit_policy_hash=compute_pit_policy_hash(),
            expected_tabular_formula_hash=compute_tabular_formula_hash(),
            expected_p2_formula_hash=compute_p2_formula_hash(),
        )
        for prof, meta in caches.items():
            verify_cached_matrix(
                Path(meta["cache_dir"]),
                profile_name=prof,
                cohort_dir=COHORT_DIR,
                split_map_path=SPLIT_MAP,
                data_lock_path="DATA_LOCK.json",
                repo_root=ROOT,
            )
    else:
        staging_cohort = COHORT_BASE / ".staging_FREL_20261229_p1_3"
        shutil.rmtree(staging_cohort, ignore_errors=True)
        staging_cohort.mkdir(parents=True, exist_ok=True)

        # 1. P1.3A: d01..d09 in isolated subprocesses
        resources = {}
        diags: dict[str, Any] = {}
        for grp in TABULAR_FEATURE_GROUPS:
            print(f"[P1.3A] Materializing {grp} ...", flush=True)
            r = _run_step("tabular", grp, extra_dir=staging_cohort)
            diags[grp] = r
            resources[f"P1.3A:{grp}"] = {k: r[k] for k in ("seconds", "peak_rss_gb", "peak_uss_gb", "peak_spill_mb")}
            print(f"  rows={r['rows']:,}, {r['seconds']}s, USS={r['peak_uss_gb']}GB, spill={r['peak_spill_mb']}MB", flush=True)

        # 2. P1.3B: p2_28 ONLY (e08_8 deferred to P1.4 per B2)
        print("[P1.3B] Materializing p2_depth2 (p2_28 only; e08_8 deferred to P1.4) ...", flush=True)
        r_p2 = _run_step("p2", "p2_depth2", extra_dir=staging_cohort)
        diags["p2_depth2"] = r_p2
        resources["P1.3B:p2_depth2"] = {k: r_p2[k] for k in ("seconds", "peak_rss_gb", "peak_uss_gb", "peak_spill_mb")}
        pit_v = r_p2["pit_audit"]
        if any(pit_v[k] != 0 for k in ("bureau_a_act_violations", "bureau_a_cls_violations", "bureau_b_violations")):
            raise RuntimeError(f"P2 PIT violations detected: {pit_v}")

        # Publish cohort atomically
        write_cohort_manifest(
            staging_cohort,
            release_id=COHORT_RELEASE_ID,
            source_lock_sha256=data_lock_sha,
            split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            pit_policy_hash=compute_pit_policy_hash(),
            tabular_formula_hash=compute_tabular_formula_hash(),
            p2_formula_hash=compute_p2_formula_hash(),
            included_groups=[*TABULAR_FEATURE_GROUPS, "p2_depth2"],
            expected_rows=sum(PINNED_AUTHORIZED_COHORT_COUNTS.values()),
            diagnostics=diags,
        )
        atomic_publish_directory(staging_cohort, COHORT_DIR, allow_replace=True)
        cohort_manifest = verify_cohort_manifest(
            COHORT_DIR,
            expected_source_lock_sha256=data_lock_sha,
            expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            expected_pit_policy_hash=compute_pit_policy_hash(),
            expected_tabular_formula_hash=compute_tabular_formula_hash(),
            expected_p2_formula_hash=compute_p2_formula_hash(),
        )

        # 3. P1.3C: Cached Split Matrices for pit1_comp_124 and comp_106
        caches = {}
        for prof in ("pit1_comp_124", "comp_106"):
            print(f"[P1.3C] Caching split matrices for {prof} ...", flush=True)
            rc = _run_step("cache", prof)
            caches[prof] = rc
            resources[f"P1.3C:cache_{prof}"] = {k: rc[k] for k in ("seconds", "peak_rss_gb", "peak_uss_gb", "peak_spill_mb")}

    # 4. P1.3D: Independent Parity checks (runs in both full and --verify-only)
    parity: dict[str, Any] = {}
    for prof in ("pit1_comp_124", "comp_106", "clean_38"):
        print(f"[P1.3D] Verifying parity for {prof} ...", flush=True)
        c_dir = Path(caches[prof]["cache_dir"]) if prof in caches else None
        rp = _run_step("parity_tabular", prof, extra_dir=c_dir)
        parity[prof] = rp["splits"]
        resources[f"P1.3D:parity_{prof}"] = {k: rp[k] for k in ("seconds", "peak_rss_gb", "peak_uss_gb", "peak_spill_mb")}

    print("[P1.3D] Verifying parity for p2_28 ...", flush=True)
    rp2 = _run_step("parity_p2", "p2_28")
    parity["p2_28"] = rp2["splits"]
    resources[f"P1.3D:parity_p2_28"] = {k: rp2[k] for k in ("seconds", "peak_rss_gb", "peak_uss_gb", "peak_spill_mb")}

    if not verify_only:
        # 5. P1.3D: Reproducibility run #2 (deterministic SHA-256 on normalized ORDER BY case_id outputs)
        repro_dir = WORK / "repro_run2"
        shutil.rmtree(repro_dir, ignore_errors=True)
        repro_dir.mkdir(parents=True, exist_ok=True)
        repro = {}
        for grp in ("d01_applprev", "d05_bureau_a", "d07_static_app"):
            _run_step("tabular", grp, extra_dir=repro_dir, tag="_r2")
            sha1 = cohort_manifest["files"][f"{grp}.parquet"]["sha256"]
            sha2 = compute_file_sha256(repro_dir / f"{grp}.parquet")
            repro[grp] = {"sha256_run1": sha1, "sha256_run2": sha2, "identical": sha1 == sha2}
        _run_step("p2", "p2_depth2", extra_dir=repro_dir, tag="_r2")
        p2_sha1 = cohort_manifest["files"]["p2_depth2.parquet"]["sha256"]
        p2_sha2 = compute_file_sha256(repro_dir / "p2_depth2.parquet")
        repro["p2_depth2"] = {"sha256_run1": p2_sha1, "sha256_run2": p2_sha2, "identical": p2_sha1 == p2_sha2}

    # Evaluate parity & repro gates
    failures: list[str] = []
    for prof, splits in parity.items():
        for stem, res in splits.items():
            if prof == "p2_28":
                if not res["passed"]:
                    failures.append(f"p2_28/{stem} parity failed")
            else:
                if not res["view_vs_baseline"]["passed"]:
                    failures.append(f"{prof}/{stem} virtual view parity failed")
                if res["cache_vs_baseline"] and not res["cache_vs_baseline"]["passed"]:
                    failures.append(f"{prof}/{stem} cached matrix parity failed")
    for k, v in repro.items():
        if not v["identical"]:
            failures.append(f"repro:{k} sha256 mismatch")

    report = {
        "scope": "P1.3_COHORT_MATERIALIZATION_VIEWS_CACHE_AND_PARITY",
        "decision_b2_applied": True,
        "e08_8_status": "DEFERRED_TO_P1_4_NOT_EXECUTED",
        "acceptance_passed": len(failures) == 0,
        "failures": failures,
        "cohort_dir": str(COHORT_DIR),
        "cohort_manifest_hashes": cohort_manifest["hashes"],
        "p2_pit_violations": pit_v,
        "caches": caches,
        "parity": parity,
        "reproducibility": repro,
        "resources": resources,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    # Write concise Markdown report
    comp_view_s = sum(parity["comp_106"][s]["view_vs_baseline"]["view_read_seconds"] for s in ("train_fit", "train_stop", "validation"))
    comp_cache_s = sum(parity["comp_106"][s]["cache_vs_baseline"]["cache_read_seconds"] for s in ("train_fit", "train_stop", "validation"))
    lines = [
        "# Phase 2 — P1.3 Materialization, Virtual Views, Cache & Parity Report",
        "",
        f"- Cohort release: `{COHORT_RELEASE_ID}` (`1.297.556` cases, split-independent, `test_rows=0`)",
        "- `e08_8`: **DEFERRED_TO_P1_4** (per Decision B2; not run, not marked PASS).",
        f"- `comp_106` read speedup: Virtual View `{comp_view_s:.2f}s` vs Cached Matrix `{comp_cache_s:.2f}s`",
        "",
        "## Parity Summary",
        "",
        "| Profile | Split | Mode | Passed | Null Diffs | Exact Diffs | F32 Diffs | Unaccepted F32 | Tolerated STDDEV |",
        "| --- | --- | --- | :---: | --- | --- | --- | --- | --- |",
    ]
    for prof, splits in parity.items():
        for stem, res in splits.items():
            if prof == "p2_28":
                unacc = len(res.get("unaccepted_float32_mismatches", res["float32_mismatches"]))
                tol_n = len(res.get("tolerated_stddev_pop_cells", []))
                lines.append(
                    f"| `{prof}` | `{stem}` | view | {res['passed']} | {len(res['null_mask_mismatches'])} | "
                    f"{len(res['exact_nonfloat_mismatches'])} | {len(res['float32_mismatches'])} | {unacc} | {tol_n} |"
                )
            else:
                v = res["view_vs_baseline"]
                v_unacc = len(v.get("unaccepted_float32_mismatches", v["float32_mismatches"]))
                lines.append(
                    f"| `{prof}` | `{stem}` | view | {v['passed']} | {len(v['null_mask_mismatches'])} | "
                    f"{len(v['exact_nonfloat_mismatches'])} | {len(v['float32_mismatches'])} | {v_unacc} | 0 |"
                )
                c = res["cache_vs_baseline"]
                if c:
                    c_unacc = len(c.get("unaccepted_float32_mismatches", c["float32_mismatches"]))
                    lines.append(
                        f"| `{prof}` | `{stem}` | cache | {c['passed']} | {len(c['null_mask_mismatches'])} | "
                        f"{len(c['exact_nonfloat_mismatches'])} | {len(c['float32_mismatches'])} | {c_unacc} | 0 |"
                    )

    lines += [
        "",
        "## Resource Footprint",
        "",
        "| Step | Time (s) | Peak RSS (GB) | Peak USS (GB) | Peak Spill (MB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for step, r in resources.items():
        lines.append(f"| `{step}` | {r['seconds']} | {r['peak_rss_gb']} | {r['peak_uss_gb']} | {r['peak_spill_mb']} |")
    lines += [
        "",
        "## Reproducibility (Run 1 vs Run 2)",
        "",
        *(f"- `{k}`: identical={v['identical']}" for k, v in repro.items()),
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Written {OUT_JSON} and {OUT_MD}", flush=True)
    if failures:
        raise RuntimeError("P1.3 acceptance failed:\n- " + "\n- ".join(failures))


if __name__ == "__main__":
    main()
