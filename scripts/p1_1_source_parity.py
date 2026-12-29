"""P1.1 Extended Source Parity & Source DQ Gate verification (remaining used tables vs Silver Read-Only).

Reuses B1 results (applprev_1, credit_bureau_a_1, credit_bureau_a_2, credit_bureau_b_2) from
reports/benchmarks/phase2/results.json and verifies the remaining used tables:
base, static_0, static_cb_0, person_1, credit_bureau_b_1, debitcard_1, deposit_1, tax_registry_c_1.

Usage:
    python scripts/p1_1_source_parity.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import duckdb
import psutil

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "credit-risk-data"
RELEASE = "SREL_20261110_train_v2"
SILVER = DATA / "02_silver/home_credit_2024/releases" / RELEASE
SPLIT_MAP = SILVER / "diagnostics/pinned_case_split_map.parquet"
WORK = ROOT / ".tmp/p1_1_parity"
B1_RESULTS = ROOT / "reports/benchmarks/phase2/results.json"
OUT_JSON = ROOT / "reports/benchmarks/phase2/p1_1_source_parity.json"
OUT_MD = ROOT / "reports/benchmarks/phase2/p1_1_source_parity.md"

TARGET_TABLES = (
    ("base", True),
    ("static_0", True),
    ("static_cb_0", False),
    ("person_1", False),
    ("credit_bureau_b_1", False),
    ("debitcard_1", False),
    ("deposit_1", False),
    ("tax_registry_c_1", False),
)
B1_REUSED_TABLES = ("applprev_1", "credit_bureau_a_1", "credit_bureau_a_2", "credit_bureau_b_2")


class ResourceMonitor:
    """Measure Peak RSS and Peak USS separately alongside DuckDB spill."""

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


def _silver_manifest_quarantined() -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for mf in SILVER.glob("batches/*/batch_manifest.json"):
        counts.update(json.loads(mf.read_text(encoding="utf-8"))["row_counts"])
    return counts


def _verify_table_child(table: str, one_to_one: bool, out_dir: Path) -> None:
    from credit_risk.features.dq_gate import run_source_dq_gate
    from credit_risk.features.sources import ALLOWED_FEATURE_SPLITS, build_canonical_source_view
    from credit_risk.silver.contracts import get_table_contract
    from credit_risk.silver.reader import read_silver_table

    spill = out_dir / "spill"
    spill.mkdir(parents=True, exist_ok=True)
    mon = ResourceMonitor(spill)
    con = duckdb.connect(
        config={"memory_limit": "1500MB", "threads": 2, "preserve_insertion_order": False, "temp_directory": str(spill)}
    )
    t0 = time.perf_counter()
    try:
        splits = sorted(ALLOWED_FEATURE_SPLITS)
        # MAJ-P11-01: Build DQ view with exclude_quarantined=False so NULL mandatory keys are measured, not pre-filtered.
        v_base, _ = build_canonical_source_view(
            con, "base", view_name="v_base_auth", split_map_path=SPLIT_MAP, allowed_splits=splits,
            exclude_quarantined=False, repo_root=ROOT,
        )
        if table == "base":
            v_dq, v_bronze, cast_errs = v_base, v_base, {}
            dq = run_source_dq_gate(con, "base", v_dq, try_cast_errors=cast_errs)
        else:
            v_dq, cast_errs = build_canonical_source_view(
                con, table, view_name=f"v_dq_{table}", split_map_path=SPLIT_MAP, allowed_splits=splits,
                exclude_quarantined=False, repo_root=ROOT,
            )
            dq = run_source_dq_gate(
                con, table, v_dq, try_cast_errors=cast_errs, base_relation_name=v_base, require_1_to_1_with_base=one_to_one
            )
            v_bronze, _ = build_canonical_source_view(
                con, table, view_name=f"v_bronze_{table}", split_map_path=SPLIT_MAP, allowed_splits=splits,
                exclude_quarantined=True, repo_root=ROOT,
            )

        raw_view_name = f"_raw_{'v_base_auth' if table == 'base' else f'v_dq_{table}'}"
        raw_rows_total = int(con.execute(f"SELECT COUNT(*) FROM {raw_view_name}").fetchone()[0])
        orphan_vs_full_base = int(
            con.execute(
                f"SELECT COUNT(*) FROM {raw_view_name} r ANTI JOIN read_parquet('{SPLIT_MAP.as_posix()}') s ON r.case_id = s.case_id"
            ).fetchone()[0]
        )
        excluded_by_split_perimeter = raw_rows_total - dq.total_rows - orphan_vs_full_base

        # Read Silver Read-Only for the exact same authorized splits (NO TEST)
        silver_rel = read_silver_table(
            table, release_id=RELEASE, allowed_internal_splits=splits, value_mode="safe_null", con=con
        )
        silver_rel.create_view(f"v_silver_{table}")

        contract = get_table_contract(table)
        pk = list(contract.primary_key)
        cols = list(contract.schema.keys())
        non_pk = [c for c in cols if c not in pk]

        b_schema = [(r[0], r[1]) for r in con.execute(f"DESCRIBE v_bronze_{table}" if table != "base" else "DESCRIBE v_base_auth").fetchall()]
        s_schema = [(r[0], r[1]) for r in con.execute(f"DESCRIBE SELECT {', '.join(cols)} FROM v_silver_{table}").fetchall()]
        b_name = "v_base_auth" if table == "base" else f"v_bronze_{table}"
        s_name = f"v_silver_{table}"

        b_rows = int(con.execute(f"SELECT COUNT(*) FROM {b_name}").fetchone()[0])
        s_rows = int(con.execute(f"SELECT COUNT(*) FROM {s_name}").fetchone()[0])

        # Bi-directional anti-join on grain PK
        on_pk = " AND ".join(f'a."{k}" = b."{k}"' for k in pk)
        b_anti_s = int(con.execute(f"SELECT COUNT(*) FROM {b_name} a ANTI JOIN {s_name} b ON {on_pk}").fetchone()[0])
        s_anti_b = int(con.execute(f"SELECT COUNT(*) FROM {s_name} a ANTI JOIN {b_name} b ON {on_pk}").fetchone()[0])

        # Per-value parity and NULL-mask parity on EVERY column
        exact_mismatches: dict[str, int] = {}
        null_mask_mismatches: dict[str, int] = {}
        float32_mismatches: dict[str, int] = {}

        if non_pk and b_anti_s == 0 and s_anti_b == 0:
            joined = f"{b_name} a JOIN {s_name} b ON {on_pk}"
            diff_exprs = [f'COUNT(*) FILTER (WHERE a."{c}" IS DISTINCT FROM b."{c}")' for c in non_pk]
            null_exprs = [f'COUNT(*) FILTER (WHERE (a."{c}" IS NULL) <> (b."{c}" IS NULL))' for c in non_pk]
            diff_vals = con.execute(f"SELECT {', '.join(diff_exprs)} FROM {joined}").fetchone()
            null_vals = con.execute(f"SELECT {', '.join(null_exprs)} FROM {joined}").fetchone()
            exact_mismatches = {c: int(v) for c, v in zip(non_pk, diff_vals) if v > 0}
            null_mask_mismatches = {c: int(v) for c, v in zip(non_pk, null_vals) if v > 0}

            dbl_mismatch_cols = [c for c in exact_mismatches if contract.schema[c].upper() == "DOUBLE"]
            if dbl_mismatch_cols:
                f32_exprs = [f'COUNT(*) FILTER (WHERE CAST(a."{c}" AS FLOAT) IS DISTINCT FROM CAST(b."{c}" AS FLOAT))' for c in dbl_mismatch_cols]
                f32_vals = con.execute(f"SELECT {', '.join(f32_exprs)} FROM {joined}").fetchone()
                float32_mismatches = {c: int(v) for c, v in zip(dbl_mismatch_cols, f32_vals) if v > 0}

        # MAJ-P11-02: Source layer requires exact bit-for-bit parity on ALL columns (float32 is informational only).
        parity_passed = (
            b_schema == s_schema
            and b_rows == s_rows
            and b_anti_s == 0
            and s_anti_b == 0
            and not null_mask_mismatches
            and not exact_mismatches
        )
        res = {
            "table": table,
            "seconds": round(time.perf_counter() - t0, 2),
            **mon.stop(),
            "perimeter": {
                "raw_rows_total": raw_rows_total,
                "authorized_rows": dq.total_rows,
                "orphan_vs_full_base": orphan_vs_full_base,
                "excluded_by_split_perimeter": excluded_by_split_perimeter,
            },
            "dq": dq.to_dict(),
            "parity": {
                "schema_equal": b_schema == s_schema,
                "bronze_rows": b_rows,
                "silver_rows": s_rows,
                "bronze_anti_silver_pk": b_anti_s,
                "silver_anti_bronze_pk": s_anti_b,
                "null_mask_mismatches": null_mask_mismatches,
                "exact_mismatches": exact_mismatches,
                "float32_mismatches": float32_mismatches,
                "parity_passed": parity_passed,
            },
        }
        (out_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    finally:
        con.close()
        shutil.rmtree(spill, ignore_errors=True)


def _run_child(table: str, one_to_one: bool, tag: str) -> dict:
    out_dir = WORK / f"{table}_{tag}"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, __file__, "--child", table, "--one-to-one" if one_to_one else "--no-one-to-one", "--out", str(out_dir)],
        cwd=ROOT,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess failed for {table} ({tag}) with exit code {proc.returncode}")
    return json.loads((out_dir / "result.json").read_text(encoding="utf-8"))


def main() -> None:
    if "--child" in sys.argv:
        idx = sys.argv.index("--child")
        table = sys.argv[idx + 1]
        one_to_one = "--one-to-one" in sys.argv
        out_dir = Path(sys.argv[sys.argv.index("--out") + 1])
        _verify_table_child(table, one_to_one, out_dir)
        return

    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    silver_counts = _silver_manifest_quarantined()
    b1 = json.loads(B1_RESULTS.read_text(encoding="utf-8"))

    tables_out = {}
    for table, one_to_one in TARGET_TABLES:
        print(f"[P1.1] Verifying {table} ...", flush=True)
        res = _run_child(table, one_to_one, "r1")
        res["silver_manifest_counts"] = silver_counts.get(table, {})
        expected_q = int(res["silver_manifest_counts"].get("quarantined", 0))
        observed_q = int(res["dq"]["quarantined_rows_computed"]) + int(res["perimeter"]["orphan_vs_full_base"])
        res["quarantine_manifest_match"] = (observed_q == expected_q)
        if not res["quarantine_manifest_match"]:
            raise RuntimeError(f"{table}: observed quarantine {observed_q} != silver manifest {expected_q}")
        tables_out[table] = res
        print(
            f"  rows={res['parity']['bronze_rows']:,}, dq_pass={res['dq']['passed']}, "
            f"parity_pass={res['parity']['parity_passed']}, rss={res['peak_rss_gb']}GB, uss={res['peak_uss_gb']}GB",
            flush=True,
        )

    # Reproducibility check (r2 on static_0 and person_1)
    repro = {}
    for tbl, o2o in (("static_0", True), ("person_1", False)):
        r2 = _run_child(tbl, o2o, "r2")
        repro[tbl] = {
            "dq_identical": r2["dq"] == tables_out[tbl]["dq"],
            "parity_identical": r2["parity"] == tables_out[tbl]["parity"],
        }

    report = {
        "scope": "P1.1_CANONICAL_SOURCE_VIEWS_AND_DQ_GATE",
        "b1_reused_tables": {
            t: {
                "silver_manifest_counts": b1["preflight"]["silver_source_rows"][t],
                "source_rows_identical": b1["source_rows_identical"][t],
            }
            for t in B1_REUSED_TABLES
        },
        "verified_tables": tables_out,
        "reproducibility_r1_vs_r2": repro,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Phase 2 — P1.1 Extended Source Parity & Source DQ Gate",
        "",
        f"Reuse B1: {', '.join(B1_REUSED_TABLES)}. Verified remaining used tables against `{RELEASE}` (Read-Only, non-TEST splits).",
        "",
        "| Table | Rows (non-TEST) | TRY_CAST errs | Quarantined | Dup extra | Orphan | DQ Pass | Exact Mismatches | Float32 Mismatches | Parity Pass | Peak RSS (GB) | Peak USS (GB) | Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- | --- | :---: | ---: | ---: | ---: |",
    ]
    for tbl, res in tables_out.items():
        dq, par = res["dq"], res["parity"]
        cast_sum = sum(dq["try_cast_errors"].values())
        lines.append(
            f"| `{tbl}` | {par['bronze_rows']:,} | {cast_sum} | {dq['quarantined_rows_computed']} | "
            f"{dq['duplicate_extra_rows']} | {dq['orphan_rows_in_source']} | {dq['passed']} | "
            f"{len(par['exact_mismatches'])} | {len(par['float32_mismatches'])} | {par['parity_passed']} | "
            f"{res['peak_rss_gb']} | {res['peak_uss_gb']} | {res['seconds']} |"
        )
    lines += [
        "",
        "## Reproducibility (2 runs)",
        "",
        *(f"- `{k}`: dq_identical={v['dq_identical']}, parity_identical={v['parity_identical']}" for k, v in repro.items()),
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Written {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
