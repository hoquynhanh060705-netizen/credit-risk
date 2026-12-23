"""G1.3: one-pass streaming PIT date audit of the 17 pinned Silver tables (read-only).

Usage (repo root):  .\\.venv\\Scripts\\python.exe scripts/audit_silver_pit_dates.py
Writes reports/audits/silver_pit_date_audit_20261118.{json,md}. Exit 1 only if peak working set >= 6 GB.
"""

from __future__ import annotations

import glob
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from credit_risk.gold import pit_scanner as ps  # noqa: E402

REPORT_STEM = REPO_ROOT / "reports" / "audits" / "silver_pit_date_audit_20261118"
RAM_GATE_BYTES = 6 * 1024**3


def main() -> int:
    lock_path = REPO_ROOT / "DATA_LOCK.json"
    if not lock_path.exists():
        print(f"ERROR: {lock_path} not found; track/restore DATA_LOCK.json before auditing.", file=sys.stderr)
        return 1
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    # The lock's manifest lives under <data_root>/06_metadata; the Silver payload under <data_root>/02_silver.
    manifest = (REPO_ROOT / lock["silver"]["manifest_path"]).resolve()
    data_root = next(p.parent for p in manifest.parents if p.name == "06_metadata")
    release_dir = data_root / "02_silver" / "home_credit_2024" / "releases" / lock["silver"]["release_id"]
    gold_dir = (REPO_ROOT / lock["gold"]["manifest_path"]).resolve().parent

    registry_counts = ps.verify_registry_completeness(release_dir)  # fail-closed on any new date column
    tables = ps._table_dirs(release_dir)
    base_files = tables["base"]
    split_map = release_dir / "diagnostics" / "pinned_case_split_map.parquet"

    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    spill = Path(tempfile.gettempdir()) / "duckdb_pit_audit_spill"
    spill.mkdir(exist_ok=True)
    con.execute(f"SET temp_directory='{spill.as_posix()}'")

    base_sql = ", ".join("'" + str(f.resolve()).replace("\\", "/") + "'" for f in base_files)
    con.execute(
        f"""CREATE TEMP TABLE _t0_map AS
            SELECT b.case_id, CAST(b.date_decision AS VARCHAR) AS date_decision, m.internal_subsplit
            FROM read_parquet([{base_sql}]) b
            JOIN read_parquet('{split_map.resolve().as_posix()}') m ON b.case_id = m.case_id"""
    )

    results, timings, peaks = [], {}, {}
    for name in sorted(tables):
        t0 = time.perf_counter()
        results.append(ps.scan_table_pit_dates_one_pass(con, name, tables[name]))
        timings[name] = round(time.perf_counter() - t0, 2)
        peaks[name] = ps.get_peak_working_set_bytes()
        print(f"[{name}] {timings[name]}s peak_wset={peaks[name] / 1024**3:.2f} GB", flush=True)

    raw_rows = {n: sum(pq.ParquetFile(f).metadata.num_rows for f in fs) for n, fs in tables.items()}
    classified = ps.classify_gold_features_pit(gold_dir / "feature_tables")
    class_summary = ps.summarize_classification(classified)
    peak = ps.get_peak_working_set_bytes()

    violations = {}
    for res in results:
        for sub in res["subsplits"].values():
            for col, rec in sub["date_columns"].items():
                if rec["pit_e_violations"]:
                    key = f"{res['table']}.{col}"
                    violations[key] = violations.get(key, 0) + rec["pit_e_violations"]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "silver_release_id": lock["silver"]["release_id"],
        "gold_release_id": lock["gold"]["active_serving_release_id"],
        "registry": {**registry_counts, "registered_date_columns": len(ps.DATE_SEMANTIC_REGISTRY),
                     "registered_year_month_pairs": len(ps.YEAR_MONTH_REGISTRY)},
        "memory": {"duckdb_memory_limit": "6GB", "threads": 4, "peak_working_set_bytes": peak,
                   "peak_working_set_gb": round(peak / 1024**3, 3), "gate_lt_6gb": peak < RAM_GATE_BYTES,
                   "peak_after_table_bytes": peaks},
        "seconds_per_table": timings,
        "raw_rows_per_table": raw_rows,
        "raw_rows_total": sum(raw_rows.values()),
        "expected_rows_total": lock["silver"]["total_rows"],
        "tables": results,
        "pit_e_violations_in_silver_raw": dict(sorted(violations.items(), key=lambda kv: -kv[1])),
        "gold_feature_classification_summary": class_summary,
        "gold_feature_count": len(classified),
        "gold_future_risk_or_unknown": sum(v for k, v in class_summary.items() if k in ("UNKNOWN", "FUTURE_RISK")),
        "gold_feature_classification": classified,
    }
    REPORT_STEM.parent.mkdir(parents=True, exist_ok=True)
    REPORT_STEM.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_STEM.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(f"peak_wset={peak / 1024**3:.2f} GB (gate < 6 GB: {'PASS' if peak < RAM_GATE_BYTES else 'FAIL'})")
    print(f"wrote {REPORT_STEM.relative_to(REPO_ROOT).as_posix()}.json and .md")
    return 0 if peak < RAM_GATE_BYTES else 1


def _sum(res: dict, col: str, key: str) -> int:
    return sum(s["date_columns"][col][key] for s in res["subsplits"].values())


def render_markdown(r: dict) -> str:
    L = [
        "# Silver PIT date audit (G1.3)", "",
        f"- Silver release: `{r['silver_release_id']}` | Gold release audited: `{r['gold_release_id']}`",
        f"- Generated: {r['generated_at_utc']}",
        f"- Rows scanned (raw, all tables): {r['raw_rows_total']:,} (DATA_LOCK expects {r['expected_rows_total']:,})",
        f"- Registry: {r['registry']['registered_date_columns']} `D` columns + "
        f"{r['registry']['registered_year_month_pairs']} year/month pairs, completeness vs Silver footers: PASS",
        f"- Peak working set: **{r['memory']['peak_working_set_gb']} GB** (gate < 6 GB: "
        f"{'PASS' if r['memory']['gate_lt_6gb'] else 'FAIL'}); DuckDB memory_limit=6GB, threads=4",
        "- Rule: PIT-E classes (EVENT_ACTIVITY / EVENT_TERMINATION / SUBJECT_BIRTH) must be `< T0`; counts below are "
        "over RAW Silver (before Gold filters), joined to the pinned split map (all internal subsplits).", "",
        "## Date columns (`D`)", "",
        "| Table | Column | Class | NULL | Unparseable | < T0 | == T0 | > T0 | PIT-E violations (>= T0) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for res in r["tables"]:
        for col in sorted(next(iter(res["subsplits"].values()))["date_columns"]) if res["subsplits"] else []:
            c = next(iter(res["subsplits"].values()))["date_columns"][col]
            L.append(
                f"| {res['table']} | {col} | {c['semantic_class']} | {_sum(res, col, 'null'):,} | "
                f"{_sum(res, col, 'unparseable'):,} | {_sum(res, col, 'lt_t0'):,} | {_sum(res, col, 'eq_t0'):,} | "
                f"{_sum(res, col, 'gt_t0'):,} | {_sum(res, col, 'pit_e_violations'):,} |"
            )
    L += ["", "## Year/month pairs (`T`): month containing T0 is excluded", "",
          "| Table | Pair (year\\|month) | NULL | before T0 month | not before T0 month |", "|---|---|---:|---:|---:|"]
    for res in r["tables"]:
        pairs = next(iter(res["subsplits"].values()))["year_month_pairs"] if res["subsplits"] else {}
        for p in pairs:
            tot = lambda k: sum(s["year_month_pairs"][p][k] for s in res["subsplits"].values())
            L.append(f"| {res['table']} | {p} | {tot('null'):,} | {tot('before_t0_month'):,} | {tot('not_before_t0_month'):,} |")
    L += ["", "## Gold feature PIT classification", "",
          f"- Features classified: {r['gold_feature_count']}; FUTURE_RISK/UNKNOWN: {r['gold_future_risk_or_unknown']}",
          "- Labels: " + ", ".join(f"{k}={v}" for k, v in sorted(r["gold_feature_classification_summary"].items())),
          "- Note: `FILTERED` groups (d01, d04, d05, d08) are filtered in the G1.3 builders; the pinned release "
          "`GREL_20261112_foundation_w4` predates those filters and must be rebuilt (not overwritten) to benefit.", "",
          "## Seconds / peak working set per table", "", "| Table | Raw rows | Seconds | Peak WS after (GB) |", "|---|---:|---:|---:|"]
    for t, s in r["seconds_per_table"].items():
        L.append(f"| {t} | {r['raw_rows_per_table'][t]:,} | {s} | {r['memory']['peak_after_table_bytes'][t] / 1024**3:.2f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
