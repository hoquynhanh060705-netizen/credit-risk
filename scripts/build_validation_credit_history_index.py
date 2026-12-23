"""Build the per-case PIT credit history index for the 226,794 VALIDATION cases (SPEC-WEB-UI-WAVE1-PA-A-V2, slice 1A).

    .venv\\Scripts\\python.exe scripts/build_validation_credit_history_index.py [--smoke N] [--partitions 4]

Read-only, VALIDATION only: the scaffold is y_validation_v2.parquet (case_id + date_decision; the target column is never read into the index).
The point-in-time rules are the audited ones, executed from their source instead of copied:
  - internal previous applications: sequence_e06_e07.query_pit_events (creationdate < T0, post-T0 status / debt masked);
  - bureau contracts: the E08 slot-level SQL (_D1_SQL, _NODES_SQL and _D2_SQL extended with latest-month aggregates), raw values (no log1p, no 20-node cap).
Fail-closed checks: per-case record counts equal the E08 run diagnostics (internal events, bureau slots), every non-null days_before_t0 > 0,
closed slots never repaid on/after T0, D2 months strictly before the T0 month, unique (case_id, source, num_group1).
Outputs (gitignored under data/processed/): validation_credit_history.parquet, validation_credit_history_cases.parquet (the full scaffold, so a case
without any record is a [start, start) range and not a 404), validation_credit_history_manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(REPO_ROOT / "scripts" / "experiments"))

import run_e06_e07_sequence as e67  # noqa: E402  (SILVER_RELEASE of the E06 / E08 runs)
from credit_risk.models import hetero_gnn_e08 as G  # noqa: E402
from credit_risk.models import sequence_e06_e07 as S  # noqa: E402
from credit_risk.silver.reader import read_silver_table  # noqa: E402

SPEC_ID = "SPEC-WEB-UI-WAVE1-PA-A-V2"
MATRIX_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
DIAG = REPO_ROOT / "models" / "challenger_v5" / "hetero_gnn" / "diagnostics_validation_e08_hetero_gnn.parquet"
OUT_DIR = REPO_ROOT / "data" / "processed" / "serving"
OUT = OUT_DIR / "validation_credit_history.parquet"
OUT_CASES = OUT_DIR / "validation_credit_history_cases.parquet"
OUT_MANIFEST = OUT_DIR / "validation_credit_history_manifest.json"
VALIDATION_ROWS = 226_794

# Latest PIT month of every active bureau slot, appended to the audited E08 D2 aggregate (same `r` rows, same act_ok filter).
# Ties inside one month keep the worst value ([m_act, value] key); NaN / inf payments are ignored like the E08 maxima.
_D2_ANCHOR = "FROM r WHERE act_ok OR cls_ok GROUP BY case_id, num_group1"
_D2_LATEST = (",\n  arg_max(a_dpd, [m_act::DOUBLE, a_dpd]) FILTER (WHERE act_ok AND isfinite(a_dpd)) AS act_d2_latest_dpd,"
              "\n  arg_max(a_ovd, [m_act::DOUBLE, a_ovd]) FILTER (WHERE act_ok AND isfinite(a_ovd)) AS act_d2_latest_ovd\n")
assert G._D2_SQL.count(_D2_ANCHOR) == 1, "E08 _D2_SQL changed: the latest-month extension no longer applies"
D2_SQL = G._D2_SQL.replace(_D2_ANCHOR, _D2_LATEST + _D2_ANCHOR)


def _nonneg_max(a: str, b: str) -> str:
    """GREATEST of two non-negative amounts that keeps NULL = 'not observed' (same rule as the E08 slot select)."""
    return f"CASE WHEN {a} IS NULL AND {b} IS NULL THEN NULL ELSE GREATEST(COALESCE({a}, 0.0), COALESCE({b}, 0.0), 0.0) END"


_BUREAU_SQL = f"""
SELECT n.case_id, CASE WHEN n.is_active = 1 THEN 'BUREAU_ACTIVE' ELSE 'BUREAU_CLOSED' END AS source, CAST(n.num_group1 AS INTEGER) AS num_group1,
       CAST(n.days_since_start AS INTEGER) AS days_before_t0, CAST(CASE WHEN n.d2_months > 0 THEN n.d2_min_m_ago END AS INTEGER) AS d2_min_months_ago,
       CAST(n.d2_months AS INTEGER) AS d2_months, CASE WHEN n.is_active = 1 THEN 'ACTIVE' ELSE 'CLOSED' END AS status,
       n.exposure AS credit_amount, n.instalment AS annuity, n.outstanding AS outstanding_debt,
       CASE WHEN n.is_active = 1 THEN {_nonneg_max('n.d1_overdue', 'd2.act_d2_latest_ovd')} END AS current_overdue_amount,
       CASE WHEN n.is_active = 1 THEN d2.act_d2_latest_dpd END AS current_dpd,
       n.d2_max_dpd AS historical_max_dpd, {_nonneg_max('n.d1_overdue', 'n.d2_max_ovd')} AS historical_max_overdue,
       n.d2_max_dpd_6m AS historical_max_dpd_6m,
       CASE WHEN n.is_active = 0 THEN FALSE
            WHEN COALESCE(n.d1_overdue, 0) > 0 OR COALESCE(d2.act_d2_latest_ovd, 0) > 0 OR COALESCE(d2.act_d2_latest_dpd, 0) > 0 THEN TRUE
            WHEN n.d1_overdue IS NULL AND d2.act_d2_latest_ovd IS NULL AND d2.act_d2_latest_dpd IS NULL THEN NULL
            ELSE FALSE END AS is_currently_overdue,
       CAST(COALESCE(CASE WHEN n.has_d1 THEN d1.d1_rows END, 0) AS INTEGER) AS d1_merged_rows, n.d2_months > 0 AS has_d2_obs,
       n.start_d AS start_date, n.end_d AS end_date, n.rep_d AS repayment_date, n.t0
FROM _e08_nodes n
LEFT JOIN _e08_d1 d1 ON d1.case_id = n.case_id AND d1.num_group1 = n.num_group1
LEFT JOIN _e08_d2 d2 ON d2.case_id = n.case_id AND d2.num_group1 = n.num_group1
"""

_INTERNAL_STATUS = [  # first match wins; flags come from the PIT event SQL
    ("status_declined", "DECLINED"), ("status_active_pit", "APPROVED_ACTIVE"), ("status_closed_pit", "APPROVED_CLOSED"),
    ("status_closure_unverified", "APPROVED_CLOSURE_UNVERIFIED"), ("status_tender", "TENDER"),
]

COLUMNS = ["case_id", "priority_rank", "priority_bucket", "source", "num_group1", "status", "days_before_t0", "d2_min_months_ago", "d2_months",
           "credit_amount", "annuity", "outstanding_debt", "current_overdue_amount", "current_dpd", "historical_max_dpd", "historical_max_overdue",
           "historical_max_dpd_6m", "is_currently_overdue", "d1_merged_rows", "has_d2_obs", "start_date", "end_date", "repayment_date"]


# Explicit on-disk types keep the serving copy small without losing information: money stays float64; day counts / DPD are whole numbers
# (checked below) so float32 / int16 hold them exactly; dates are calendar days.
SCHEMA = pa.schema([
    ("case_id", pa.int64()), ("priority_rank", pa.int16()), ("priority_bucket", pa.int8()), ("source", pa.string()), ("num_group1", pa.int16()),
    ("status", pa.string()), ("days_before_t0", pa.int16()), ("d2_min_months_ago", pa.int16()), ("d2_months", pa.int16()),
    ("credit_amount", pa.float64()), ("annuity", pa.float64()), ("outstanding_debt", pa.float64()), ("current_overdue_amount", pa.float64()),
    ("current_dpd", pa.float32()), ("historical_max_dpd", pa.float32()), ("historical_max_overdue", pa.float64()), ("historical_max_dpd_6m", pa.float32()),
    ("is_currently_overdue", pa.bool_()), ("d1_merged_rows", pa.int16()), ("has_d2_obs", pa.bool_()),
    ("start_date", pa.date32()), ("end_date", pa.date32()), ("repayment_date", pa.date32()),
])
assert SCHEMA.names == COLUMNS


def to_arrow(records: pd.DataFrame) -> pa.Table:
    """Cast to SCHEMA; fails closed if a narrowed column would lose a value (range or a fractional day count)."""
    for c in ("current_dpd", "historical_max_dpd", "historical_max_dpd_6m"):
        v = records[c].dropna()
        if len(v) and (not np.array_equal(v, np.round(v)) or v.abs().max() >= 2**24):
            fail(f"{c} is not a whole number below 2^24, float32 would change it")
    for c in ("priority_rank", "num_group1", "days_before_t0", "d2_min_months_ago", "d2_months", "d1_merged_rows"):
        if records[c].dropna().abs().max() > np.iinfo(np.int16).max:
            fail(f"{c} exceeds int16")
    table = pa.Table.from_pandas(records, preserve_index=False)
    return pa.table([table[n].cast(f.type) for n, f in zip(SCHEMA.names, SCHEMA)], schema=SCHEMA)


def fail(msg: str) -> None:
    raise SystemExit(f"CREDIT HISTORY BUILD FAIL-CLOSED: {msg}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def internal_records(ev: pd.DataFrame) -> pd.DataFrame:
    """One row per PIT previous application, raw units; current overdue only for an active loan with a valid debt observation."""
    status = np.select([ev[c] == 1.0 for c, _ in _INTERNAL_STATUS], [s for _, s in _INTERNAL_STATUS], default="OTHER")
    valid = ev["has_valid_debt_obs"] == 1.0
    active_obs = valid & (ev["status_active_pit"] == 1.0)
    dpd = ev["actualdpd_pit"].astype("float64")
    current = pd.array(np.where(active_obs, dpd > 0, False), dtype="boolean")
    current[~active_obs.to_numpy() | dpd.isna().to_numpy()] = pd.NA
    nat = pd.Series(pd.NaT, index=ev.index, dtype="datetime64[s]")
    return pd.DataFrame({
        "case_id": ev["case_id"].astype("int64"), "source": "INTERNAL_APPL", "num_group1": ev["num_group1"].astype("int32"),
        "days_before_t0": (ev["t0days"] - ev["cdays"]).astype("Int32"), "d2_min_months_ago": pd.array([pd.NA] * len(ev), dtype="Int32"),
        "d2_months": pd.array([0] * len(ev), dtype="Int32"), "status": status,
        "credit_amount": ev["credamount"].astype("float64"), "annuity": ev["annuity"].astype("float64"), "outstanding_debt": ev["currdebt_pit"].astype("float64"),
        "current_overdue_amount": np.nan, "current_dpd": dpd.where(active_obs), "historical_max_dpd": dpd.where(valid),
        "historical_max_overdue": np.nan, "historical_max_dpd_6m": np.nan, "is_currently_overdue": current,
        "d1_merged_rows": pd.array([1] * len(ev), dtype="Int32"), "has_d2_obs": False,
        "start_date": (pd.to_datetime(ev["cdays"], unit="D")).astype("datetime64[s]"), "end_date": nat, "repayment_date": nat,
    })


def priority(df: pd.DataFrame) -> pd.DataFrame:
    """Underwriting order inside a case: current overdue, other active, internal declined <= 365 d, past delinquency, the rest; then recency."""
    cur = df["is_currently_overdue"].fillna(False).astype(bool)
    active = (df["source"] == "BUREAU_ACTIVE") | ((df["source"] == "INTERNAL_APPL") & (df["status"] == "APPROVED_ACTIVE"))
    declined = (df["source"] == "INTERNAL_APPL") & (df["status"] == "DECLINED") & (df["days_before_t0"].fillna(10**9) <= 365)
    past = (df["historical_max_dpd"].fillna(0) > 0) | (df["historical_max_overdue"].fillna(0) > 0)
    df["priority_bucket"] = np.select([cur, active, declined, past], [0, 1, 2, 3], default=4).astype("int8")
    recency = (df["d2_min_months_ago"].astype("float64") * 30).fillna(df["days_before_t0"].astype("float64")).fillna(999_999)
    df = df.assign(_rec=recency, _amt=df["credit_amount"].fillna(-1.0))
    df = df.sort_values(["case_id", "priority_bucket", "_rec", "_amt", "source", "num_group1"], ascending=[True, True, True, False, True, True], kind="stable")
    df["priority_rank"] = (df.groupby("case_id").cumcount() + 1).astype("int32")
    return df.drop(columns=["_rec", "_amt"]).reset_index(drop=True)


def pit_violations(df: pd.DataFrame) -> dict[str, int]:
    t0 = df["case_id"].map(T0_BY_CASE)
    return {
        "days_before_t0_le_0": int((df["days_before_t0"].astype("float64") <= 0).sum()),
        "closed_repaid_on_or_after_t0": int(((df["source"] == "BUREAU_CLOSED") & (df["repayment_date"] >= t0)).sum()),
        "start_on_or_after_t0": int((df["start_date"] >= t0).sum()),
        "d2_min_months_ago_lt_1": int((df["d2_min_months_ago"].astype("float64") < 1).sum()),
        "duplicate_keys": int(df.duplicated(["case_id", "source", "num_group1"]).sum()),
    }


T0_BY_CASE: pd.Series = pd.Series(dtype="datetime64[s]")


def main() -> int:
    global T0_BY_CASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="only the first N scaffold cases, written to .tmp/ (still parity-checked)")
    ap.add_argument("--partitions", type=int, default=4, help="hash passes over credit_bureau_a_2 (memory vs. time)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    started = time.perf_counter()

    scaffold = pd.read_parquet(MATRIX_DIR / "y_validation_v2.parquet", columns=["case_id", "date_decision"])
    if len(scaffold) != VALIDATION_ROWS or not scaffold["case_id"].is_unique:
        fail(f"VALIDATION scaffold has {len(scaffold)} rows (expected {VALIDATION_ROWS}, unique case_id)")
    scaffold = scaffold.sort_values("case_id").reset_index(drop=True)
    if args.smoke:
        scaffold = scaffold.head(args.smoke)
    cases = scaffold.assign(date_decision=pd.to_datetime(scaffold["date_decision"]).dt.strftime("%Y-%m-%d"))
    T0_BY_CASE = pd.Series(pd.to_datetime(cases["date_decision"]).astype("datetime64[s]").to_numpy(), index=cases["case_id"].to_numpy())
    out_dir = OUT_DIR if not args.smoke else REPO_ROOT / ".tmp" / "credit_history_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    spill = REPO_ROOT / ".tmp" / "credit_history_index_spill"
    con = G.make_connection(spill)
    try:
        read_silver_table("applprev_1", release_id=e67.SILVER_RELEASE, con=con).create_view("applprev_src")
        read_silver_table("credit_bureau_a_1", release_id=e67.SILVER_RELEASE, con=con).create_view("cba1_src")
        read_silver_table("credit_bureau_a_2", release_id=e67.SILVER_RELEASE, con=con, value_mode="raw_exact").create_view("cba2_src")

        ev = S.query_pit_events(con, "applprev_src", cases)
        internal = internal_records(ev)
        print(f"[1/4] internal: {len(internal):,} PIT previous applications in {time.perf_counter() - started:.1f}s", flush=True)

        con.register("_ch_scaffold", cases)
        con.execute("CREATE OR REPLACE TEMP TABLE _ch_scaf AS SELECT case_id, CAST(date_decision AS DATE) AS t0 FROM _ch_scaffold")
        parts = []
        for k in range(args.partitions):
            con.execute("CREATE OR REPLACE TEMP TABLE s AS SELECT case_id, t0, YEAR(t0) * 12 + MONTH(t0) AS m0 FROM _ch_scaf WHERE MOD(case_id, ?) = ?",
                        [args.partitions, k])
            con.execute(D2_SQL.format(a2="cba2_src"))
            con.execute(G._D1_SQL.format(a1="cba1_src"))
            con.execute(G._NODES_SQL)
            parts.append(con.execute(_BUREAU_SQL).df())
            for t in ("_e08_d2", "_e08_d1", "_e08_nodes", "s"):
                con.execute(f"DROP TABLE IF EXISTS {t}")
            print(f"[2/4] bureau pass {k + 1}/{args.partitions}: {len(parts[-1]):,} slots ({time.perf_counter() - started:.1f}s)", flush=True)
        con.unregister("_ch_scaffold")
    finally:
        con.close()
        shutil.rmtree(spill, ignore_errors=True)

    bureau = pd.concat(parts, ignore_index=True).drop(columns=["t0"])
    for c in ("start_date", "end_date", "repayment_date"):
        bureau[c] = pd.to_datetime(bureau[c]).astype("datetime64[s]")
    for c in ("days_before_t0", "d2_min_months_ago", "d2_months", "d1_merged_rows"):
        bureau[c] = bureau[c].astype("Int32")
    bureau["is_currently_overdue"] = bureau["is_currently_overdue"].astype("boolean")
    records = priority(pd.concat([internal, bureau[internal.columns]], ignore_index=True))[COLUMNS]

    violations = pit_violations(records)
    if any(violations.values()):
        fail(f"PIT / key violations {violations}")
    per_case = records.groupby("case_id").size()
    counts = pd.Series(0, index=cases["case_id"].to_numpy()).add(per_case, fill_value=0).astype(int)
    if True:  # the run diagnostics cover every VALIDATION case, so the smoke subset is checked too
        diag = pd.read_parquet(DIAG, columns=["case_id", "e08_n_prev_raw_events", "e08_n_cba_pit_nodes"]).set_index("case_id").loc[cases["case_id"]]
        n_int = records[records["source"] == "INTERNAL_APPL"].groupby("case_id").size().reindex(diag.index, fill_value=0)
        n_cba = records[records["source"] != "INTERNAL_APPL"].groupby("case_id").size().reindex(diag.index, fill_value=0)
        bad_int, bad_cba = int((n_int != diag["e08_n_prev_raw_events"]).sum()), int((n_cba != diag["e08_n_cba_pit_nodes"]).sum())
        if bad_int or bad_cba:
            fail(f"parity vs the E08 run diagnostics: {bad_int} cases differ on internal events, {bad_cba} on bureau slots")
    print(f"[3/4] {len(records):,} records, PIT violations 0, parity vs run diagnostics exact", flush=True)

    out, out_cases, out_manifest = out_dir / OUT.name, out_dir / OUT_CASES.name, out_dir / OUT_MANIFEST.name
    pq.write_table(to_arrow(records), out, compression="zstd", row_group_size=100_000)
    cases.to_parquet(out_cases, index=False, compression="zstd")
    src = records["source"]
    manifest = {
        "spec_id": SPEC_ID, "split": "validation", "silver_release": e67.SILVER_RELEASE, "smoke": bool(args.smoke),
        "validation_cases": int(len(cases)), "cases_with_history": int((counts > 0).sum()), "empty_cases": int((counts == 0).sum()),
        "total_records": int(len(records)), "internal_records": int((src == "INTERNAL_APPL").sum()),
        "bureau_active_slots": int((src == "BUREAU_ACTIVE").sum()), "bureau_closed_slots": int((src == "BUREAU_CLOSED").sum()),
        "bureau_d1_merged_slots": int(((src != "INTERNAL_APPL") & (records["d1_merged_rows"].fillna(0) > 1)).sum()),
        "currently_overdue_records": int(records["is_currently_overdue"].fillna(False).sum()),
        "max_records_per_case": int(counts.max()), "p99_records_per_case": float(np.percentile(counts, 99)),
        "cases_over_30_records": int((counts > 30).sum()),
        "pit_violations": 0, "pit_checks": violations, "parity_vs_run_diagnostics": "exact",
        "files": {out.name: {"sha256": sha256(out), "bytes": out.stat().st_size}, out_cases.name: {"sha256": sha256(out_cases), "bytes": out_cases.stat().st_size}},
        "build_seconds": round(time.perf_counter() - started, 1),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[4/4] wrote {out.relative_to(REPO_ROOT).as_posix()} ({out.stat().st_size / 2**20:.1f} MiB) in {manifest['build_seconds']}s", flush=True)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
