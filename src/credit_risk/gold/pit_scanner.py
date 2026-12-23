"""Silver date-semantics registry, 1-pass PIT scanner and Gold feature PIT classification (G1.3).

Read-only tooling: nothing here writes to Silver or Gold. The registry classifies every Silver date column
(suffix ``D``) and every year/month pair (suffix ``T``) so a PIT filter is never applied blindly
(e.g. ``lastupdate_*D`` is a provider snapshot clock, not an event date: filtering on it would drop valid history).
"""

from __future__ import annotations

import ctypes
import re
import sys
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import duckdb
import pyarrow.parquet as pq


class DateSemanticClass(str, Enum):
    EVENT_ACTIVITY = "EVENT_ACTIVITY"  # something happened on this date: must be < T0
    EVENT_TERMINATION = "EVENT_TERMINATION"  # contract closed / repaid on this date: must be < T0
    PROVIDER_SNAPSHOT = "PROVIDER_SNAPSHOT"  # bureau refresh/response clock: PIT-A assumption, never a row filter
    CONTRACT_REFERENCE = "CONTRACT_REFERENCE"  # scheduled/maturity date known at origination: may be >= T0
    SUBJECT_BIRTH = "SUBJECT_BIRTH"  # date of birth: must be < T0
    NO_TIME_ANCHOR = "NO_TIME_ANCHOR"  # attribute date with no event clock (e.g. employed-from): PIT-A


# Classes where a value >= T0 is a PIT-E violation (future or same-day event).
PIT_E_STRICT_PAST = frozenset(
    {DateSemanticClass.EVENT_ACTIVITY, DateSemanticClass.EVENT_TERMINATION, DateSemanticClass.SUBJECT_BIRTH}
)

_EA, _ET, _PS, _CR, _SB, _NA = (
    DateSemanticClass.EVENT_ACTIVITY,
    DateSemanticClass.EVENT_TERMINATION,
    DateSemanticClass.PROVIDER_SNAPSHOT,
    DateSemanticClass.CONTRACT_REFERENCE,
    DateSemanticClass.SUBJECT_BIRTH,
    DateSemanticClass.NO_TIME_ANCHOR,
)

# (silver_table, column) -> semantic class. Covers all 57 `D` columns of the 17 Silver tables.
DATE_SEMANTIC_REGISTRY: dict[tuple[str, str], DateSemanticClass] = {
    **{("applprev_1", c): _EA for c in (
        "approvaldate_319D", "creationdate_885D", "dateactivated_425D", "dtlastpmt_581D", "dtlastpmtallstes_3545839D")},
    ("applprev_1", "employedfrom_700D"): _NA,
    ("applprev_1", "firstnonzeroinstldate_307D"): _CR,
    ("credit_bureau_a_1", "dateofcredstart_181D"): _EA,
    ("credit_bureau_a_1", "dateofcredstart_739D"): _EA,
    ("credit_bureau_a_1", "dateofcredend_289D"): _CR,
    ("credit_bureau_a_1", "dateofcredend_353D"): _ET,
    ("credit_bureau_a_1", "dateofrealrepmt_138D"): _ET,
    **{("credit_bureau_a_1", c): _EA for c in (
        "numberofoverdueinstlmaxdat_148D", "numberofoverdueinstlmaxdat_641D",
        "overdueamountmax2date_1002D", "overdueamountmax2date_1142D")},
    **{("credit_bureau_a_1", c): _PS for c in ("lastupdate_1112D", "lastupdate_388D", "refreshdate_3813885D")},
    ("credit_bureau_b_1", "contractdate_551D"): _EA,
    ("credit_bureau_b_1", "contractmaturitydate_151D"): _CR,
    ("credit_bureau_b_1", "lastupdate_260D"): _PS,
    ("credit_bureau_b_2", "pmts_date_1107D"): _EA,
    ("debitcard_1", "openingdate_857D"): _EA,
    ("deposit_1", "openingdate_313D"): _EA,
    ("deposit_1", "contractenddate_991D"): _CR,
    ("tax_registry_a_1", "recorddate_4527225D"): _EA,
    ("tax_registry_b_1", "deductiondate_4917603D"): _EA,
    ("tax_registry_c_1", "processingdate_168D"): _EA,
    ("person_1", "birth_259D"): _SB,
    ("person_1", "birthdate_87D"): _SB,
    ("person_1", "empl_employedfrom_271D"): _NA,
    ("person_2", "empls_employedfrom_796D"): _NA,
    **{("static_cb_0", c): _PS for c in (
        "assignmentdate_238D", "assignmentdate_4527235D", "assignmentdate_4955616D",
        "responsedate_1012D", "responsedate_4527233D", "responsedate_4917613D")},
    **{("static_cb_0", c): _SB for c in ("birthdate_574D", "dateofbirth_337D", "dateofbirth_342D")},
    **{("static_0", c): _EA for c in (
        "datefirstoffer_1144D", "datelastinstal40dpd_247D", "datelastunpaid_3546854D", "dtlastpmtallstes_4499206D",
        "firstclxcampaign_1125D", "lastactivateddate_801D", "lastapplicationdate_877D", "lastapprdate_640D",
        "lastdelinqdate_224D", "lastrejectdate_50D", "lastrepayingdate_696D", "maxdpdinstldate_3546855D")},
    **{("static_0", c): _CR for c in ("firstdatedue_489D", "payvacationpostpone_4187118D", "validfrom_1069D")},
}

# (silver_table, year_column, month_column): verified empirically (0 rows where exactly one of the pair is NULL).
YEAR_MONTH_REGISTRY: tuple[tuple[str, str, str], ...] = (
    ("credit_bureau_a_1", "dpdmaxdateyear_896T", "dpdmaxdatemonth_442T"),
    ("credit_bureau_a_1", "dpdmaxdateyear_596T", "dpdmaxdatemonth_89T"),
    ("credit_bureau_a_1", "overdueamountmaxdateyear_994T", "overdueamountmaxdatemonth_284T"),
    ("credit_bureau_a_1", "overdueamountmaxdateyear_2T", "overdueamountmaxdatemonth_365T"),
    ("credit_bureau_b_1", "dpdmaxdateyear_742T", "dpdmaxdatemonth_804T"),
    ("credit_bureau_b_1", "overdueamountmaxdateyear_432T", "overdueamountmaxdatemonth_494T"),
    ("credit_bureau_a_2", "pmts_year_1139T", "pmts_month_158T"),
    ("credit_bureau_a_2", "pmts_year_507T", "pmts_month_706T"),
)

# `T` columns that are year/month components (other `T` columns are categorical text).
_YM_NAME = re.compile(r"(year|month)", re.IGNORECASE)


def _table_dirs(silver_dir: Path | str) -> dict[str, list[Path]]:
    """Map table name -> parquet files across all committed batches of a Silver release directory."""
    out: dict[str, list[Path]] = {}
    for tdir in sorted(Path(silver_dir).glob("batches/*/tables/*")):
        files = sorted(tdir.glob("*.parquet"))
        if files:
            out.setdefault(tdir.name, []).extend(files)
    return out


def verify_registry_completeness(silver_dir: Path | str) -> dict[str, int]:
    """Fail closed (KeyError) if any Silver date column (`D`, or year/month `T`) is not in the registry.

    Reads Parquet footers only. Returns {"date_columns": n, "year_month_pairs": n} actually found in Silver.
    """
    registered_d = set(DATE_SEMANTIC_REGISTRY)
    registered_t = {(t, c) for t, y, m in YEAR_MONTH_REGISTRY for c in (y, m)}
    found_d: set[tuple[str, str]] = set()
    found_t: set[tuple[str, str]] = set()
    tables = _table_dirs(silver_dir)
    if not tables:
        raise FileNotFoundError(f"No Silver tables found under '{silver_dir}'")
    for table, files in tables.items():
        for name in pq.read_schema(files[0]).names:
            if name.endswith("D"):
                found_d.add((table, name))
            elif name.endswith("T") and _YM_NAME.search(name):
                found_t.add((table, name))
    unknown = sorted((found_d - registered_d) | (found_t - registered_t))
    if unknown:
        raise KeyError(f"Unregistered Silver date columns (fail-closed): {unknown}")
    return {"date_columns": len(found_d), "year_month_pairs": len(found_t) // 2}


def get_peak_working_set_bytes() -> int:
    """Peak working set of this process in bytes (Windows psapi via ctypes; no psutil)."""
    if sys.platform != "win32":
        import resource  # POSIX fallback: ru_maxrss is KiB on Linux

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    class _Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Counters), ctypes.c_ulong]
    counters = _Counters()
    counters.cb = ctypes.sizeof(_Counters)
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return int(counters.PeakWorkingSetSize)


def ym_before_t0_sql(year_col: str, month_col: str, t0_expr: str) -> str:
    """Strict-past month rule: the month containing T0 is excluded (`y*12+m < year(T0)*12+month(T0)`)."""
    return f'(c."{year_col}" * 12 + c."{month_col}" < year({t0_expr}) * 12 + month({t0_expr}))'


def scan_table_pit_dates_one_pass(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    parquet_files: list[Path],
    t0_map_view: str = "_t0_map",
) -> dict[str, Any]:
    """Scan one Silver table with exactly ONE SELECT, grouped by internal_subsplit.

    `t0_map_view` must expose (case_id, date_decision VARCHAR, internal_subsplit). Per `D` column it counts
    null / unparseable / <T0 / ==T0 / >T0; per year/month pair it counts rows before / not before T0's month.
    """
    d_cols = sorted(c for (t, c) in DATE_SEMANTIC_REGISTRY if t == table_name)
    pairs = [(y, m) for t, y, m in YEAR_MONTH_REGISTRY if t == table_name]
    t0 = "TRY_CAST(m.date_decision AS DATE)"
    exprs: list[str] = []
    for i, col in enumerate(d_cols):
        v = f'TRY_CAST(CAST(c."{col}" AS VARCHAR) AS DATE)'
        exprs += [
            f'COUNT(*) FILTER (WHERE c."{col}" IS NULL) AS d{i}_null',
            f'COUNT(*) FILTER (WHERE c."{col}" IS NOT NULL AND {v} IS NULL) AS d{i}_bad',
            f"COUNT(*) FILTER (WHERE {v} < {t0}) AS d{i}_lt",
            f"COUNT(*) FILTER (WHERE {v} = {t0}) AS d{i}_eq",
            f"COUNT(*) FILTER (WHERE {v} > {t0}) AS d{i}_gt",
        ]
    for i, (y, mo) in enumerate(pairs):
        ok = ym_before_t0_sql(y, mo, t0)
        exprs += [
            f'COUNT(*) FILTER (WHERE c."{y}" IS NULL OR c."{mo}" IS NULL) AS p{i}_null',
            f"COUNT(*) FILTER (WHERE {ok}) AS p{i}_before",
            f'COUNT(*) FILTER (WHERE c."{y}" IS NOT NULL AND c."{mo}" IS NOT NULL AND NOT {ok}) AS p{i}_not_before',
        ]
    files_sql = ", ".join("'" + str(f.resolve()).replace("\\", "/") + "'" for f in files_sorted(parquet_files))
    sql = (
        f"SELECT m.internal_subsplit, COUNT(*) AS total_rows{',' if exprs else ''} {', '.join(exprs)} "
        f"FROM read_parquet([{files_sql}]) c JOIN {t0_map_view} m ON c.case_id = m.case_id GROUP BY 1 ORDER BY 1"
    )
    cur = con.execute(sql)
    names = [d[0] for d in cur.description]
    result: dict[str, Any] = {"table": table_name, "subsplits": {}}
    for row in cur.fetchall():
        rec = dict(zip(names, row))
        sub: dict[str, Any] = {"total_rows": int(rec["total_rows"]), "date_columns": {}, "year_month_pairs": {}}
        for i, col in enumerate(d_cols):
            klass = DATE_SEMANTIC_REGISTRY[(table_name, col)]
            lt, eq, gt = (int(rec[f"d{i}_{k}"]) for k in ("lt", "eq", "gt"))
            sub["date_columns"][col] = {
                "semantic_class": klass.value,
                "null": int(rec[f"d{i}_null"]),
                "unparseable": int(rec[f"d{i}_bad"]),
                "lt_t0": lt,
                "eq_t0": eq,
                "gt_t0": gt,
                "pit_e_violations": (eq + gt) if klass in PIT_E_STRICT_PAST else 0,
            }
        for i, (y, mo) in enumerate(pairs):
            sub["year_month_pairs"][f"{y}|{mo}"] = {
                "null": int(rec[f"p{i}_null"]),
                "before_t0_month": int(rec[f"p{i}_before"]),
                "not_before_t0_month": int(rec[f"p{i}_not_before"]),
            }
        result["subsplits"][str(rec["internal_subsplit"])] = sub
    return result


def files_sorted(files: list[Path]) -> list[Path]:
    return sorted(files, key=lambda p: str(p))


# --- Gold feature PIT classification --------------------------------------------------------------------------
GOLD_PIT_LABELS = frozenset({"STATIC_T0", "FILTERED", "NO_TIME_ANCHOR"})

# group -> (Silver sources, PIT label). d09 is derived and inherits the weakest anchor of its inputs (d02).
GOLD_GROUP_PIT: dict[str, tuple[str, str]] = {
    "d01_applprev": ("applprev_1", "FILTERED"),  # creationdate_885D < T0
    "d02_bureau_summary": ("static_cb_0", "NO_TIME_ANCHOR"),  # bureau snapshot, PIT-A assumption
    "d03_profile": ("person_1+static_0", "STATIC_T0"),
    "d04_bureau_b": ("credit_bureau_b_1", "FILTERED"),  # contractdate_551D < T0
    "d05_bureau_a": ("credit_bureau_a_1", "FILTERED"),  # slot-level FILTER on start/repayment dates
    "d06_person": ("person_1", "STATIC_T0"),
    "d07_static_app": ("static_0", "STATIC_T0"),
    "d08_cashflow_liquidity": ("debitcard_1+deposit_1+tax_registry_c_1", "FILTERED"),
    "d09_financial_ratios": ("d02+d03+d05+d08", "NO_TIME_ANCHOR"),
}


def classify_gold_features_pit(feature_tables_dir: Path | str) -> dict[str, dict[str, str]]:
    """Label every feature column of a Gold release's feature tables (footers only).

    Returns {feature: {"group", "source", "pit_class"}}. Unmapped groups get "UNKNOWN" so callers can fail on them.
    """
    out: dict[str, dict[str, str]] = {}
    for gdir in sorted(Path(feature_tables_dir).iterdir()):
        files = sorted(gdir.glob("*.parquet"))
        if not gdir.is_dir() or not files:
            continue
        source, label = GOLD_GROUP_PIT.get(gdir.name, ("UNKNOWN", "UNKNOWN"))
        for name in pq.read_schema(files[0]).names:
            if name != "case_id":
                out[f"{gdir.name}.{name}"] = {"group": gdir.name, "source": source, "pit_class": label}
    return out


def summarize_classification(classified: Mapping[str, Mapping[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for rec in classified.values():
        counts[rec["pit_class"]] = counts.get(rec["pit_class"], 0) + 1
    return counts


# G1.4 name used by the materialization script (Gold W4 = the 9 feature groups / 134 predictors).
classify_gold_w4_features_pit = classify_gold_features_pit
