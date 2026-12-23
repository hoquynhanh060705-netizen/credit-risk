"""P0.2 (PLAN-P0-READONLY-AUDIT-V2): Silver schema-evolution scan of static_0 / static_cb_0 + tax_a ∩ tax_c overlap.

READ-ONLY. Every Silver query runs on a view that INNER JOINs the case_id set of y_train_fit_v2 ∪ y_train_stop_v2
and is guarded by `assert outside_count == 0`. VALIDATION / QUARANTINED_INTERNAL_TEST rows are never in a result.
Usage (repo root):  .\\.venv\\Scripts\\python.exe scripts/audits/audit_p0_static_schema_evolution.py
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_spec = importlib.util.spec_from_file_location("p0_cov", Path(__file__).with_name("audit_p0_feature_temporal_coverage.py"))
_cov = importlib.util.module_from_spec(_spec)
sys.modules["p0_cov"] = _cov
_spec.loader.exec_module(_cov)
MONTHS, coverage_flags, classify, _clean = _cov.MONTHS, _cov.coverage_flags, _cov.classify, _cov._clean

TABLES = ["static_0", "static_cb_0", "tax_registry_a_1", "tax_registry_c_1"]
META_PREFIXES = ("_silver_", "_p0_")
SUFFIX_RE = re.compile(r"_\d+([ADLMPT])$")
# Pair criteria (Coder choices; the plan lists the 4 criteria, not the numbers).
PAIR_CORR_MAX, PAIR_MIN_RANGE, PAIR_COOCCUR_MAX, PAIR_OVERLAP_COV, PAIR_DIST_MAX = -0.7, 0.15, 0.02, 0.02, 0.25


# ----------------------------------------------------------------------------- pure logic (unit-tested)
def assert_no_outside(con: duckdb.DuckDBPyConnection, view: str, allowed: str = "allowed") -> int:
    """SAFE-01 guard: no row of `view` may carry a case_id outside the FIT ∪ STOP set."""
    outside_count = con.execute(f"SELECT count(*) FROM {view} WHERE case_id NOT IN (SELECT case_id FROM {allowed})").fetchone()[0]
    assert outside_count == 0, f"SAFE-01: {outside_count} rows of {view} are outside TRAIN_FIT ∪ TRAIN_STOP"
    return outside_count


def make_scoped_view(con: duckdb.DuckDBPyConnection, name: str, files: list[str], allowed: str = "allowed") -> int:
    """Hard semi-join view over Silver files + guard; returns outside_count (always 0 or the assert fires)."""
    flist = ", ".join("'" + f.replace("\\", "/") + "'" for f in files)
    con.execute(
        f"CREATE OR REPLACE VIEW {name} AS SELECT s.*, a.month AS _p0_month, a.split AS _p0_split, a.date_decision AS _p0_dd "
        f"FROM read_parquet([{flist}]) s INNER JOIN {allowed} a ON s.case_id = a.case_id"
    )
    return assert_no_outside(con, name, allowed)


def suffix_of(col: str) -> str | None:
    m = SUFFIX_RE.search(col)
    return m.group(1) if m else None


def find_pair_candidates(cov: dict[str, np.ndarray], suffixes: dict[str, str | None]) -> list[tuple[str, str, float]]:
    """Stage 1 on monthly non-null coverage only: same suffix, both columns vary over 2019, complementary (corr <= -0.7).
    Column IDs in names are never used to order versions in time."""
    out = []
    for suf in sorted({s for s in suffixes.values() if s}):
        cols = [c for c, s in suffixes.items() if s == suf and np.ptp(cov[c]) >= PAIR_MIN_RANGE]
        if len(cols) < 2:
            continue
        corr = np.corrcoef(np.vstack([cov[c] for c in cols]))
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if corr[i, j] <= PAIR_CORR_MAX:
                    out.append((cols[i], cols[j], float(corr[i, j])))
    return out


def pit_lookup(pit: dict) -> dict[tuple[str, str], dict]:
    """(table, column) -> G1.3 PIT counts over TRAIN_FIT + TRAIN_STOP only (other subsplits are never consulted)."""
    out = {}
    for t in pit["tables"]:
        for sub in ("TRAIN_FIT", "TRAIN_STOP"):
            for col, v in t["subsplits"].get(sub, {}).get("date_columns", {}).items():
                d = out.setdefault((t["table"], col), {"semantic_class": v["semantic_class"], "pit_e_violations": 0, "rows_lt_t0": 0, "rows_ge_t0": 0})
                d["pit_e_violations"] += v["pit_e_violations"]
                d["rows_lt_t0"] += v["lt_t0"]
                d["rows_ge_t0"] += v["eq_t0"] + v["gt_t0"]
    return out


def pit_status(table: str, col: str, lookup: dict) -> tuple[str, dict | None]:
    d = lookup.get((table, col))
    if d is None:
        return "NO_DATE_ANCHOR_NOT_ASSESSED_BY_G13", None
    return ("PIT_E_VIOLATIONS_PRESENT" if d["pit_e_violations"] > 0 else "DATE_COLUMN_NO_PIT_E_VIOLATION"), d


# ----------------------------------------------------------------------------- orchestration
def _q(c: str) -> str:
    return '"' + c.replace('"', '""') + '"'


def run(matrix_dir: Path, silver_batches: Path, table_batch: dict[str, str], pit: dict, mem: str = "4GB") -> dict:
    ys = []
    for s in ("fit", "stop"):  # SAFE-01: explicit allow-list, y_validation never touched
        p = matrix_dir / f"y_train_{s}_v2.parquet"
        assert "validation" not in p.name.lower() and "test" not in p.name.lower()
        y = pd.read_parquet(p, columns=["case_id", "date_decision"])
        y["split"], y["month"] = s.upper(), y["date_decision"].str[:7]
        ys.append(y)
    allowed = pd.concat(ys, ignore_index=True)
    assert allowed["case_id"].is_unique, "FIT and STOP case_id sets overlap"
    assert set(allowed["month"]) == set(MONTHS)

    con = duckdb.connect()
    con.execute(f"SET memory_limit='{mem}'")
    con.execute("SET threads=4")
    con.register("allowed", allowed)
    n_m = allowed.groupby("month").size().reindex(MONTHS).to_numpy()
    lookup = pit_lookup(pit)

    tables, cov_all = {}, {}
    for t in TABLES:
        files = sorted(str(f) for f in (silver_batches / table_batch[t] / "tables" / t).glob("*.parquet"))
        assert files and not any("quarantine" in f.lower() for f in files)
        outside = make_scoped_view(con, f"scoped_{t}", files)
        schema = con.execute(f"DESCRIBE scoped_{t}").fetchall()
        dtypes = {r[0]: r[1] for r in schema if r[0] != "case_id" and not r[0].startswith(META_PREFIXES)}
        cols = list(dtypes)
        sel = ", ".join(f"count({_q(c)}) AS c{i}" for i, c in enumerate(cols))
        res = con.execute(f"SELECT _p0_month, count(*) AS n, {sel} FROM scoped_{t} GROUP BY _p0_month").fetchdf().set_index("_p0_month").reindex(MONTHS).fillna(0)
        rows_scoped = int(res["n"].sum())
        cases_scoped = con.execute(f"SELECT count(DISTINCT case_id) FROM scoped_{t}").fetchone()[0]
        out_cols = []
        for i, c in enumerate(cols):
            nn = res[f"c{i}"].to_numpy().astype(int)
            base = np.maximum(res["n"].to_numpy().astype(int), 1)  # coverage over the rows present in the table
            cov_all[(t, c)] = nn / base
            flags = coverage_flags(nn, base, base - nn)
            status = classify({**flags, "HIGH_NULL": (nn.sum() / base.sum()) < 0.10 and not flags["DEAD_ALL"]})  # Silver: coverage < 10% == HIGH_NULL
            pstat, pd_ = pit_status(t, c, lookup)
            out_cols.append({"column": c, "dtype": dtypes[c], "suffix": suffix_of(c), "monthly_nonnull": nn.tolist(), "pooled_coverage": nn.sum() / base.sum(),
                             "coverage_status_2019": "STABLE_2019_COVERAGE" if status == "STABLE_2019" else status, "pit_status_g13": pstat, "pit_g13_counts": pd_,
                             "safe_2019_candidate": status == "STABLE_2019" and pstat != "PIT_E_VIOLATIONS_PRESENT"})
        tables[t] = {"files": [Path(f).name for f in files], "scoped_rows": rows_scoped, "scoped_distinct_cases": int(cases_scoped),
                     "outside_count": int(outside),
                     "dynamic_column_count": len(cols), "rows_per_month": res["n"].astype(int).tolist(), "columns": out_cols}

    # ---- schema-versioning pair candidates (static tables only)
    pairs = []
    for t in ("static_0", "static_cb_0"):
        rows_m = np.maximum(np.array(tables[t]["rows_per_month"]), 1)
        tot = {c["column"]: sum(c["monthly_nonnull"]) for c in tables[t]["columns"]}
        cov = {c["column"]: np.array(c["monthly_nonnull"]) / rows_m for c in tables[t]["columns"]}
        dt = {c["column"]: c["dtype"] for c in tables[t]["columns"]}
        sf = {c: suffix_of(c) for c in cov}
        cands = find_pair_candidates(cov, sf)
        if not cands:
            continue
        agg = []
        for i, (a, b, _) in enumerate(cands):
            overlap = [m for m, ca, cb in zip(MONTHS, cov[a], cov[b]) if ca >= PAIR_OVERLAP_COV and cb >= PAIR_OVERLAP_COV]
            numeric = all(re.match(r"(DOUBLE|BIGINT|INTEGER|FLOAT|HUGEINT)", dt[x]) for x in (a, b))
            inlist = ", ".join(f"'{m}'" for m in overlap) or "''"
            agg.append(f"count(*) FILTER (WHERE {_q(a)} IS NOT NULL AND {_q(b)} IS NOT NULL) AS both{i}")
            if numeric and overlap:
                for tag, col in (("a", a), ("b", b)):
                    agg.append(f"quantile_cont({_q(col)}, [0.1, 0.5, 0.9]) FILTER (WHERE _p0_month IN ({inlist})) AS q{tag}{i}")
        r = con.execute(f"SELECT {', '.join(agg)} FROM scoped_{t}").fetchdf().iloc[0]
        for i, (a, b, corr) in enumerate(cands):
            na, nb = tot[a], tot[b]
            cooc = float(r[f"both{i}"]) / max(min(na, nb), 1)
            overlap = [m for m, ca, cb in zip(MONTHS, cov[a], cov[b]) if ca >= PAIR_OVERLAP_COV and cb >= PAIR_OVERLAP_COV]
            qa, qb = r.get(f"qa{i}"), r.get(f"qb{i}")
            if qa is not None and qb is not None and not (isinstance(qa, float) and np.isnan(qa)):
                qa, qb = np.array(qa, dtype=float), np.array(qb, dtype=float)
                spread = max(float(max(qa[2], qb[2]) - min(qa[0], qb[0])), 1e-9)
                dist = float(np.max(np.abs(qa - qb)) / spread)
                dist_ok = dist <= PAIR_DIST_MAX
            else:
                dist, dist_ok = None, None
            crit = {"a_complementary_monthly_coverage": True, "b_cooccurrence_rate": cooc, "b_ok": cooc <= PAIR_COOCCUR_MAX,
                    "c_same_suffix": True, "d_overlap_months": overlap, "d_quantile_distance": dist, "d_ok": dist_ok}
            suf = suffix_of(a)
            pairs.append({"table": t, "col_a": a, "col_b": b, "suffix": suf, "coverage_corr": corr, "criteria": crit,
                          "verdict": "VERSION_PAIR_CANDIDATE" if crit["b_ok"] and dist_ok else "PARTIAL_" + ("DISTRIBUTION_UNTESTABLE" if crit["b_ok"] and dist_ok is None else "CRITERIA_FAILED"),
                          "warnings": (["M suffix: masked categorical code, value mapping between versions unverified"] if suf == "M" else []) +
                                      (["time order NOT inferred from column IDs"])})

    # ---- tax_a ∩ tax_c overlap
    tax = con.execute("""
        WITH a AS (SELECT case_id, count(*) n_a, avg(amount_4527230A) m_a FROM scoped_tax_registry_a_1 GROUP BY case_id),
             c AS (SELECT case_id, count(*) n_c, avg(pmtamount_36A) m_c FROM scoped_tax_registry_c_1 GROUP BY case_id)
        SELECT al.month, count(*) cases, count(a.case_id) with_a, count(c.case_id) with_c,
               count(*) FILTER (WHERE a.case_id IS NOT NULL AND c.case_id IS NOT NULL) both_ac,
               count(*) FILTER (WHERE a.case_id IS NOT NULL OR c.case_id IS NOT NULL) either_ac,
               count(*) FILTER (WHERE a.case_id IS NOT NULL AND c.case_id IS NOT NULL AND abs(a.m_a - c.m_c) <= 1e-6 * greatest(1, abs(a.m_a))) same_avg_amount,
               median(c.m_c / nullif(a.m_a, 0)) FILTER (WHERE a.case_id IS NOT NULL AND c.case_id IS NOT NULL) median_ratio_c_over_a,
               corr(a.m_a, c.m_c) corr_avg_amount, median(a.n_a) FILTER (WHERE c.case_id IS NOT NULL) median_n_a_in_both, median(c.n_c) FILTER (WHERE a.case_id IS NOT NULL) median_n_c_in_both
        FROM allowed al LEFT JOIN a ON a.case_id = al.case_id LEFT JOIN c ON c.case_id = al.case_id
        GROUP BY al.month ORDER BY al.month""").fetchdf()
    lag = {}
    for tag, view, dcol in (("tax_a_recorddate", "scoped_tax_registry_a_1", "recorddate_4527225D"), ("tax_c_processingdate", "scoped_tax_registry_c_1", "processingdate_168D")):
        lag[tag] = con.execute(f"""
            SELECT _p0_month AS month, count(*) AS records, quantile_cont(lag, [0.05, 0.25, 0.5, 0.75, 0.95]) q,
                   avg((lag = 14)::INT) share_lag_eq_14, avg((lag < 0)::INT) share_lag_lt_0
            FROM (SELECT _p0_month, date_diff('day', CAST(_p0_dd AS DATE), CAST({_q(dcol)} AS DATE)) lag FROM {view} WHERE _p0_month IN ('2019-09','2019-10'))
            GROUP BY _p0_month ORDER BY _p0_month""").fetchdf().to_dict("records")

    # ---- summary / safe candidates
    summary = {}
    for t in ("static_0", "static_cb_0"):
        cs = tables[t]["columns"]
        summary[t] = {"dynamic_columns": len(cs),
                      "by_coverage_status": {k: sum(c["coverage_status_2019"] == k for c in cs) for k in sorted({c["coverage_status_2019"] for c in cs})},
                      "by_pit_status_g13": {k: sum(c["pit_status_g13"] == k for c in cs) for k in sorted({c["pit_status_g13"] for c in cs})},
                      "safe_2019_candidates": sum(c["safe_2019_candidate"] for c in cs)}
    return _clean({
        "task": "TASK-P0-READONLY-AUDIT-20261121 / P0.2", "plan": "PLAN-P0-READONLY-AUDIT-V2",
        "scope": "2019 only: Silver rows semi-joined to y_train_fit_v2 ∪ y_train_stop_v2 (outside_count == 0 asserted per table). "
                 "'safe_2019_candidate' = coverage-stable in 2019 and no G1.3 PIT-E violation; it is NOT PIT certification (AGENTS.md: a data run does not prove PIT safety).",
        "allowed_cases": {"fit": int((allowed.split == "FIT").sum()), "stop": int((allowed.split == "STOP").sum())},
        "months": MONTHS, "cases_per_month": n_m.tolist(),
        "pair_criteria": {"corr_max": PAIR_CORR_MAX, "min_coverage_range": PAIR_MIN_RANGE, "cooccurrence_max": PAIR_COOCCUR_MAX,
                          "overlap_month_min_coverage": PAIR_OVERLAP_COV, "quantile_distance_max": PAIR_DIST_MAX},
        "summary": summary, "tables": {t: {k: v for k, v in d.items()} for t, d in tables.items()}, "version_pairs": pairs,
        "tax_a_c_overlap": {"by_month": tax.to_dict("records"), "record_lag_days_vs_date_decision_2019_09_10": lag},
    })


def render_md(r: dict) -> str:
    L = ["# P0.2 — Tiến hóa schema Silver `static_0` / `static_cb_0` & chồng lấn `tax_a ∩ tax_c`", "",
         f"> **Phạm vi: chỉ 2019** — mọi truy vấn Silver là `INNER JOIN` với {r['allowed_cases']['fit']:,} (FIT) + {r['allowed_cases']['stop']:,} (STOP) case_id; `outside_count == 0` được assert cho từng bảng. {r['scope']}", "",
         "## Bảng nguồn (mọi phép đếm chỉ chạy trên view đã semi-join FIT ∪ STOP; không có phép đếm nào trên file vật lý)", "", "| Bảng | Dòng sau semi-join | Case phân biệt | outside_count | Số cột động |", "| --- | ---: | ---: | ---: | ---: |"]
    for t, d in r["tables"].items():
        L.append(f"| `{t}` | {d['scoped_rows']:,} | {d['scoped_distinct_cases']:,} | {d['outside_count']} | {d['dynamic_column_count']} |")
    L += ["", "## Ứng viên an toàn 2019 (kèm PIT G1.3)", ""]
    for t, s in r["summary"].items():
        L += [f"**`{t}`**: {s['dynamic_columns']} cột; ứng viên an toàn 2019 (coverage ổn định, không vi phạm PIT-E): **{s['safe_2019_candidates']}**", "",
              "- coverage: " + ", ".join(f"{k}={v}" for k, v in s["by_coverage_status"].items()),
              "- PIT G1.3: " + ", ".join(f"{k}={v}" for k, v in s["by_pit_status_g13"].items()), ""]
    L += [f"## Cặp cột đổi phiên bản (ứng viên, {len(r['version_pairs'])})", ""]
    if r["version_pairs"]:
        L += ["| Bảng | Cột A | Cột B | hậu tố | corr phủ | co-occur | khoảng cách phân vị | tháng chồng lấn | kết luận | cảnh báo |", "| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |"]
        for p in r["version_pairs"]:
            c = p["criteria"]
            L.append(f"| `{p['table']}` | `{p['col_a']}` | `{p['col_b']}` | {p['suffix']} | {p['coverage_corr']:.2f} | {c['b_cooccurrence_rate']:.4f} | {c['d_quantile_distance'] if c['d_quantile_distance'] is not None else '—'} | {','.join(m[5:] for m in c['d_overlap_months']) or '—'} | {p['verdict']} | {'; '.join(p['warnings'])} |")
    else:
        L.append("Không có cặp nào thỏa đồng thời tiêu chí (a) bù trừ độ phủ theo tháng + (c) cùng hậu tố.")
    L += ["", "## Chồng lấn `tax_a ∩ tax_c` theo tháng", "", "| Tháng | Case | có A | có C | A∩C | A∪C | avg amount trùng | median C/A | corr |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for x in r["tax_a_c_overlap"]["by_month"]:
        g = lambda k: "—" if x[k] is None else f"{x[k]:.3f}"  # noqa: E731
        L.append(f"| {x['month']} | {x['cases']:,} | {x['with_a']:,} | {x['with_c']:,} | {x['both_ac']:,} | {x['either_ac']:,} | {x['same_avg_amount']:,} | {g('median_ratio_c_over_a')} | {g('corr_avg_amount')} |")
    L += ["", "Độ trễ `recorddate`/`processingdate` − `date_decision` (ngày) tại 2019-09/10 (q05, q25, q50, q75, q95):", ""]
    for tag, rows in r["tax_a_c_overlap"]["record_lag_days_vs_date_decision_2019_09_10"].items():
        for x in rows:
            L.append(f"- `{tag}` {x['month']}: {x['records']:,} bản ghi, q={x['q']}, lag==14: {x['share_lag_eq_14']:.3f}, lag<0: {x['share_lag_lt_0']:.3f}")
    return "\n".join(L) + "\n"


def main() -> int:
    from credit_risk.gold.pit_scanner import get_peak_working_set_bytes

    t0 = time.time()
    lock = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))
    gold_dir = (REPO_ROOT / lock["gold_rev1"]["manifest_path"]).resolve().parent
    data_root = gold_dir.parents[3]
    pit = json.loads((REPO_ROOT / "reports" / "audits" / "silver_pit_date_audit_20261118.json").read_text(encoding="utf-8"))
    rel = data_root / "02_silver" / "home_credit_2024" / "releases" / pit["silver_release_id"]
    tb = json.loads((rel / "release_manifest.json").read_text(encoding="utf-8"))["table_to_batch_map"]
    report = run(data_root / "03_gold" / "model_matrices" / "v5_rev1", rel / "batches", tb, pit)
    report["runtime_seconds"] = round(time.time() - t0, 1)
    report["peak_working_set_gb"] = round(get_peak_working_set_bytes() / 1024**3, 3)
    report["silver_release_id"], report["pit_audit_file"] = pit["silver_release_id"], "reports/audits/silver_pit_date_audit_20261118.json"
    out = REPO_ROOT / "reports" / "audits"
    (out / "p0_static_schema_evolution.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "p0_static_schema_evolution.md").write_text(render_md(report), encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "pairs": len(report["version_pairs"]), "outside_count": {t: d["outside_count"] for t, d in report["tables"].items()},
                      "runtime_seconds": report["runtime_seconds"], "peak_working_set_gb": report["peak_working_set_gb"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
