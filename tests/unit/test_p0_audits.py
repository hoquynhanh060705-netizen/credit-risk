"""Unit tests (synthetic fixtures only) for the P0 read-only audits."""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "audits"))
import audit_p0_feature_temporal_coverage as cov  # noqa: E402
import audit_p0_static_schema_evolution as sch  # noqa: E402

N12 = np.full(12, 1000)


def _con_with_allowed(ids=(1, 2)):
    con = duckdb.connect()
    con.register("allowed", pd.DataFrame({"case_id": list(ids), "month": "2019-01", "split": "FIT", "date_decision": "2019-01-03"}))
    return con


# ---- SAFE-01 guard: outside_count == 0
def test_guard_blocks_unscoped_view_with_outside_case():
    con = _con_with_allowed()
    con.execute("CREATE VIEW unscoped AS SELECT * FROM (VALUES (1), (2), (3)) t(case_id)")  # case 3 = VALIDATION/TEST
    with pytest.raises(AssertionError, match="outside"):
        sch.assert_no_outside(con, "unscoped")


def test_scoped_view_drops_outside_cases():
    with tempfile.TemporaryDirectory() as tmp_dir:
        f = Path(tmp_dir) / "silver.parquet"
        pd.DataFrame({"case_id": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0]}).to_parquet(f)
        con = _con_with_allowed()
        assert sch.make_scoped_view(con, "scoped", [str(f)]) == 0
        assert sorted(con.execute("SELECT case_id FROM scoped").fetchdf()["case_id"]) == [1, 2]
        con.close()  # release the file handle before the directory is removed (Windows)


def test_silver_is_only_read_through_make_scoped_view():
    """R29-01: no aggregate/scan of a physical Silver file may precede the semi-join + outside_count guard."""
    src = Path(sch.__file__).read_text(encoding="utf-8")
    body = src.split("def make_scoped_view", 1)[1].split("\ndef ", 1)[0]
    assert len(re.findall(r"(?<!pd\.)read_parquet\(", src)) == 1 and re.search(r"(?<!pd\.)read_parquet\(", body)
    assert "assert_no_outside(con, name, allowed)" in body and "sum(num_rows)" not in src and "raw_rows" not in src
    assert not re.search(r"count\(\*\)[^\n]*FROM\s+read_parquet", src, re.I)


# ---- informative coverage catches COALESCE(...,0)
def test_informative_coverage_flags_structural_zero():
    count = pd.Series([0.0, 0.0, 3.0, 0.0, 2.0])  # no NULL at all, like tax_record_count
    flag = pd.Series([False, False, True, False, True])
    assert count.notna().all()
    assert informative_list(count, flag) == [False, False, True, False, True]
    assert informative_list(count, None) == [True] * 5  # no has_* flag: a zero is not structural


def informative_list(values, flag):
    return cov.informative_mask(values, flag).tolist()


def test_legit_zero_with_flag_true_is_informative_and_null_is_not():
    v, f = pd.Series([0.0, np.nan, 5.0]), pd.Series([True, True, True])
    assert informative_list(v, f) == [True, False, True]


def test_flag_for_maps_tax_group():
    assert cov.flag_for("tax_record_count") == "has_tax_records" and cov.flag_for("applicant_age") is None


# ---- NULL vs OOV
def test_split_null_oov():
    raw = pd.Series(["A", None, "", "  ", "Z", "B"])
    is_null, is_oov = cov.split_null_oov(raw, {"A", "B"})
    assert is_null.tolist() == [False, True, True, True, False, False]
    assert is_oov.tolist() == [False, False, False, False, True, False]


# ---- CSI
def test_csi_duplicate_edges_collapse_and_null_bin_separate():
    rng = np.random.default_rng(0)
    fit = np.where(rng.random(5000) < 0.8, 0.0, rng.random(5000) * 10)
    edges = cov.bin_edges(fit)
    assert len(edges) < 9 and len(np.unique(edges)) == len(edges)
    other = np.concatenate([fit[:100], np.full(100, np.nan)])
    counts = cov.bin_counts(other, edges)
    assert counts[-1] == 100 and counts.sum() == 200  # NULL has its own (last) bin
    assert cov.csi_numeric(fit, fit.copy()) < 1e-9
    assert cov.csi_numeric(fit, np.full(1000, np.nan)) > cov.CSI_THRESHOLD  # all-NULL shift is drift; eps avoids div by 0
    assert np.isfinite(cov.csi_numeric(np.zeros(100), np.zeros(100)))  # fully degenerate FIT


def test_csi_categorical_oov_shift():
    fit = np.array([0] * 50 + [1] * 50)
    assert cov.csi_categorical(fit, fit, 2) < 1e-9
    assert cov.csi_categorical(fit, np.full(100, 3), 2) > cov.CSI_THRESHOLD  # everything OOV


# ---- monthly univariate AUC
def test_monthly_auc_and_trend():
    rng = np.random.default_rng(1)
    t = rng.random(2000) < 0.3
    df = pd.DataFrame({"sep": t + rng.random(2000) * 0.1, "rev": -(t + rng.random(2000) * 0.1), "noise": rng.random(2000), "sparse": np.nan})
    df.loc[:49, "sparse"] = rng.random(50)
    a = cov.monthly_auc(df, t)
    assert a["sep"] == pytest.approx(1.0) and a["rev"] == pytest.approx(0.0)
    assert abs(a["noise"] - 0.5) < 0.05 and np.isnan(a["sparse"])
    flip = cov.auc_trend([0.56] * 6 + [0.44] * 6)
    assert flip["sign_flip_flag"] and flip["concept_drift"]
    decay = cov.auc_trend(list(np.linspace(0.6, 0.5, 12)))
    assert decay["concept_drift"] and not decay["sign_flip_flag"]
    assert not cov.auc_trend([0.55] * 12)["concept_drift"]


# ---- coverage flags + priority classification
def _flags(series, null=None):
    return cov.coverage_flags(np.round(np.array(series) * N12).astype(int), N12, None if null is None else np.round(np.array(null) * N12).astype(int))


def test_time_extinct_like_tax_group():
    f = _flags([.47, .63, .66, .65, .64, .67, .65, .66, .025, 0, 0, 0])
    assert f["TIME_EXTINCT"] and not f["TIME_EMERGENT"] and not f["DEAD_ALL"]


def test_one_month_spike_is_not_extinct_and_emergent_step_detected():
    f = _flags([0, 0, .18, 0, .01, .77, .77, .78, .78, .8, .8, .8])  # cba_closed_*-like
    assert f["TIME_EMERGENT"] and not f["TIME_EXTINCT"]
    assert not any(_flags([.55, .82, .82, .83, .85, .9, .9, .92, .94, .94, .95, .95]).values())  # mild growth is stable


def test_dead_and_high_null():
    assert _flags([0] * 12)["DEAD_ALL"]
    assert _flags([.05] * 12, null=[.95] * 12)["HIGH_NULL"]


def test_priority_is_exclusive_and_ordered():
    allf = {k: True for k in cov.PRIORITY}
    assert cov.classify(allf) == "DEAD_ALL"
    for i, k in enumerate(cov.PRIORITY):
        assert cov.classify({p: True for p in cov.PRIORITY[i:]}) == k
    assert cov.classify({}) == "STABLE_2019"
    assert cov.classify({"CSI_DRIFT": True, "CONCEPT_DRIFT": True}) == "CONCEPT_DRIFT"


# ---- P0.2 helpers
def test_pair_candidates_need_same_suffix_and_complementarity():
    up, down = np.linspace(0, 1, 12), np.linspace(1, 0, 12)
    cands = sch.find_pair_candidates({"a_1L": up, "b_2L": down, "c_3A": down, "flat_4L": np.full(12, .5)},
                                     {"a_1L": "L", "b_2L": "L", "c_3A": "A", "flat_4L": "L"})
    assert [(a, b) for a, b, _ in cands] == [("a_1L", "b_2L")]  # A-suffix and flat columns are not paired
    assert sch.suffix_of("lastapprcommoditycat_1041M") == "M" and sch.suffix_of("case_id") is None


def test_pit_lookup_ignores_validation_subsplit():
    def cols(v):
        return {"d_1D": {"semantic_class": "EVENT_ACTIVITY", "null": 0, "unparseable": 0, "lt_t0": 5, "eq_t0": 1, "gt_t0": v, "pit_e_violations": v + 1}}
    pit = {"tables": [{"table": "t", "subsplits": {"TRAIN_FIT": {"date_columns": cols(0)}, "VALIDATION": {"date_columns": cols(99)}}}]}
    lk = sch.pit_lookup(pit)
    assert lk[("t", "d_1D")]["pit_e_violations"] == 1
    assert sch.pit_status("t", "d_1D", lk)[0] == "PIT_E_VIOLATIONS_PRESENT"
    assert sch.pit_status("t", "x", lk)[0].startswith("NO_DATE_ANCHOR")
