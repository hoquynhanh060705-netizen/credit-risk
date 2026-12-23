"""G1.3: PIT scanner registry + strict-past (< T0) boundary in the structural filter and Wave 3/4 builders.

Fast by design: builders read synthetic in-memory relations (Silver reader monkeypatched), no release is published.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.gold import feature_wave3, feature_wave4
from credit_risk.gold import pit_scanner
from credit_risk.gold.pit_filter import apply_structural_pit_filter
from credit_risk.silver.contracts import _CANONICAL_SCHEMAS

T0 = "2020-06-15"
PAST, SAME, FUTURE = "2020-01-01", T0, "2021-01-01"
REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def _scaffold(tmp_path: Path, case_ids: list[int]) -> Path:
    p = tmp_path / "scaffold.parquet"
    pq.write_table(
        pa.table({"case_id": case_ids, "date_decision": [T0] * len(case_ids), "internal_subsplit": ["TRAIN_FIT"] * len(case_ids)}),
        p,
    )
    return p


def _patch_silver(monkeypatch, module, con, tables: dict[str, dict]) -> None:
    """Make `read_silver_for_gold(table_name=...)` return synthetic rows (missing columns default to NULL)."""

    def fake(table_name, **_kw):
        rows = tables[table_name]
        n = len(rows["case_id"])
        return con.from_arrow(pa.table({k: pa.array(v) for k, v in rows.items() if len(v) == n}))

    monkeypatch.setattr(module, "read_silver_for_gold", fake)


def _fill(cols: tuple[str, ...], n: int, **given) -> dict[str, list]:
    out = {c: [None] * n for c in cols}
    out.update(given)
    return out


def _build(builder, tmp_path, con, scaf: Path) -> dict[int, dict]:
    out = tmp_path / "out.parquet"
    builder(scaf, "SREL_X", "TRAIN_FIT", None, out, con)
    return {r["case_id"]: r for r in pq.read_table(out).to_pylist()}


# 1 -------------------------------------------------------------------------------------------------------------
def test_registry_completeness(tmp_path: Path) -> None:
    canon_d = {(t, c) for t, cols in _CANONICAL_SCHEMAS.items() for c in cols if c.endswith("D")}
    # NOTE: contract text says 33 date columns; the real Silver schema has 57 `D` columns, all must be classified.
    assert set(pit_scanner.DATE_SEMANTIC_REGISTRY) == canon_d and len(canon_d) == 57
    assert {c for _, c in pit_scanner.DATE_SEMANTIC_REGISTRY} >= {"recorddate_4527225D"}
    assert len(pit_scanner.YEAR_MONTH_REGISTRY) == 8
    for t, y, m in pit_scanner.YEAR_MONTH_REGISTRY:
        assert y in _CANONICAL_SCHEMAS[t] and m in _CANONICAL_SCHEMAS[t]

    # fail-closed: an unregistered new date column in a Silver footer must raise
    tdir = tmp_path / "batches" / "B1" / "tables" / "applprev_1"
    tdir.mkdir(parents=True)
    pq.write_table(pa.table({"case_id": [1], "creationdate_885D": ["2020-01-01"], "brandnewdate_1D": ["2020-01-01"]}), tdir / "p.parquet")
    with pytest.raises(KeyError, match="brandnewdate_1D"):
        pit_scanner.verify_registry_completeness(tmp_path)


# 2 -------------------------------------------------------------------------------------------------------------
def test_ram_measurement_ctypes() -> None:
    assert pit_scanner.get_peak_working_set_bytes() > 0


# 3 -------------------------------------------------------------------------------------------------------------
def test_sameday_exclusion_pit_filter(tmp_path: Path, con) -> None:
    scaf = _scaffold(tmp_path, [1, 2, 3])
    child = con.from_arrow(pa.table({"case_id": [1, 2, 3], "creationdate_885D": [PAST, SAME, FUTURE]}))
    rel, audit = apply_structural_pit_filter(child, scaf, ["creationdate_885D"], con)
    assert [r[0] for r in rel.fetchall()] == [1]  # same-day (case 2) and future (case 3) are excluded
    assert audit.filtered_post_decision_rows == 2
    assert audit.retained_valid_pit_rows == 1
    assert audit.total_input_rows == audit.retained_valid_pit_rows + audit.filtered_post_decision_rows


# 4 -------------------------------------------------------------------------------------------------------------
CBA_COLS = (
    "credlmt_935A", "credlmt_230A", "totalamount_996A", "totalamount_6A", "totaloutstanddebtvalue_39A",
    "totaloutstanddebtvalue_668A", "totaldebtoverduevalue_178A", "totaldebtoverduevalue_718A",
    "monthlyinstlamount_332A", "monthlyinstlamount_674A", "contractst_545M", "contractst_964M",
    "purposeofcred_426M", "purposeofcred_874M", "dateofcredstart_739D", "dateofcredstart_181D", "dateofrealrepmt_138D",
)


def test_d05_slot_level_filter(tmp_path: Path, con, monkeypatch) -> None:
    # case 1, row A: ACTIVE slot starts in the future (violates PIT) but the CLOSED slot of the same row is valid.
    # case 1, row B: CLOSED slot repaid after T0 (violates PIT) but the ACTIVE slot is valid.
    # case 2: only violating slots -> contributes no record at all.
    data = _fill(CBA_COLS, 3, case_id=[1, 1, 2])
    data.update(
        credlmt_935A=[999.0, 300.0, 111.0],
        dateofcredstart_739D=[FUTURE, PAST, FUTURE],
        credlmt_230A=[500.0, 700.0, 222.0],
        dateofcredstart_181D=[PAST, PAST, PAST],
        dateofrealrepmt_138D=[PAST, FUTURE, FUTURE],
    )
    _patch_silver(monkeypatch, feature_wave3, con, {"credit_bureau_a_1": data})
    got = _build(feature_wave3.build_d05_bureau_a_table, tmp_path, con, _scaffold(tmp_path, [1, 2]))

    c1 = got[1]
    assert c1["cba_closed_credit_limit_max"] == 500.0  # valid closed slot survives although its row's active slot is future
    assert c1["cba_active_credit_limit_max"] == 300.0  # future active slot (999) dropped, valid active slot of row B kept
    assert c1["cba_record_count"] == 2
    assert c1["has_credit_bureau_a"] is True
    # settlement after T0 is excluded from the closed slot (700 not seen)
    assert c1["cba_closed_limit_observed_count"] == 1
    assert got[2]["cba_record_count"] == 0 and got[2]["has_credit_bureau_a"] is False
    assert got[2]["cba_active_credit_limit_max"] is None and got[2]["cba_closed_credit_limit_max"] is None


# 5 -------------------------------------------------------------------------------------------------------------
CBB_COLS = (
    "amount_1115A", "credlmt_1052A", "credlmt_228A", "debtvalue_227A", "debtpastduevalue_732A",
    "residualamount_3940956A", "residualamount_127A", "instlamount_892A", "installmentamount_644A",
    "totalamount_503A", "totalamount_881A", "overdueamountmax_950A", "credquantity_1099L", "credquantity_984L",
    "contractst_516M", "purposeofcred_722M", "contractdate_551D",
)


def test_d04_contractdate_filter(tmp_path: Path, con, monkeypatch) -> None:
    data = _fill(CBB_COLS, 4, case_id=[1, 1, 2, 3])
    data.update(amount_1115A=[10.0, 99.0, 50.0, 7.0], contractdate_551D=[PAST, SAME, FUTURE, None])
    _patch_silver(monkeypatch, feature_wave3, con, {"credit_bureau_b_1": data})
    got = _build(feature_wave3.build_d04_bureau_b_table, tmp_path, con, _scaffold(tmp_path, [1, 2, 3]))

    assert got[1]["cbb_record_count"] == 1 and got[1]["cbb_active_credit_amount_max"] == 10.0  # same-day 99 excluded
    assert got[2]["cbb_record_count"] == 0 and got[2]["has_credit_bureau_b"] is False  # future-only contract
    assert got[3]["cbb_record_count"] == 1  # NULL contract date = summary row, kept (PIT-A)


# 6 -------------------------------------------------------------------------------------------------------------
def test_d08_tax_processingdate_filter(tmp_path: Path, con, monkeypatch) -> None:
    tables = {
        "debitcard_1": _fill(
            ("last180dayaveragebalance_704A", "last30dayturnover_651A", "last180dayturnover_1134A", "openingdate_857D"),
            3, case_id=[1, 1, 2], openingdate_857D=[PAST, FUTURE, SAME],
        ),
        "deposit_1": _fill(("amount_416A", "openingdate_313D"), 2, case_id=[1, 2], openingdate_313D=[PAST, FUTURE]),
        "tax_registry_c_1": _fill(
            ("pmtamount_36A", "employername_160M", "processingdate_168D"),
            5, case_id=[1, 1, 1, 2, 3],
            pmtamount_36A=[100.0, 5000.0, 9000.0, 1.0, 2.0],
            processingdate_168D=[PAST, SAME, FUTURE, FUTURE, None],
            employername_160M=["a", "b", "c", "d", "e"],
        ),
    }
    _patch_silver(monkeypatch, feature_wave4, con, tables)
    out = tmp_path / "d08.parquet"
    feature_wave4.build_d08_cashflow_liquidity_table(_scaffold(tmp_path, [1, 2, 3]), "SREL_X", "TRAIN_FIT", None, out, con)
    tbl = pq.read_table(out)
    got = {r["case_id"]: r for r in tbl.to_pylist()}

    assert tbl.num_columns == 18  # schema unchanged: case_id + 17 D08 features
    assert got[1]["tax_record_count"] == 1 and got[1]["tax_employer_pmt_max"] == 100.0  # same-day + future tax rows dropped
    assert got[2]["has_tax_records"] is False  # future-only
    assert got[3]["has_tax_records"] is False  # NULL processing date has no event clock -> excluded
    assert got[1]["debitcard_record_count"] == 1 and got[2]["has_debitcard"] is False
    assert got[1]["deposit_record_count"] == 1 and got[2]["has_deposit"] is False


# 7 -------------------------------------------------------------------------------------------------------------
def test_gold_134_features_pit_classification() -> None:
    lock = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))
    release_dir = (REPO_ROOT / lock["gold"]["manifest_path"]).resolve().parent
    if not (release_dir / "feature_tables").is_dir():
        pytest.skip(f"Gold release not available locally: {release_dir}")
    classified = pit_scanner.classify_gold_features_pit(release_dir / "feature_tables")
    assert len(classified) == lock["gold"]["total_features"] == 134
    labels = {rec["pit_class"] for rec in classified.values()}
    assert labels <= pit_scanner.GOLD_PIT_LABELS
    assert not labels & {"UNKNOWN", "FUTURE_RISK"}
