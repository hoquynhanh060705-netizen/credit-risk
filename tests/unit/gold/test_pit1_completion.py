from pathlib import Path

import duckdb
import pytest

from credit_risk.gold import feature_contract as fc, feature_wave3 as w3, feature_wave4 as w4
from credit_risk.gold.pit1_completion import TECHNICAL, completed_contract, read_matrix_features
from credit_risk.silver.contracts import _CANONICAL_SCHEMAS


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    with duckdb.connect() as con:
        scaffold = tmp_path / "scaffold.parquet"
        con.execute(f"COPY (SELECT 1::BIGINT case_id, DATE '2020-02-10' date_decision) TO '{scaffold.as_posix()}'")

        def source(name, rows):
            schema = _CANONICAL_SCHEMAS[name]
            cols = ", ".join(f'"{c}" {t}' for c, t in schema.items())
            con.execute(f"CREATE TABLE {name} ({cols})")
            for row in rows:
                data = {"case_id": 1, "num_group1": 0, **row}
                con.execute(f"INSERT INTO {name} ({', '.join(data)}) VALUES ({', '.join('?' for _ in data)})",
                            list(data.values()))

        def load(table_name, **_):
            return con.table(table_name)

        monkeypatch.setattr(w3, "read_silver_for_gold", load)
        monkeypatch.setattr(w4, "read_silver_for_gold", load)
        yield con, source, scaffold, tmp_path / "features.parquet"


def test_d04_filters_unknown_dates_but_preserves_legacy_default(inputs):
    con, source, scaffold, out = inputs
    source("credit_bureau_b_1", [
        {"contractdate_551D": day, "amount_1115A": amount}
        for day, amount in [(None, 99), ("bad", 98), ("2020-02-10", 97), ("2020-02-09", 4)]
    ])
    args = (scaffold, "fixture", "TRAIN_FIT", None, out, con)
    counts = w3.build_d04_bureau_b_table(*args, strict_history=True)
    assert con.read_parquet(str(out)).select("cbb_record_count, cbb_active_credit_amount_max").fetchone() == (1, 4)
    assert (counts["contractdate_null"], counts["contractdate_invalid"]) == (1, 1)
    w3.build_d04_bureau_b_table(*args)
    assert con.read_parquet(str(out)).select("cbb_record_count, cbb_active_credit_amount_max").fetchone() == (2, 99)


def test_d05_counts_valid_rows_once_and_keeps_presence_across_late_closure(inputs):
    con, source, scaffold, out = inputs
    source("credit_bureau_a_1", [
        {"contractst_545M": "a-default-code", "dateofcredstart_181D": "2020-02-12"},
        {"dateofcredstart_739D": "2020-01-10", "credlmt_935A": 3, "dateofcredstart_181D": "2020-01-02",
         "dateofrealrepmt_138D": "2020-01-31", "credlmt_230A": 5},
        {"dateofcredstart_181D": "2020-01-02", "dateofrealrepmt_138D": "2020-02-10", "credlmt_230A": 999},
        {"dateofcredstart_181D": "2020-01-02", "credlmt_230A": 999},
        {"dateofcredstart_739D": "bad"},
    ])
    args = (scaffold, "fixture", "TRAIN_FIT", None, out, con)
    cols = "cba_record_count, cba_active_credit_limit_max, cba_closed_credit_limit_max"
    w3.build_d05_bureau_a_table(*args, strict_history=True)
    assert con.read_parquet(str(out)).select(cols).fetchone() == (3, 3, 5)
    con.execute("UPDATE credit_bureau_a_1 SET dateofrealrepmt_138D='2020-03-01' WHERE credlmt_230A=999")
    w3.build_d05_bureau_a_table(*args, strict_history=True)
    assert con.read_parquet(str(out)).select(cols).fetchone() == (3, 3, 5)


def test_d08_filters_open_date_and_keeps_no_history_values_missing(inputs):
    con, source, scaffold, out = inputs
    source("debitcard_1", [{"openingdate_857D": day, "last180dayaveragebalance_704A": value}
                           for day, value in [(None, 98), ("bad", 99), ("2020-02-10", 100), ("2020-01-01", 5)]])
    source("deposit_1", [{"openingdate_313D": None, "amount_416A": 999}])
    source("tax_registry_c_1", [])
    counts = w4.build_d08_cashflow_liquidity_table(scaffold, "fixture", "TRAIN_FIT", None, out, con, strict_history=True)
    assert con.read_parquet(str(out)).select(
        "debitcard_record_count, debitcard_avg_balance_180d_max, deposit_record_count, deposit_amount_sum"
    ).fetchone() == (1, 5, 0, None)
    assert (counts["debitcard_opening_null"], counts["debitcard_opening_invalid"]) == (1, 1)


def test_contract_preserves_all_unresolved_and_inherits_snapshot_caution():
    contract = {c.name: c for c in completed_contract(TECHNICAL)}
    assert len(contract) == 124
    assert set(contract) == set(fc.PHYSICAL_COLUMNS) - TECHNICAL.keys()
    assert fc.UNRESOLVED18 <= contract.keys()
    assert set(contract["debitcard_avg_balance_180d_max"].caution) <= set(contract["ratio_avg_balance_to_annuity"].caution)
    assert contract["ratio_avg_balance_to_annuity"].status is fc.PITStatus.UNVERIFIED
    assert len(fc.PHYSICAL_COLUMNS) == 126


def test_feature_reader_rejects_outside_split_before_reading():
    with pytest.raises(ValueError):
        read_matrix_features(Path("missing"), "FUTURE", ("requested_annuity",))
