"""Unit tests for Silver Data Quality Validation and Bit-Exact Verification (Milestone 3)."""

from pathlib import Path
import math
import duckdb
import pytest

from credit_risk.silver.contracts import (
    DQFlag,
    DQStatus,
    TableContract,
    get_table_contract,
)
from credit_risk.silver.validation import (
    ColumnAnomalySummary,
    ValidationResult,
    build_row_dq_expressions,
    collect_column_anomaly_summary,
    verify_gate_07_roundtrip,
)


def test_build_row_dq_expressions_base_table():
    """Verify DQ expressions constructed for base table."""
    contract = get_table_contract("base")
    flag_cases, anom_cols, anom_types = build_row_dq_expressions(contract)

    # Base table has required_keys = ('case_id',)
    assert any("case_id" in expr for expr in flag_cases)
    assert any("QUARANTINE_NULL_MANDATORY_KEY" in expr for expr in flag_cases)
    # Base table has date_decision
    assert any("WARN_UNPARSEABLE_DATE_STRING" in expr for expr in flag_cases)


def test_verify_gate_07_roundtrip_passes_on_identical_tables(duckdb_con: duckdb.DuckDBPyConnection):
    """S_GATE_07 passes when source and target are bit-exact."""
    contract = get_table_contract("base")
    con = duckdb_con

    con.execute("""
        CREATE TABLE _src AS
        SELECT 
            1001::BIGINT AS case_id,
            '2019-01-15'::VARCHAR AS date_decision,
            1::BIGINT AS MONTH,
            2::BIGINT AS WEEK_NUM,
            0::BIGINT AS target,
            'train_base.parquet'::VARCHAR AS _silver_source_shard,
            0::BIGINT AS _silver_file_row_number
        UNION ALL
        SELECT 
            1002::BIGINT AS case_id,
            '2019-01-16'::VARCHAR AS date_decision,
            1::BIGINT AS MONTH,
            2::BIGINT AS WEEK_NUM,
            1::BIGINT AS target,
            'train_base.parquet'::VARCHAR AS _silver_source_shard,
            1::BIGINT AS _silver_file_row_number
    """)

    con.execute("CREATE TABLE _tgt AS SELECT * FROM _src")

    passed, mismatches = verify_gate_07_roundtrip(con, "_src", "_tgt", contract)
    assert passed is True
    assert mismatches == 0


def test_verify_gate_07_roundtrip_detects_value_mutation(duckdb_con: duckdb.DuckDBPyConnection):
    """S_GATE_07 detects value mutation on non-float and float columns."""
    contract = get_table_contract("base")
    con = duckdb_con

    con.execute("""
        CREATE TABLE _src AS
        SELECT 
            1001::BIGINT AS case_id,
            '2019-01-15'::VARCHAR AS date_decision,
            1::BIGINT AS MONTH,
            2::BIGINT AS WEEK_NUM,
            0::BIGINT AS target,
            'train_base.parquet'::VARCHAR AS _silver_source_shard,
            0::BIGINT AS _silver_file_row_number
    """)

    # Target table has mutated date_decision
    con.execute("""
        CREATE TABLE _tgt AS
        SELECT 
            1001::BIGINT AS case_id,
            '2019-01-20'::VARCHAR AS date_decision,
            1::BIGINT AS MONTH,
            2::BIGINT AS WEEK_NUM,
            0::BIGINT AS target,
            'train_base.parquet'::VARCHAR AS _silver_source_shard,
            0::BIGINT AS _silver_file_row_number
    """)

    passed, mismatches = verify_gate_07_roundtrip(con, "_src", "_tgt", contract)
    assert passed is False
    assert mismatches == 1


def test_verify_gate_07_roundtrip_handles_ieee754_nan_and_inf(duckdb_con: duckdb.DuckDBPyConnection):
    """S_GATE_07 properly verifies bit-exact NaN, +Inf, -Inf, and NULLs on DOUBLE columns."""
    contract = get_table_contract("static_0")
    con = duckdb_con

    con.execute("""
        CREATE TABLE _src AS
        SELECT 
            1001::BIGINT AS case_id,
            'nan'::DOUBLE AS annuity_780A,
            'inf'::DOUBLE AS maininc_215A,
            '-inf'::DOUBLE AS maxannuity_4013879A,
            NULL::DOUBLE AS price_1097A,
            'train_static_0_0.parquet'::VARCHAR AS _silver_source_shard,
            0::BIGINT AS _silver_file_row_number
    """)

    con.execute("CREATE TABLE _tgt AS SELECT * FROM _src")

    passed, mismatches = verify_gate_07_roundtrip(con, "_src", "_tgt", contract)
    assert passed is True
    assert mismatches == 0

    # Mutate NaN to regular number 0.0 -> must be detected!
    con.execute("""
        CREATE TABLE _tgt_mutated AS
        SELECT 
            1001::BIGINT AS case_id,
            0.0::DOUBLE AS annuity_780A,
            'inf'::DOUBLE AS maininc_215A,
            '-inf'::DOUBLE AS maxannuity_4013879A,
            NULL::DOUBLE AS price_1097A,
            'train_static_0_0.parquet'::VARCHAR AS _silver_source_shard,
            0::BIGINT AS _silver_file_row_number
    """)

    passed_mut, mismatches_mut = verify_gate_07_roundtrip(con, "_src", "_tgt_mutated", contract)
    assert passed_mut is False
    assert mismatches_mut == 1


def test_collect_column_anomaly_summary(duckdb_con: duckdb.DuckDBPyConnection):
    """Verify anomaly statistics aggregation per column."""
    contract = get_table_contract("base")
    con = duckdb_con

    con.execute("""
        CREATE TABLE _source AS
        SELECT 
            1001::BIGINT AS case_id,
            '2019-01-15'::VARCHAR AS date_decision,
            1::BIGINT AS MONTH,
            2::BIGINT AS WEEK_NUM,
            0::BIGINT AS target
        UNION ALL
        SELECT 
            NULL::BIGINT AS case_id,
            'not-a-date'::VARCHAR AS date_decision,
            NULL::BIGINT AS MONTH,
            2::BIGINT AS WEEK_NUM,
            1::BIGINT AS target
    """)

    summaries = collect_column_anomaly_summary(con, "base", "_source", contract)
    assert len(summaries) == len(contract.schema)

    sum_map = {s.column_name: s for s in summaries}
    assert sum_map["case_id"].null_count == 1
    assert sum_map["case_id"].total_rows == 2
    assert sum_map["date_decision"].unparseable_date_count == 1
    assert sum_map["MONTH"].null_count == 1
    assert sum_map["WEEK_NUM"].null_count == 0


def test_is_date_column_regex():
    """Verify is_date_column catches _<digits>D and avoids false positives like 'candidate'."""
    from credit_risk.silver.validation import is_date_column
    # True positives: Home Credit date suffixes
    assert is_date_column("date_decision") is True
    assert is_date_column("birthdate_574D") is True
    assert is_date_column("firstclmdt_1122D") is True
    assert is_date_column("inittransdate_383D") is True
    assert is_date_column("creationdate_885D") is True
    assert is_date_column("custom_column_D") is True

    # True negatives: non-date columns, even with 'date' substring
    assert is_date_column("candidate_status_314M") is False
    assert is_date_column("mandate_amount_123A") is False
    assert is_date_column("actualdpd_943P") is False
    assert is_date_column("case_id") is False
    assert is_date_column("num_group1") is False

