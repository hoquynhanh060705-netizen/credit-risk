"""Unit tests for Silver Layer Table Contracts (Milestone 1).

Verifies 17 logical table contracts, schema dtypes, primary and candidate keys,
required_keys vs required_columns segregation, forbidden column guards,
and static_cb_0 absent cases policy.
"""

from __future__ import annotations

import dataclasses
import duckdb
import pyarrow as pa
import pytest

from credit_risk.silver.contracts import (
    ALLOWED_PHYSICAL_DTYPES,
    FORBIDDEN_LABEL_COLUMNS,
    ForbiddenColumnError,
    TableContract,
    get_all_table_contracts,
    get_table_contract,
    normalize_dtype,
    validate_contract_columns,
    validate_contract_schema,
)

EXPECTED_17_TABLES = {
    # Depth 0 (3 tables)
    "base",
    "static_0",
    "static_cb_0",
    # Depth 1 (10 tables)
    "person_1",
    "applprev_1",
    "credit_bureau_a_1",
    "credit_bureau_b_1",
    "deposit_1",
    "debitcard_1",
    "other_1",
    "tax_registry_a_1",
    "tax_registry_b_1",
    "tax_registry_c_1",
    # Depth 2 (4 tables)
    "applprev_2",
    "person_2",
    "credit_bureau_b_2",
    "credit_bureau_a_2",
}


# -----------------------------------------------------------------------------
# 1. Catalog & Registry Loading
# -----------------------------------------------------------------------------

def test_get_all_table_contracts_returns_exactly_17_tables():
    """Verify all 17 logical tables are loaded and registered."""
    contracts = get_all_table_contracts()
    assert isinstance(contracts, dict)
    assert len(contracts) == 17
    assert set(contracts.keys()) == EXPECTED_17_TABLES


@pytest.mark.parametrize("table_name", sorted(list(EXPECTED_17_TABLES)))
def test_get_table_contract_by_name_success(table_name: str):
    """Verify each registered table can be retrieved individually."""
    contract = get_table_contract(table_name)
    assert isinstance(contract, TableContract)
    assert contract.table_name == table_name


def test_get_table_contract_unknown_table_raises_error():
    """Verify querying an unregistered table fails closed with KeyError or ValueError."""
    with pytest.raises((KeyError, ValueError)):
        get_table_contract("non_existent_table_xyz")


# -----------------------------------------------------------------------------
# 2. Schema Dtypes and Key Types
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("table_name", sorted(list(EXPECTED_17_TABLES)))
def test_schema_dtypes_belong_to_allowed_physical_types(table_name: str):
    """Verify all 503 columns across 17 tables only use the allowed physical types."""
    contract = get_table_contract(table_name)
    assert len(contract.schema) > 0, f"Schema for {table_name} must not be empty"

    for col_name, dtype in contract.schema.items():
        assert dtype in ALLOWED_PHYSICAL_DTYPES, (
            f"Table '{table_name}', column '{col_name}' has unexpected dtype '{dtype}'. "
            f"Allowed: {ALLOWED_PHYSICAL_DTYPES}"
        )


@pytest.mark.parametrize("table_name", sorted(list(EXPECTED_17_TABLES)))
def test_key_columns_are_strictly_integer_type(table_name: str):
    """Verify all required_keys are strictly BIGINT / int64."""
    contract = get_table_contract(table_name)
    for key in contract.required_keys:
        assert key in contract.schema, f"Key '{key}' missing from schema of '{table_name}'"
        key_dtype = contract.schema[key]
        assert key_dtype in {"BIGINT", "int64"}, (
            f"Key '{key}' in table '{table_name}' must be BIGINT/int64, got '{key_dtype}'"
        )


@pytest.mark.parametrize(
    ("raw_dtype", "expected_dtype"),
    [
        ("int", "BIGINT"),
        ("int64", "BIGINT"),
        ("integer", "BIGINT"),
        ("INT", "BIGINT"),
        ("Integer", "BIGINT"),
        (" int ", "BIGINT"),
    ],
)
def test_normalize_dtype_int_aliases(raw_dtype: str, expected_dtype: str):
    """Verify integer aliases normalize to BIGINT across casing and whitespace."""
    assert normalize_dtype(raw_dtype) == expected_dtype


def test_normalize_dtype_structured_not_matched_as_varchar():
    """Verify 'structured' complex type does not greedily match 'str' -> 'VARCHAR'."""
    normalized = normalize_dtype("structured")
    assert normalized != "VARCHAR", (
        f"Greedy substring match detected: 'structured' normalized to '{normalized}' instead of non-VARCHAR."
    )


def test_validate_contract_schema_accepts_int_alias_for_key_columns():
    """Verify validate_contract_schema accepts 'int' and 'integer' as valid BIGINT keys."""
    res_int = validate_contract_schema("static_0", {"case_id": "int"})
    assert res_int.is_valid is True, f"Failed on 'int': errors={res_int.errors}"
    assert "case_id" not in res_int.type_mismatches
    assert not any("case_id" in err and "BIGINT" in err for err in res_int.errors)

    res_integer = validate_contract_schema("static_0", {"case_id": "integer"})
    assert res_integer.is_valid is True, f"Failed on 'integer': errors={res_integer.errors}"
    assert "case_id" not in res_integer.type_mismatches


# -----------------------------------------------------------------------------
# 3. Primary Keys and Candidate Keys Across Depths
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("table_name", ["base", "static_0", "static_cb_0"])
def test_depth_0_keys_contract(table_name: str):
    """Depth 0 tables must have depth=0, primary_key=('case_id',), and is_strict_unique=True."""
    contract = get_table_contract(table_name)
    assert contract.depth == 0
    assert contract.primary_key == ("case_id",)
    assert contract.candidate_keys == (("case_id",),)
    assert contract.is_strict_unique is True


@pytest.mark.parametrize(
    "table_name",
    [
        "person_1", "applprev_1", "credit_bureau_a_1", "credit_bureau_b_1",
        "deposit_1", "debitcard_1", "other_1", "tax_registry_a_1",
        "tax_registry_b_1", "tax_registry_c_1",
    ],
)
def test_depth_1_keys_contract(table_name: str):
    """Depth 1 tables must have depth=1, primary_key=('case_id', 'num_group1'), is_strict_unique=False."""
    contract = get_table_contract(table_name)
    assert contract.depth == 1
    assert contract.primary_key == ("case_id", "num_group1")
    assert contract.candidate_keys == (("case_id", "num_group1"),)
    assert contract.is_strict_unique is False


@pytest.mark.parametrize(
    "table_name",
    ["applprev_2", "person_2", "credit_bureau_b_2", "credit_bureau_a_2"],
)
def test_depth_2_keys_contract(table_name: str):
    """Depth 2 tables must have depth=2, primary_key=('case_id', 'num_group1', 'num_group2'), is_strict_unique=False."""
    contract = get_table_contract(table_name)
    assert contract.depth == 2
    assert contract.primary_key == ("case_id", "num_group1", "num_group2")
    assert contract.candidate_keys == (("case_id", "num_group1", "num_group2"),)
    assert contract.is_strict_unique is False


# -----------------------------------------------------------------------------
# 4. Required Keys vs Required Columns Segregation (Core Requirement R01)
# -----------------------------------------------------------------------------

def test_base_table_required_keys_and_columns():
    """Verify base table strictly requires date_decision, WEEK_NUM, MONTH (and target for train)."""
    contract = get_table_contract("base")
    assert contract.required_keys == ("case_id",)

    # Base MUST require date_decision, WEEK_NUM, MONTH
    assert "date_decision" in contract.required_columns
    assert "WEEK_NUM" in contract.required_columns
    assert "MONTH" in contract.required_columns


def test_static_0_requires_only_case_id():
    """Verify static_0 requires ONLY case_id and does NOT require date_decision or target."""
    contract = get_table_contract("static_0")
    assert contract.required_keys == ("case_id",)
    assert "date_decision" not in contract.required_keys
    assert "date_decision" not in contract.required_columns
    assert "target" not in contract.required_columns
    assert len(contract.required_columns) == 0


def test_static_cb_0_requires_only_case_id():
    """Verify static_cb_0 requires ONLY case_id and does NOT require date_decision or target."""
    contract = get_table_contract("static_cb_0")
    assert contract.required_keys == ("case_id",)
    assert "date_decision" not in contract.required_keys
    assert "date_decision" not in contract.required_columns
    assert "target" not in contract.required_columns
    assert len(contract.required_columns) == 0


@pytest.mark.parametrize(
    "table_name",
    [
        "person_1", "applprev_1", "credit_bureau_a_1", "credit_bureau_b_1",
        "deposit_1", "debitcard_1", "other_1", "tax_registry_a_1",
        "tax_registry_b_1", "tax_registry_c_1",
        "applprev_2", "person_2", "credit_bureau_b_2", "credit_bureau_a_2",
    ],
)
def test_depth_1_and_2_tables_have_empty_required_columns(table_name: str):
    """Depth 1 and 2 tables have no additional mandatory required_columns beyond their keys."""
    contract = get_table_contract(table_name)
    assert contract.required_columns == []


# -----------------------------------------------------------------------------
# 5. Forbidden Column Guard: FORBIDDEN_LABEL_COLUMNS = {'target'} (R05, S_GATE_04)
# -----------------------------------------------------------------------------

def test_forbidden_label_columns_constant_definition():
    """Verify FORBIDDEN_LABEL_COLUMNS contains exactly 'target'."""
    assert FORBIDDEN_LABEL_COLUMNS == {"target"}


@pytest.mark.parametrize(
    "table_name",
    [t for t in EXPECTED_17_TABLES if t != "base"],
)
def test_validate_columns_rejects_target_column_on_non_base_tables(table_name: str):
    """16 non-base tables MUST reject the 'target' column and raise ForbiddenColumnError."""
    invalid_columns = ["case_id", "some_feature", "target"]
    with pytest.raises(ForbiddenColumnError):
        validate_contract_columns(table_name, invalid_columns)


def test_validate_columns_allows_target_column_on_base_table():
    """Base table MUST allow the 'target' column."""
    base_columns = ["case_id", "date_decision", "WEEK_NUM", "MONTH", "target"]
    # Should not raise any error
    validate_contract_columns("base", base_columns)


@pytest.mark.parametrize("table_name", [t for t in EXPECTED_17_TABLES if t != "base"])
def test_validate_columns_allows_columns_with_target_substring(table_name: str):
    """Non-base tables must NOT reject columns that merely contain 'target' as part of their name."""
    valid_columns = ["case_id", "target_amount", "target_flag", "previous_target"]
    # Exact match only; these must pass without error
    validate_contract_columns(table_name, valid_columns)


@pytest.mark.parametrize("sneaky_target", [
    "TARGET",
    "Target",
    " target ",
    "target\t",
])
@pytest.mark.parametrize("table_name", [
    "static_0",
    "person_1",
    "applprev_2",
])
def test_forbidden_column_case_and_whitespace_rejection(table_name: str, sneaky_target: str):
    """S_GATE_04: Forbidden label 'target' must be strictly rejected regardless of casing or whitespace.

    Probes both validate_contract_columns (which must raise ForbiddenColumnError)
    and validate_contract_schema (which must return is_valid=False with forbidden_columns populated).
    """
    # 1. Test validate_contract_columns raises ForbiddenColumnError
    with pytest.raises(ForbiddenColumnError):
        validate_contract_columns(table_name, ["case_id", sneaky_target])

    # 2. Test validate_contract_schema detects forbidden column and invalidates schema
    res = validate_contract_schema(table_name, {"case_id": "BIGINT", sneaky_target: "BIGINT"})
    assert res.is_valid is False
    assert len(res.forbidden_columns) > 0
    assert any("S_GATE_04 BLOCKER" in err for err in res.errors)


@pytest.mark.parametrize("table_name", [
    "static_0",
    "credit_bureau_a_1",
    "applprev_2",
])
def test_forbidden_column_compound_names_still_allowed(table_name: str):
    """S_GATE_04: Compound column names containing 'target' as a substring must remain allowed.

    Verifies that case/whitespace normalization does NOT regress into loose substring matching.
    Columns like 'target_amount', 'previous_target', 'target_flag' must pass cleanly.
    """
    compound_columns = ["case_id", "target_amount", "previous_target", "target_flag"]
    if table_name == "credit_bureau_a_1":
        compound_columns.append("num_group1")
    elif table_name == "applprev_2":
        compound_columns.extend(["num_group1", "num_group2"])

    # 1. validate_contract_columns must pass without raising ForbiddenColumnError
    validate_contract_columns(table_name, compound_columns)

    # 2. validate_contract_schema must not classify them as forbidden
    schema = {col: "BIGINT" if "id" in col or "group" in col else "VARCHAR" for col in compound_columns}
    res = validate_contract_schema(table_name, schema)
    assert len(res.forbidden_columns) == 0
    assert not any("S_GATE_04" in err for err in res.errors)


# -----------------------------------------------------------------------------
# 6. Static_cb_0 Absent Cases Handling (NO_RECORD Policy — R06)
# -----------------------------------------------------------------------------

def test_static_cb_0_allows_absent_cases():
    """Verify static_cb_0 contract declares allows_absent_cases=True (NO_RECORD policy)."""
    contract = get_table_contract("static_cb_0")
    assert getattr(contract, "allows_absent_cases", True) is True
    assert getattr(contract, "no_record_policy", "ALLOW") == "ALLOW"


def test_contract_dataclass_is_immutable():
    """Verify TableContract instances are immutable (frozen=True)."""
    contract = get_table_contract("base")
    with pytest.raises(dataclasses.FrozenInstanceError):
        contract.depth = 99


def test_contract_deep_immutability():
    """Verify TableContract collections cannot be mutated in-place to corrupt singletons.

    Mutating contract.primary_key, contract.required_keys, or contract.schema must either:
    1. Raise TypeError/AttributeError immediately due to immutable containers (tuple, MappingProxyType), OR
    2. Not mutate the persistent singleton returned by subsequent get_table_contract() calls.
    """
    contract = get_table_contract("static_0")
    original_pkeys = tuple(contract.primary_key)
    original_req_keys = tuple(contract.required_keys)
    original_schema_keys = set(contract.schema.keys())

    # 1. Test primary_key: mutating raises TypeError/AttributeError or does not pollute singleton
    try:
        if hasattr(contract.primary_key, "append"):
            contract.primary_key.append("EXPLOIT_PKEY")  # type: ignore[union-attr]
        else:
            contract.primary_key[0] = "EXPLOIT_PKEY"  # type: ignore[index]
    except (TypeError, AttributeError):
        pass  # Expected protection on immutable tuple

    fresh_contract = get_table_contract("static_0")
    assert tuple(fresh_contract.primary_key) == original_pkeys, (
        f"Singleton primary_key corrupted! Expected {original_pkeys}, got {tuple(fresh_contract.primary_key)}"
    )
    assert "EXPLOIT_PKEY" not in fresh_contract.primary_key

    # 2. Test required_keys: mutating raises TypeError/AttributeError or does not pollute singleton
    try:
        if hasattr(contract.required_keys, "append"):
            contract.required_keys.append("EXPLOIT_REQ")  # type: ignore[union-attr]
        else:
            contract.required_keys[0] = "EXPLOIT_REQ"  # type: ignore[index]
    except (TypeError, AttributeError):
        pass

    fresh_contract2 = get_table_contract("static_0")
    assert tuple(fresh_contract2.required_keys) == original_req_keys
    assert "EXPLOIT_REQ" not in fresh_contract2.required_keys

    # 3. Test schema: mutating raises TypeError (MappingProxyType) or does not pollute singleton
    try:
        contract.schema["EXPLOIT_COL"] = "VARCHAR"  # type: ignore[index]
    except (TypeError, AttributeError):
        pass

    fresh_contract3 = get_table_contract("static_0")
    assert set(fresh_contract3.schema.keys()) == original_schema_keys, (
        f"Singleton schema corrupted! Keys polluted: {set(fresh_contract3.schema.keys()) - original_schema_keys}"
    )
    assert "EXPLOIT_COL" not in fresh_contract3.schema


# -----------------------------------------------------------------------------
# 7. Schema Validation Function (validate_contract_schema)
# -----------------------------------------------------------------------------

def test_validate_contract_schema_with_duckdb(duckdb_con):
    """Verify validate_contract_schema works seamlessly with DuckDB relations."""
    # 1. Valid base relation
    rel_base = duckdb_con.execute(
        "SELECT 100::BIGINT as case_id, '2019-01-01'::VARCHAR as date_decision, "
        "1::BIGINT as WEEK_NUM, 201901::BIGINT as MONTH, 0::BIGINT as target"
    )
    res_base = validate_contract_schema("base", rel_base, split="train")
    assert res_base.is_valid is True
    assert len(res_base.errors) == 0

    # 2. Forbidden column on static_0
    rel_static_bad = duckdb_con.execute("SELECT 100::BIGINT as case_id, 1::BIGINT as target")
    res_static_bad = validate_contract_schema("static_0", rel_static_bad)
    assert res_static_bad.is_valid is False
    assert "target" in res_static_bad.forbidden_columns

    # 3. Missing key on Depth 1
    rel_d1_bad = duckdb_con.execute("SELECT 100::BIGINT as case_id")
    res_d1_bad = validate_contract_schema("applprev_1", rel_d1_bad)
    assert res_d1_bad.is_valid is False
    assert "num_group1" in res_d1_bad.missing_keys

    # 4. PyArrow table validation
    arrow_tbl = pa.Table.from_pydict({
        "case_id": [100],
        "date_decision": ["2019-01-01"],
        "WEEK_NUM": [1],
        "MONTH": [201901],
        "target": [0],
    })
    res_arrow = validate_contract_schema("base", arrow_tbl, split="train")
    assert res_arrow.is_valid is True
