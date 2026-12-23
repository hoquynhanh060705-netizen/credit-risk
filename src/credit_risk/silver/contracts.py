"""Silver Table Contracts and Schema Governance.

Defines static table contracts, schema validation, key hierarchies, and DQ metadata
for all 17 logical tables in the Home Credit 2024 dataset per SPEC-SILVER-C2-V3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import logging
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

# Canonical DuckDB SQL physical data types
CANONICAL_PHYSICAL_DTYPES: frozenset[str] = frozenset(
    {"BIGINT", "DOUBLE", "VARCHAR", "BOOLEAN"}
)

# Allowed physical dtypes including aliases
ALLOWED_PHYSICAL_DTYPES: frozenset[str] = frozenset(
    {"BIGINT", "DOUBLE", "VARCHAR", "BOOLEAN", "int", "integer", "int64", "double", "string", "bool"}
)

# Label columns strictly forbidden in all non-base tables (S_GATE_04)
FORBIDDEN_LABEL_COLUMNS: frozenset[str] = frozenset({"target"})

# Standard data type normalization mapping to DuckDB SQL types
DTYPE_NORMALIZATION_MAP: dict[str, str] = {
    # Integers -> BIGINT
    "int": "BIGINT",
    "integer": "BIGINT",
    "int64": "BIGINT",
    "int32": "BIGINT",
    "int16": "BIGINT",
    "int8": "BIGINT",
    "uint64": "BIGINT",
    "uint32": "BIGINT",
    "uint16": "BIGINT",
    "uint8": "BIGINT",
    "bigint": "BIGINT",
    "long": "BIGINT",
    "short": "BIGINT",
    "tinyint": "BIGINT",
    "smallint": "BIGINT",
    # Floating point -> DOUBLE
    "double": "DOUBLE",
    "float64": "DOUBLE",
    "float32": "DOUBLE",
    "float16": "DOUBLE",
    "float": "DOUBLE",
    "real": "DOUBLE",
    # Strings -> VARCHAR
    "string": "VARCHAR",
    "str": "VARCHAR",
    "varchar": "VARCHAR",
    "utf8": "VARCHAR",
    "large_string": "VARCHAR",
    "large_utf8": "VARCHAR",
    "text": "VARCHAR",
    "object": "VARCHAR",
    # Booleans -> BOOLEAN
    "bool": "BOOLEAN",
    "boolean": "BOOLEAN",
}

# Substring keys that must not be used for greedy containment matching
SUBSTRING_EXCLUDED_KEYS: frozenset[str] = frozenset({"str", "int"})

# 5 System metadata columns appended to every Silver table
SYSTEM_METADATA_COLUMNS: dict[str, str] = {
    "_silver_source_shard": "VARCHAR",
    "_silver_file_row_number": "BIGINT",
    "_silver_dq_status": "VARCHAR",
    "_silver_dq_flags": "VARCHAR[]",
    "_silver_nonfinite_count": "INTEGER",
}


class DQStatus(str, Enum):
    """Two-tier DQ routing status."""

    VALID = "VALID"
    WARNING = "WARNING"
    QUARANTINED = "QUARANTINED"


class DQFlag:
    """Standardized Data Quality violation and diagnostic flag codes."""

    QUARANTINE_NULL_MANDATORY_KEY = "QUARANTINE_NULL_MANDATORY_KEY"
    QUARANTINE_ORPHAN_BASE_CASE = "QUARANTINE_ORPHAN_BASE_CASE"
    WARN_EXACT_DUPLICATE_ROW = "WARN_EXACT_DUPLICATE_ROW"
    WARN_KEY_COLLISION_DIFF_VALUES = "WARN_KEY_COLLISION_DIFF_VALUES"
    WARN_ORPHAN_PARENT_GROUP = "WARN_ORPHAN_PARENT_GROUP"
    WARN_NONFINITE_FLOAT = "WARN_NONFINITE_FLOAT"
    WARN_UNPARSEABLE_DATE_STRING = "WARN_UNPARSEABLE_DATE_STRING"
    INFO_PARENT_CHECK_DEFERRED = "INFO_PARENT_CHECK_DEFERRED"

    ALL_FLAGS: frozenset[str] = frozenset({
        QUARANTINE_NULL_MANDATORY_KEY,
        QUARANTINE_ORPHAN_BASE_CASE,
        WARN_EXACT_DUPLICATE_ROW,
        WARN_KEY_COLLISION_DIFF_VALUES,
        WARN_ORPHAN_PARENT_GROUP,
        WARN_NONFINITE_FLOAT,
        WARN_UNPARSEABLE_DATE_STRING,
        INFO_PARENT_CHECK_DEFERRED,
    })


class ReadMode(str, Enum):
    """Standardized Silver read modes."""

    ACCEPTED_RECORDS = "accepted_records"
    QUARANTINED_RECORDS = "quarantined_records"
    ALL_RECORDS = "all_records"


class ValueMode(str, Enum):
    """Safe view projection modes."""

    SAFE_NULL = "safe_null"
    RAW_EXACT = "raw_exact"


class ForbiddenColumnError(ValueError):
    """Raised when a forbidden column (such as 'target' on non-base tables) is detected."""


class ContractGateViolationError(ValueError):
    """Raised when a table violates contract schema, key, or forbidden column gates."""


class FrozenTuple(tuple):
    """Immutable sequence that compares equal to both tuples and lists for drop-in compatibility."""

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, (tuple, list)):
            return len(self) == len(other) and all(x == y for x, y in zip(self, other))
        return super().__eq__(other)


@dataclass(frozen=True)
class TableContract:
    """Explicit static schema and relationship contract for a Silver logical table."""

    table_name: str
    depth: int
    wave: int
    grain: str
    primary_key: tuple[str, ...]
    candidate_keys: tuple[tuple[str, ...], ...]
    required_keys: tuple[str, ...]
    required_columns: tuple[str, ...]
    parent_table: str | None
    parent_join_keys: tuple[str, ...]
    schema: Mapping[str, str]  # Read-only mapping {column_name: duckdb_type}
    expected_train_shards: int = 1
    notes: str = ""

    def __post_init__(self) -> None:
        """Enforce deep immutability by converting nested containers to immutable types."""
        object.__setattr__(self, "primary_key", FrozenTuple(self.primary_key))
        object.__setattr__(
            self,
            "candidate_keys",
            FrozenTuple(FrozenTuple(k) for k in self.candidate_keys),
        )
        object.__setattr__(self, "required_keys", FrozenTuple(self.required_keys))
        object.__setattr__(self, "required_columns", FrozenTuple(self.required_columns))
        object.__setattr__(self, "parent_join_keys", FrozenTuple(self.parent_join_keys))
        if not isinstance(self.schema, MappingProxyType):
            object.__setattr__(self, "schema", MappingProxyType(dict(self.schema)))

    @property
    def is_root_anchor(self) -> bool:
        """True if the table has no parent table (base table only)."""
        return self.parent_table is None

    @property
    def is_strict_unique(self) -> bool:
        """True if primary key is strictly unique (Depth 0 tables only)."""
        return self.depth == 0

    @property
    def allows_no_record(self) -> bool:
        """True if absent base cases are valid NO_RECORD (static_cb_0 only)."""
        return self.table_name == "static_cb_0"

    @property
    def allows_absent_cases(self) -> bool:
        """True if absent base cases are valid NO_RECORD (static_cb_0 only)."""
        return self.table_name == "static_cb_0"

    @property
    def no_record_policy(self) -> str:
        """NO_RECORD policy: 'ALLOW' for static_cb_0, 'REJECT' otherwise."""
        return "ALLOW" if self.table_name == "static_cb_0" else "REJECT"


@dataclass(frozen=True)
class SchemaValidationResult:
    """Structured outcome of schema and contract validation."""

    is_valid: bool
    table_name: str
    missing_keys: list[str] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)
    forbidden_columns: list[str] = field(default_factory=list)
    type_mismatches: dict[str, tuple[str, str]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def normalize_dtype(dtype: Any) -> str:
    """Normalize arbitrary dtype representation to canonical DuckDB SQL physical type."""
    raw = str(dtype).strip().lower()
    # Finding C14: Container types (arrays, lists) must not be collapsed to scalar types
    if "[]" in raw or raw.startswith("list") or raw.startswith("array"):
        return str(dtype).upper()

    # 1. Exact match in normalization map
    if raw in DTYPE_NORMALIZATION_MAP:
        return DTYPE_NORMALIZATION_MAP[raw]
    # 2. Match base type before parameters (e.g. 'varchar(255)' -> 'varchar', 'decimal(10,2)' -> 'decimal')
    base = re.split(r"[\(\[<]", raw)[0].strip()
    if base in DTYPE_NORMALIZATION_MAP:
        return DTYPE_NORMALIZATION_MAP[base]
    # 3. Substring fallback, excluding short/greedy substrings ('str', 'int') to avoid false positives
    for key, val in DTYPE_NORMALIZATION_MAP.items():
        if key in SUBSTRING_EXCLUDED_KEYS:
            continue
        if key in raw:
            return val
    return str(dtype).upper()


def extract_schema_from_object(df_or_relation: Any) -> dict[str, str]:
    """Extract {column_name: normalized_dtype} across DuckDB, PyArrow, Polars, and dicts."""
    # 1. Plain dictionary of {col: dtype}
    if isinstance(df_or_relation, dict):
        return {str(k): normalize_dtype(v) for k, v in df_or_relation.items()}

    # 2. Sequence of (col, dtype) pairs
    if isinstance(df_or_relation, (list, tuple)):
        result = {}
        for item in df_or_relation:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                result[str(item[0])] = normalize_dtype(item[1])
        return result

    # 3. DuckDBPyRelation or DB-API cursor with description
    if hasattr(df_or_relation, "description") and df_or_relation.description is not None:
        return {
            str(item[0]): normalize_dtype(str(item[1]))
            for item in df_or_relation.description
        }

    # 4. DuckDBPyRelation with columns and types properties
    if hasattr(df_or_relation, "columns") and hasattr(df_or_relation, "types"):
        return {
            str(col): normalize_dtype(str(typ))
            for col, typ in zip(df_or_relation.columns, df_or_relation.types)
        }

    # 5. PyArrow Table or RecordBatch
    if hasattr(df_or_relation, "schema") and hasattr(df_or_relation.schema, "names"):
        arrow_schema = df_or_relation.schema
        return {
            field_name: normalize_dtype(str(arrow_schema.field(field_name).type))
            for field_name in arrow_schema.names
        }

    # 6. Polars DataFrame or LazyFrame
    if hasattr(df_or_relation, "schema") and isinstance(df_or_relation.schema, Mapping):
        return {
            str(col): normalize_dtype(str(dtype))
            for col, dtype in df_or_relation.schema.items()
        }

    # 7. Pandas DataFrame
    if hasattr(df_or_relation, "dtypes") and hasattr(df_or_relation, "columns"):
        return {
            str(col): normalize_dtype(str(dtype))
            for col, dtype in zip(df_or_relation.columns, df_or_relation.dtypes)
        }

    raise TypeError(f"Unsupported relation or dataframe type: {type(df_or_relation)}")


_STATIC_TABLE_METADATA: dict[str, dict[str, Any]] = {'base': {'depth': 0, 'wave': 1, 'grain': 'case_id', 'primary_key': ['case_id'], 'candidate_keys': [['case_id']], 'required_keys': ['case_id'], 'required_columns': ['date_decision', 'WEEK_NUM', 'MONTH'], 'parent_table': None, 'parent_join_keys': [], 'expected_train_shards': 1, 'notes': 'Root Anchor. Strict unique case_id. date_decision parseable as DATE. target in {0, 1} for train.'}, 'static_0': {'depth': 0, 'wave': 1, 'grain': 'case_id', 'primary_key': ['case_id'], 'candidate_keys': [['case_id']], 'required_keys': ['case_id'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 2, 'notes': 'Strict unique case_id across 2 shards. No date_decision or target. Orphan case_id goes to quarantine.'}, 'static_cb_0': {'depth': 0, 'wave': 1, 'grain': 'case_id', 'primary_key': ['case_id'], 'candidate_keys': [['case_id']], 'required_keys': ['case_id'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Strict unique case_id. 1,500,476 rows (26,183 base cases absent as valid NO_RECORD). Orphan case_id goes to quarantine.'}, 'applprev_1': {'depth': 1, 'wave': 1, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 2, 'notes': 'Candidate key (case_id, num_group1). Null key -> quarantine. Duplicate -> WARN_*. 2 shards.'}, 'credit_bureau_a_1': {'depth': 1, 'wave': 1, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 4, 'notes': 'Candidate key (case_id, num_group1). 4 shards, 15,940,537 rows.'}, 'credit_bureau_b_1': {'depth': 1, 'wave': 1, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Candidate key (case_id, num_group1). Sparse bureau b table.'}, 'debitcard_1': {'depth': 1, 'wave': 2, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Candidate key (case_id, num_group1). Debit card history.'}, 'deposit_1': {'depth': 1, 'wave': 2, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Candidate key (case_id, num_group1). Deposit accounts.'}, 'other_1': {'depth': 1, 'wave': 2, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Candidate key (case_id, num_group1). Other accounts/transactions.'}, 'person_1': {'depth': 1, 'wave': 1, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Candidate key (case_id, num_group1). num_group1=0 usually primary applicant.'}, 'tax_registry_a_1': {'depth': 1, 'wave': 2, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Candidate key (case_id, num_group1). Tax registry agency A.'}, 'tax_registry_b_1': {'depth': 1, 'wave': 2, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Candidate key (case_id, num_group1). Tax registry agency B.'}, 'tax_registry_c_1': {'depth': 1, 'wave': 2, 'grain': 'case_id, num_group1', 'primary_key': ['case_id', 'num_group1'], 'candidate_keys': [['case_id', 'num_group1']], 'required_keys': ['case_id', 'num_group1'], 'required_columns': [], 'parent_table': 'base', 'parent_join_keys': ['case_id'], 'expected_train_shards': 1, 'notes': 'Candidate key (case_id, num_group1). Tax registry agency C.'}, 'applprev_2': {'depth': 2, 'wave': 3, 'grain': 'case_id, num_group1, num_group2', 'primary_key': ['case_id', 'num_group1', 'num_group2'], 'candidate_keys': [['case_id', 'num_group1', 'num_group2']], 'required_keys': ['case_id', 'num_group1', 'num_group2'], 'required_columns': [], 'parent_table': 'applprev_1', 'parent_join_keys': ['case_id', 'num_group1'], 'expected_train_shards': 1, 'notes': 'Candidate tuple (case_id, num_group1, num_group2). Parent is applprev_1.'}, 'credit_bureau_a_2': {'depth': 2, 'wave': 3, 'grain': 'case_id, num_group1, num_group2', 'primary_key': ['case_id', 'num_group1', 'num_group2'], 'candidate_keys': [['case_id', 'num_group1', 'num_group2']], 'required_keys': ['case_id', 'num_group1', 'num_group2'], 'required_columns': [], 'parent_table': 'credit_bureau_a_1', 'parent_join_keys': ['case_id', 'num_group1'], 'expected_train_shards': 11, 'notes': 'Largest table (188.3M rows, 11 shards). Parent is credit_bureau_a_1.'}, 'credit_bureau_b_2': {'depth': 2, 'wave': 3, 'grain': 'case_id, num_group1, num_group2', 'primary_key': ['case_id', 'num_group1', 'num_group2'], 'candidate_keys': [['case_id', 'num_group1', 'num_group2']], 'required_keys': ['case_id', 'num_group1', 'num_group2'], 'required_columns': [], 'parent_table': 'credit_bureau_b_1', 'parent_join_keys': ['case_id', 'num_group1'], 'expected_train_shards': 1, 'notes': 'Candidate tuple (case_id, num_group1, num_group2). Parent is credit_bureau_b_1.'}, 'person_2': {'depth': 2, 'wave': 3, 'grain': 'case_id, num_group1, num_group2', 'primary_key': ['case_id', 'num_group1', 'num_group2'], 'candidate_keys': [['case_id', 'num_group1', 'num_group2']], 'required_keys': ['case_id', 'num_group1', 'num_group2'], 'required_columns': [], 'parent_table': 'person_1', 'parent_join_keys': ['case_id', 'num_group1'], 'expected_train_shards': 1, 'notes': 'Candidate tuple (case_id, num_group1, num_group2). Parent is person_1.'}}

_CANONICAL_SCHEMAS: dict[str, dict[str, str]] = {'base': {'case_id': 'BIGINT', 'date_decision': 'VARCHAR', 'MONTH': 'BIGINT', 'WEEK_NUM': 'BIGINT', 'target': 'BIGINT'}, 'static_0': {'case_id': 'BIGINT', 'actualdpdtolerance_344P': 'DOUBLE', 'amtinstpaidbefduel24m_4187115A': 'DOUBLE', 'annuity_780A': 'DOUBLE', 'annuitynextmonth_57A': 'DOUBLE', 'applicationcnt_361L': 'DOUBLE', 'applications30d_658L': 'DOUBLE', 'applicationscnt_1086L': 'DOUBLE', 'applicationscnt_464L': 'DOUBLE', 'applicationscnt_629L': 'DOUBLE', 'applicationscnt_867L': 'DOUBLE', 'avgdbddpdlast24m_3658932P': 'DOUBLE', 'avgdbddpdlast3m_4187120P': 'DOUBLE', 'avgdbdtollast24m_4525197P': 'DOUBLE', 'avgdpdtolclosure24_3658938P': 'DOUBLE', 'avginstallast24m_3658937A': 'DOUBLE', 'avglnamtstart24m_4525187A': 'DOUBLE', 'avgmaxdpdlast9m_3716943P': 'DOUBLE', 'avgoutstandbalancel6m_4187114A': 'DOUBLE', 'avgpmtlast12m_4525200A': 'DOUBLE', 'bankacctype_710L': 'VARCHAR', 'cardtype_51L': 'VARCHAR', 'clientscnt12m_3712952L': 'DOUBLE', 'clientscnt3m_3712950L': 'DOUBLE', 'clientscnt6m_3712949L': 'DOUBLE', 'clientscnt_100L': 'DOUBLE', 'clientscnt_1022L': 'DOUBLE', 'clientscnt_1071L': 'DOUBLE', 'clientscnt_1130L': 'DOUBLE', 'clientscnt_136L': 'DOUBLE', 'clientscnt_157L': 'DOUBLE', 'clientscnt_257L': 'DOUBLE', 'clientscnt_304L': 'DOUBLE', 'clientscnt_360L': 'DOUBLE', 'clientscnt_493L': 'DOUBLE', 'clientscnt_533L': 'DOUBLE', 'clientscnt_887L': 'DOUBLE', 'clientscnt_946L': 'DOUBLE', 'cntincpaycont9m_3716944L': 'DOUBLE', 'cntpmts24_3658933L': 'DOUBLE', 'commnoinclast6m_3546845L': 'DOUBLE', 'credamount_770A': 'DOUBLE', 'credtype_322L': 'VARCHAR', 'currdebt_22A': 'DOUBLE', 'currdebtcredtyperange_828A': 'DOUBLE', 'datefirstoffer_1144D': 'VARCHAR', 'datelastinstal40dpd_247D': 'VARCHAR', 'datelastunpaid_3546854D': 'VARCHAR', 'daysoverduetolerancedd_3976961L': 'DOUBLE', 'deferredmnthsnum_166L': 'DOUBLE', 'disbursedcredamount_1113A': 'DOUBLE', 'disbursementtype_67L': 'VARCHAR', 'downpmt_116A': 'DOUBLE', 'dtlastpmtallstes_4499206D': 'VARCHAR', 'eir_270L': 'DOUBLE', 'equalitydataagreement_891L': 'BOOLEAN', 'equalityempfrom_62L': 'BOOLEAN', 'firstclxcampaign_1125D': 'VARCHAR', 'firstdatedue_489D': 'VARCHAR', 'homephncnt_628L': 'DOUBLE', 'inittransactionamount_650A': 'DOUBLE', 'inittransactioncode_186L': 'VARCHAR', 'interestrate_311L': 'DOUBLE', 'interestrategrace_34L': 'DOUBLE', 'isbidproduct_1095L': 'BOOLEAN', 'isbidproductrequest_292L': 'BOOLEAN', 'isdebitcard_729L': 'BOOLEAN', 'lastactivateddate_801D': 'VARCHAR', 'lastapplicationdate_877D': 'VARCHAR', 'lastapprcommoditycat_1041M': 'VARCHAR', 'lastapprcommoditytypec_5251766M': 'VARCHAR', 'lastapprcredamount_781A': 'DOUBLE', 'lastapprdate_640D': 'VARCHAR', 'lastcancelreason_561M': 'VARCHAR', 'lastdelinqdate_224D': 'VARCHAR', 'lastdependentsnum_448L': 'DOUBLE', 'lastotherinc_902A': 'DOUBLE', 'lastotherlnsexpense_631A': 'DOUBLE', 'lastrejectcommoditycat_161M': 'VARCHAR', 'lastrejectcommodtypec_5251769M': 'VARCHAR', 'lastrejectcredamount_222A': 'DOUBLE', 'lastrejectdate_50D': 'VARCHAR', 'lastrejectreason_759M': 'VARCHAR', 'lastrejectreasonclient_4145040M': 'VARCHAR', 'lastrepayingdate_696D': 'VARCHAR', 'lastst_736L': 'VARCHAR', 'maininc_215A': 'DOUBLE', 'mastercontrelectronic_519L': 'DOUBLE', 'mastercontrexist_109L': 'DOUBLE', 'maxannuity_159A': 'DOUBLE', 'maxannuity_4075009A': 'DOUBLE', 'maxdbddpdlast1m_3658939P': 'DOUBLE', 'maxdbddpdtollast12m_3658940P': 'DOUBLE', 'maxdbddpdtollast6m_4187119P': 'DOUBLE', 'maxdebt4_972A': 'DOUBLE', 'maxdpdfrom6mto36m_3546853P': 'DOUBLE', 'maxdpdinstldate_3546855D': 'VARCHAR', 'maxdpdinstlnum_3546846P': 'DOUBLE', 'maxdpdlast12m_727P': 'DOUBLE', 'maxdpdlast24m_143P': 'DOUBLE', 'maxdpdlast3m_392P': 'DOUBLE', 'maxdpdlast6m_474P': 'DOUBLE', 'maxdpdlast9m_1059P': 'DOUBLE', 'maxdpdtolerance_374P': 'DOUBLE', 'maxinstallast24m_3658928A': 'DOUBLE', 'maxlnamtstart6m_4525199A': 'DOUBLE', 'maxoutstandbalancel12m_4187113A': 'DOUBLE', 'maxpmtlast3m_4525190A': 'DOUBLE', 'mindbddpdlast24m_3658935P': 'DOUBLE', 'mindbdtollast24m_4525191P': 'DOUBLE', 'mobilephncnt_593L': 'DOUBLE', 'monthsannuity_845L': 'DOUBLE', 'numactivecreds_622L': 'DOUBLE', 'numactivecredschannel_414L': 'DOUBLE', 'numactiverelcontr_750L': 'DOUBLE', 'numcontrs3months_479L': 'DOUBLE', 'numincomingpmts_3546848L': 'DOUBLE', 'numinstlallpaidearly3d_817L': 'DOUBLE', 'numinstls_657L': 'DOUBLE', 'numinstlsallpaid_934L': 'DOUBLE', 'numinstlswithdpd10_728L': 'DOUBLE', 'numinstlswithdpd5_4187116L': 'DOUBLE', 'numinstlswithoutdpd_562L': 'DOUBLE', 'numinstmatpaidtearly2d_4499204L': 'DOUBLE', 'numinstpaid_4499208L': 'DOUBLE', 'numinstpaidearly3d_3546850L': 'DOUBLE', 'numinstpaidearly3dest_4493216L': 'DOUBLE', 'numinstpaidearly5d_1087L': 'DOUBLE', 'numinstpaidearly5dest_4493211L': 'DOUBLE', 'numinstpaidearly5dobd_4499205L': 'DOUBLE', 'numinstpaidearly_338L': 'DOUBLE', 'numinstpaidearlyest_4493214L': 'DOUBLE', 'numinstpaidlastcontr_4325080L': 'DOUBLE', 'numinstpaidlate1d_3546852L': 'DOUBLE', 'numinstregularpaid_973L': 'DOUBLE', 'numinstregularpaidest_4493210L': 'DOUBLE', 'numinsttopaygr_769L': 'DOUBLE', 'numinsttopaygrest_4493213L': 'DOUBLE', 'numinstunpaidmax_3546851L': 'DOUBLE', 'numinstunpaidmaxest_4493212L': 'DOUBLE', 'numnotactivated_1143L': 'DOUBLE', 'numpmtchanneldd_318L': 'DOUBLE', 'numrejects9m_859L': 'DOUBLE', 'opencred_647L': 'BOOLEAN', 'paytype1st_925L': 'VARCHAR', 'paytype_783L': 'VARCHAR', 'payvacationpostpone_4187118D': 'VARCHAR', 'pctinstlsallpaidearl3d_427L': 'DOUBLE', 'pctinstlsallpaidlat10d_839L': 'DOUBLE', 'pctinstlsallpaidlate1d_3546856L': 'DOUBLE', 'pctinstlsallpaidlate4d_3546849L': 'DOUBLE', 'pctinstlsallpaidlate6d_3546844L': 'DOUBLE', 'pmtnum_254L': 'DOUBLE', 'posfpd10lastmonth_333P': 'DOUBLE', 'posfpd30lastmonth_3976960P': 'DOUBLE', 'posfstqpd30lastmonth_3976962P': 'DOUBLE', 'previouscontdistrict_112M': 'VARCHAR', 'price_1097A': 'DOUBLE', 'sellerplacecnt_915L': 'DOUBLE', 'sellerplacescnt_216L': 'DOUBLE', 'sumoutstandtotal_3546847A': 'DOUBLE', 'sumoutstandtotalest_4493215A': 'DOUBLE', 'totaldebt_9A': 'DOUBLE', 'totalsettled_863A': 'DOUBLE', 'totinstallast1m_4525188A': 'DOUBLE', 'twobodfilling_608L': 'VARCHAR', 'typesuite_864L': 'VARCHAR', 'validfrom_1069D': 'VARCHAR'}, 'static_cb_0': {'case_id': 'BIGINT', 'assignmentdate_238D': 'VARCHAR', 'assignmentdate_4527235D': 'VARCHAR', 'assignmentdate_4955616D': 'VARCHAR', 'birthdate_574D': 'VARCHAR', 'contractssum_5085716L': 'DOUBLE', 'dateofbirth_337D': 'VARCHAR', 'dateofbirth_342D': 'VARCHAR', 'days120_123L': 'DOUBLE', 'days180_256L': 'DOUBLE', 'days30_165L': 'DOUBLE', 'days360_512L': 'DOUBLE', 'days90_310L': 'DOUBLE', 'description_5085714M': 'VARCHAR', 'education_1103M': 'VARCHAR', 'education_88M': 'VARCHAR', 'firstquarter_103L': 'DOUBLE', 'for3years_128L': 'DOUBLE', 'for3years_504L': 'DOUBLE', 'for3years_584L': 'DOUBLE', 'formonth_118L': 'DOUBLE', 'formonth_206L': 'DOUBLE', 'formonth_535L': 'DOUBLE', 'forquarter_1017L': 'DOUBLE', 'forquarter_462L': 'DOUBLE', 'forquarter_634L': 'DOUBLE', 'fortoday_1092L': 'DOUBLE', 'forweek_1077L': 'DOUBLE', 'forweek_528L': 'DOUBLE', 'forweek_601L': 'DOUBLE', 'foryear_618L': 'DOUBLE', 'foryear_818L': 'DOUBLE', 'foryear_850L': 'DOUBLE', 'fourthquarter_440L': 'DOUBLE', 'maritalst_385M': 'VARCHAR', 'maritalst_893M': 'VARCHAR', 'numberofqueries_373L': 'DOUBLE', 'pmtaverage_3A': 'DOUBLE', 'pmtaverage_4527227A': 'DOUBLE', 'pmtaverage_4955615A': 'DOUBLE', 'pmtcount_4527229L': 'DOUBLE', 'pmtcount_4955617L': 'DOUBLE', 'pmtcount_693L': 'DOUBLE', 'pmtscount_423L': 'DOUBLE', 'pmtssum_45A': 'DOUBLE', 'requesttype_4525192L': 'VARCHAR', 'responsedate_1012D': 'VARCHAR', 'responsedate_4527233D': 'VARCHAR', 'responsedate_4917613D': 'VARCHAR', 'riskassesment_302T': 'VARCHAR', 'riskassesment_940T': 'DOUBLE', 'secondquarter_766L': 'DOUBLE', 'thirdquarter_1082L': 'DOUBLE'}, 'applprev_1': {'case_id': 'BIGINT', 'actualdpd_943P': 'DOUBLE', 'annuity_853A': 'DOUBLE', 'approvaldate_319D': 'VARCHAR', 'byoccupationinc_3656910L': 'DOUBLE', 'cancelreason_3545846M': 'VARCHAR', 'childnum_21L': 'DOUBLE', 'creationdate_885D': 'VARCHAR', 'credacc_actualbalance_314A': 'DOUBLE', 'credacc_credlmt_575A': 'DOUBLE', 'credacc_maxhisbal_375A': 'DOUBLE', 'credacc_minhisbal_90A': 'DOUBLE', 'credacc_status_367L': 'VARCHAR', 'credacc_transactions_402L': 'DOUBLE', 'credamount_590A': 'DOUBLE', 'credtype_587L': 'VARCHAR', 'currdebt_94A': 'DOUBLE', 'dateactivated_425D': 'VARCHAR', 'district_544M': 'VARCHAR', 'downpmt_134A': 'DOUBLE', 'dtlastpmt_581D': 'VARCHAR', 'dtlastpmtallstes_3545839D': 'VARCHAR', 'education_1138M': 'VARCHAR', 'employedfrom_700D': 'VARCHAR', 'familystate_726L': 'VARCHAR', 'firstnonzeroinstldate_307D': 'VARCHAR', 'inittransactioncode_279L': 'VARCHAR', 'isbidproduct_390L': 'BOOLEAN', 'isdebitcard_527L': 'BOOLEAN', 'mainoccupationinc_437A': 'DOUBLE', 'maxdpdtolerance_577P': 'DOUBLE', 'num_group1': 'BIGINT', 'outstandingdebt_522A': 'DOUBLE', 'pmtnum_8L': 'DOUBLE', 'postype_4733339M': 'VARCHAR', 'profession_152M': 'VARCHAR', 'rejectreason_755M': 'VARCHAR', 'rejectreasonclient_4145042M': 'VARCHAR', 'revolvingaccount_394A': 'DOUBLE', 'status_219L': 'VARCHAR', 'tenor_203L': 'DOUBLE'}, 'other_1': {'case_id': 'BIGINT', 'amtdebitincoming_4809443A': 'DOUBLE', 'amtdebitoutgoing_4809440A': 'DOUBLE', 'amtdepositbalance_4809441A': 'DOUBLE', 'amtdepositincoming_4809444A': 'DOUBLE', 'amtdepositoutgoing_4809442A': 'DOUBLE', 'num_group1': 'BIGINT'}, 'tax_registry_a_1': {'case_id': 'BIGINT', 'amount_4527230A': 'DOUBLE', 'name_4527232M': 'VARCHAR', 'num_group1': 'BIGINT', 'recorddate_4527225D': 'VARCHAR'}, 'tax_registry_b_1': {'case_id': 'BIGINT', 'amount_4917619A': 'DOUBLE', 'deductiondate_4917603D': 'VARCHAR', 'name_4917606M': 'VARCHAR', 'num_group1': 'BIGINT'}, 'tax_registry_c_1': {'case_id': 'BIGINT', 'employername_160M': 'VARCHAR', 'num_group1': 'BIGINT', 'pmtamount_36A': 'DOUBLE', 'processingdate_168D': 'VARCHAR'}, 'credit_bureau_a_1': {'case_id': 'BIGINT', 'annualeffectiverate_199L': 'DOUBLE', 'annualeffectiverate_63L': 'DOUBLE', 'classificationofcontr_13M': 'VARCHAR', 'classificationofcontr_400M': 'VARCHAR', 'contractst_545M': 'VARCHAR', 'contractst_964M': 'VARCHAR', 'contractsum_5085717L': 'DOUBLE', 'credlmt_230A': 'DOUBLE', 'credlmt_935A': 'DOUBLE', 'dateofcredend_289D': 'VARCHAR', 'dateofcredend_353D': 'VARCHAR', 'dateofcredstart_181D': 'VARCHAR', 'dateofcredstart_739D': 'VARCHAR', 'dateofrealrepmt_138D': 'VARCHAR', 'debtoutstand_525A': 'DOUBLE', 'debtoverdue_47A': 'DOUBLE', 'description_351M': 'VARCHAR', 'dpdmax_139P': 'DOUBLE', 'dpdmax_757P': 'DOUBLE', 'dpdmaxdatemonth_442T': 'DOUBLE', 'dpdmaxdatemonth_89T': 'DOUBLE', 'dpdmaxdateyear_596T': 'DOUBLE', 'dpdmaxdateyear_896T': 'DOUBLE', 'financialinstitution_382M': 'VARCHAR', 'financialinstitution_591M': 'VARCHAR', 'instlamount_768A': 'DOUBLE', 'instlamount_852A': 'DOUBLE', 'interestrate_508L': 'DOUBLE', 'lastupdate_1112D': 'VARCHAR', 'lastupdate_388D': 'VARCHAR', 'monthlyinstlamount_332A': 'DOUBLE', 'monthlyinstlamount_674A': 'DOUBLE', 'nominalrate_281L': 'DOUBLE', 'nominalrate_498L': 'DOUBLE', 'num_group1': 'BIGINT', 'numberofcontrsvalue_258L': 'DOUBLE', 'numberofcontrsvalue_358L': 'DOUBLE', 'numberofinstls_229L': 'DOUBLE', 'numberofinstls_320L': 'DOUBLE', 'numberofoutstandinstls_520L': 'DOUBLE', 'numberofoutstandinstls_59L': 'DOUBLE', 'numberofoverdueinstlmax_1039L': 'DOUBLE', 'numberofoverdueinstlmax_1151L': 'DOUBLE', 'numberofoverdueinstlmaxdat_148D': 'VARCHAR', 'numberofoverdueinstlmaxdat_641D': 'VARCHAR', 'numberofoverdueinstls_725L': 'DOUBLE', 'numberofoverdueinstls_834L': 'DOUBLE', 'outstandingamount_354A': 'DOUBLE', 'outstandingamount_362A': 'DOUBLE', 'overdueamount_31A': 'DOUBLE', 'overdueamount_659A': 'DOUBLE', 'overdueamountmax2_14A': 'DOUBLE', 'overdueamountmax2_398A': 'DOUBLE', 'overdueamountmax2date_1002D': 'VARCHAR', 'overdueamountmax2date_1142D': 'VARCHAR', 'overdueamountmax_155A': 'DOUBLE', 'overdueamountmax_35A': 'DOUBLE', 'overdueamountmaxdatemonth_284T': 'DOUBLE', 'overdueamountmaxdatemonth_365T': 'DOUBLE', 'overdueamountmaxdateyear_2T': 'DOUBLE', 'overdueamountmaxdateyear_994T': 'DOUBLE', 'periodicityofpmts_1102L': 'DOUBLE', 'periodicityofpmts_837L': 'DOUBLE', 'prolongationcount_1120L': 'DOUBLE', 'prolongationcount_599L': 'DOUBLE', 'purposeofcred_426M': 'VARCHAR', 'purposeofcred_874M': 'VARCHAR', 'refreshdate_3813885D': 'VARCHAR', 'residualamount_488A': 'DOUBLE', 'residualamount_856A': 'DOUBLE', 'subjectrole_182M': 'VARCHAR', 'subjectrole_93M': 'VARCHAR', 'totalamount_6A': 'DOUBLE', 'totalamount_996A': 'DOUBLE', 'totaldebtoverduevalue_178A': 'DOUBLE', 'totaldebtoverduevalue_718A': 'DOUBLE', 'totaloutstanddebtvalue_39A': 'DOUBLE', 'totaloutstanddebtvalue_668A': 'DOUBLE'}, 'credit_bureau_b_1': {'case_id': 'BIGINT', 'amount_1115A': 'DOUBLE', 'classificationofcontr_1114M': 'VARCHAR', 'contractdate_551D': 'VARCHAR', 'contractmaturitydate_151D': 'VARCHAR', 'contractst_516M': 'VARCHAR', 'contracttype_653M': 'VARCHAR', 'credlmt_1052A': 'DOUBLE', 'credlmt_228A': 'DOUBLE', 'credlmt_3940954A': 'DOUBLE', 'credor_3940957M': 'VARCHAR', 'credquantity_1099L': 'DOUBLE', 'credquantity_984L': 'DOUBLE', 'debtpastduevalue_732A': 'DOUBLE', 'debtvalue_227A': 'DOUBLE', 'dpd_550P': 'DOUBLE', 'dpd_733P': 'DOUBLE', 'dpdmax_851P': 'DOUBLE', 'dpdmaxdatemonth_804T': 'DOUBLE', 'dpdmaxdateyear_742T': 'DOUBLE', 'installmentamount_644A': 'DOUBLE', 'installmentamount_833A': 'DOUBLE', 'instlamount_892A': 'DOUBLE', 'interesteffectiverate_369L': 'DOUBLE', 'interestrateyearly_538L': 'DOUBLE', 'lastupdate_260D': 'VARCHAR', 'maxdebtpduevalodued_3940955A': 'DOUBLE', 'num_group1': 'BIGINT', 'numberofinstls_810L': 'DOUBLE', 'overdueamountmax_950A': 'DOUBLE', 'overdueamountmaxdatemonth_494T': 'DOUBLE', 'overdueamountmaxdateyear_432T': 'DOUBLE', 'periodicityofpmts_997L': 'VARCHAR', 'periodicityofpmts_997M': 'VARCHAR', 'pmtdaysoverdue_1135P': 'DOUBLE', 'pmtmethod_731M': 'VARCHAR', 'pmtnumpending_403L': 'DOUBLE', 'purposeofcred_722M': 'VARCHAR', 'residualamount_1093A': 'DOUBLE', 'residualamount_127A': 'DOUBLE', 'residualamount_3940956A': 'DOUBLE', 'subjectrole_326M': 'VARCHAR', 'subjectrole_43M': 'VARCHAR', 'totalamount_503A': 'DOUBLE', 'totalamount_881A': 'DOUBLE'}, 'deposit_1': {'case_id': 'BIGINT', 'amount_416A': 'DOUBLE', 'contractenddate_991D': 'VARCHAR', 'num_group1': 'BIGINT', 'openingdate_313D': 'VARCHAR'}, 'person_1': {'case_id': 'BIGINT', 'birth_259D': 'VARCHAR', 'birthdate_87D': 'VARCHAR', 'childnum_185L': 'DOUBLE', 'contaddr_district_15M': 'VARCHAR', 'contaddr_matchlist_1032L': 'BOOLEAN', 'contaddr_smempladdr_334L': 'BOOLEAN', 'contaddr_zipcode_807M': 'VARCHAR', 'education_927M': 'VARCHAR', 'empl_employedfrom_271D': 'VARCHAR', 'empl_employedtotal_800L': 'VARCHAR', 'empl_industry_691L': 'VARCHAR', 'empladdr_district_926M': 'VARCHAR', 'empladdr_zipcode_114M': 'VARCHAR', 'familystate_447L': 'VARCHAR', 'gender_992L': 'VARCHAR', 'housetype_905L': 'VARCHAR', 'housingtype_772L': 'VARCHAR', 'incometype_1044T': 'VARCHAR', 'isreference_387L': 'BOOLEAN', 'language1_981M': 'VARCHAR', 'mainoccupationinc_384A': 'DOUBLE', 'maritalst_703L': 'VARCHAR', 'num_group1': 'BIGINT', 'personindex_1023L': 'DOUBLE', 'persontype_1072L': 'DOUBLE', 'persontype_792L': 'DOUBLE', 'registaddr_district_1083M': 'VARCHAR', 'registaddr_zipcode_184M': 'VARCHAR', 'relationshiptoclient_415T': 'VARCHAR', 'relationshiptoclient_642T': 'VARCHAR', 'remitter_829L': 'BOOLEAN', 'role_1084L': 'VARCHAR', 'role_993L': 'VARCHAR', 'safeguarantyflag_411L': 'BOOLEAN', 'sex_738L': 'VARCHAR', 'type_25L': 'VARCHAR'}, 'debitcard_1': {'case_id': 'BIGINT', 'last180dayaveragebalance_704A': 'DOUBLE', 'last180dayturnover_1134A': 'DOUBLE', 'last30dayturnover_651A': 'DOUBLE', 'num_group1': 'BIGINT', 'openingdate_857D': 'VARCHAR'}, 'applprev_2': {'case_id': 'BIGINT', 'cacccardblochreas_147M': 'VARCHAR', 'conts_type_509L': 'VARCHAR', 'credacc_cards_status_52L': 'VARCHAR', 'num_group1': 'BIGINT', 'num_group2': 'BIGINT'}, 'person_2': {'case_id': 'BIGINT', 'addres_district_368M': 'VARCHAR', 'addres_role_871L': 'VARCHAR', 'addres_zip_823M': 'VARCHAR', 'conts_role_79M': 'VARCHAR', 'empls_economicalst_849M': 'VARCHAR', 'empls_employedfrom_796D': 'VARCHAR', 'empls_employer_name_740M': 'VARCHAR', 'num_group1': 'BIGINT', 'num_group2': 'BIGINT', 'relatedpersons_role_762T': 'VARCHAR'}, 'credit_bureau_a_2': {'case_id': 'BIGINT', 'collater_typofvalofguarant_298M': 'VARCHAR', 'collater_typofvalofguarant_407M': 'VARCHAR', 'collater_valueofguarantee_1124L': 'DOUBLE', 'collater_valueofguarantee_876L': 'DOUBLE', 'collaterals_typeofguarante_359M': 'VARCHAR', 'collaterals_typeofguarante_669M': 'VARCHAR', 'num_group1': 'BIGINT', 'num_group2': 'BIGINT', 'pmts_dpd_1073P': 'DOUBLE', 'pmts_dpd_303P': 'DOUBLE', 'pmts_month_158T': 'DOUBLE', 'pmts_month_706T': 'DOUBLE', 'pmts_overdue_1140A': 'DOUBLE', 'pmts_overdue_1152A': 'DOUBLE', 'pmts_year_1139T': 'DOUBLE', 'pmts_year_507T': 'DOUBLE', 'subjectroles_name_541M': 'VARCHAR', 'subjectroles_name_838M': 'VARCHAR'}, 'credit_bureau_b_2': {'case_id': 'BIGINT', 'num_group1': 'BIGINT', 'num_group2': 'BIGINT', 'pmts_date_1107D': 'VARCHAR', 'pmts_dpdvalue_108P': 'DOUBLE', 'pmts_pmtsoverdue_635A': 'DOUBLE'}}


def _build_contracts() -> dict[str, TableContract]:
    contracts = {}
    for table_name, meta in _STATIC_TABLE_METADATA.items():
        norm_schema = _CANONICAL_SCHEMAS.get(table_name, {})

        contracts[table_name] = TableContract(
            table_name=table_name,
            depth=meta["depth"],
            wave=meta["wave"],
            grain=meta["grain"],
            primary_key=tuple(meta["primary_key"]),
            candidate_keys=tuple(tuple(k) for k in meta["candidate_keys"]),
            required_keys=tuple(meta["required_keys"]),
            required_columns=tuple(meta["required_columns"]),
            parent_table=meta["parent_table"],
            parent_join_keys=tuple(meta["parent_join_keys"]),
            schema=MappingProxyType(dict(norm_schema)),
            expected_train_shards=meta.get("expected_train_shards", 1),
            notes=meta.get("notes", ""),
        )
    return contracts


_TABLE_CONTRACTS: dict[str, TableContract] = _build_contracts()


def get_table_contract(table_name: str) -> TableContract:
    """Retrieve TableContract for canonical table name (stripping train_/test_ prefix if present)."""
    norm_name = table_name.lower().strip()
    if norm_name.startswith("train_"):
        norm_name = norm_name[6:]
    elif norm_name.startswith("test_"):
        norm_name = norm_name[5:]

    if norm_name not in _TABLE_CONTRACTS:
        raise KeyError(
            f"Unknown table name: '{table_name}'. Expected one of {sorted(_TABLE_CONTRACTS.keys())}"
        )
    return _TABLE_CONTRACTS[norm_name]


def get_all_table_contracts() -> dict[str, TableContract]:
    """Retrieve a mapping of all 17 TableContract instances."""
    return dict(_TABLE_CONTRACTS)


def validate_contract_columns(table_name: str, columns: Sequence[str]) -> None:
    """Validate column names against contract rules (specifically S_GATE_04 forbidden column guard)."""
    contract = get_table_contract(table_name)
    actual_columns = set(columns)

    # 1. Enforce FORBIDDEN_LABEL_COLUMNS = {'target'} on all tables except base (S_GATE_04)
    if contract.table_name != "base":
        for col in actual_columns:
            if str(col).strip().lower() in FORBIDDEN_LABEL_COLUMNS:
                raise ForbiddenColumnError(
                    f"S_GATE_04 BLOCKER: Forbidden label column '{col}' found in non-base table '{table_name}'"
                )


def validate_contract_schema(
    table_name: str,
    df_or_relation: Any,
    split: str = "train",
) -> SchemaValidationResult:
    """Validate schema, keys, required columns, and forbidden columns against TableContract.

    Checks:
    1. S_GATE_04: Forbidden label column 'target' rejected on all tables except 'base'.
    2. S_GATE_03: All required_keys present and typed as BIGINT.
    3. S_GATE_03: All required_columns present. On train_base, 'target' must be present.
    4. S_GATE_02: Any column declared in contract.schema must match expected physical type.
    """
    contract = get_table_contract(table_name)
    actual_schema = extract_schema_from_object(df_or_relation)
    actual_columns = set(actual_schema.keys())

    missing_keys: list[str] = []
    missing_columns: list[str] = []
    forbidden_columns: list[str] = []
    type_mismatches: dict[str, tuple[str, str]] = {}
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Enforce FORBIDDEN_LABEL_COLUMNS = {'target'} on all tables except base (S_GATE_04)
    if contract.table_name != "base":
        for col in actual_columns:
            if str(col).strip().lower() in FORBIDDEN_LABEL_COLUMNS:
                forbidden_columns.append(col)
                errors.append(
                    f"S_GATE_04 BLOCKER: Forbidden label column '{col}' found in non-base table '{table_name}'"
                )

    # 2. Check required_keys (S_GATE_03)
    for key in contract.required_keys:
        if key not in actual_columns:
            missing_keys.append(key)
            errors.append(
                f"S_GATE_03 BLOCKER: Required structural key '{key}' missing from '{table_name}'"
            )
        else:
            key_dtype = actual_schema[key]
            # Finding C14: Physical key width and container rejection
            raw_key_val = df_or_relation.get(key) if isinstance(df_or_relation, dict) else None
            raw_key_str = str(raw_key_val).strip() if raw_key_val is not None else ""
            if raw_key_str in ("BIGINT[]", "int32", "uint64", "INTEGER") or "[]" in raw_key_str:
                type_mismatches[key] = ("BIGINT", raw_key_str)
                errors.append(
                    f"S_GATE_03 BLOCKER: Key column '{key}' cannot have physical width/container type '{raw_key_str}'"
                )
            elif key_dtype not in ("BIGINT", "int64"):
                type_mismatches[key] = ("BIGINT", key_dtype)
                errors.append(
                    f"S_GATE_03 BLOCKER: Key column '{key}' must be BIGINT, found '{key_dtype}'"
                )

    # 3. Check required_columns (S_GATE_03)
    req_cols = list(contract.required_columns)
    if contract.table_name == "base" and split == "train":
        if "target" not in req_cols:
            req_cols.append("target")

    for col in req_cols:
        if col not in actual_columns:
            missing_columns.append(col)
            errors.append(
                f"S_GATE_03 BLOCKER: Required column '{col}' missing from '{table_name}'"
            )

    # 4. Check known schema column types (S_GATE_02)
    for col, actual_dtype in actual_schema.items():
        if col in SYSTEM_METADATA_COLUMNS:
            continue
        if contract.schema and col in contract.schema:
            expected_dtype = contract.schema[col]
            if actual_dtype != expected_dtype:
                type_mismatches[col] = (expected_dtype, actual_dtype)
                errors.append(
                    f"S_GATE_02 BLOCKER: Column '{col}' expected type '{expected_dtype}', found '{actual_dtype}'"
                )
        elif contract.schema:
            warnings.append(
                f"Unexpected column '{col}' not present in contract schema for '{table_name}'"
            )

    is_valid = len(errors) == 0
    return SchemaValidationResult(
        is_valid=is_valid,
        table_name=contract.table_name,
        missing_keys=missing_keys,
        missing_columns=missing_columns,
        forbidden_columns=forbidden_columns,
        type_mismatches=type_mismatches,
        errors=errors,
        warnings=warnings,
    )
