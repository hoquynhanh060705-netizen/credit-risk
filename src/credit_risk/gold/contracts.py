"""Gold Foundation Contracts, Invariants, and Gate Exceptions (SPEC-GOLD-FOUNDATION-V1).

Enforces:
- AC-01: Upstream Silver FULL_COMMITTED verification, non-empty split allowlist, and SAFE-01 guard.
- AC-02: Bi-directional set equality for physical split scaffolds and labels.
- AC-03: Target isolation perimeter (FORBIDDEN_GOLD_FEATURE_COLUMNS on all scaffolds/feature tables).
- AC-04: Structural PIT temporal filtering modes and mandatory disclaimers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import pyarrow.parquet as pq

# Strictly allowed internal splits when reading Silver into Gold (AC-01)
ALLOWED_GOLD_SPLITS: frozenset[str] = frozenset(
    {"TRAIN", "VALIDATION", "TRAIN_FIT", "TRAIN_STOP"}
)

# Canonical materialized subsplits in Gold (AC-02)
GOLD_SUBSPLITS: tuple[str, ...] = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION")

SUBSPLIT_TO_STEM: Mapping[str, str] = MappingProxyType(
    {
        "TRAIN_FIT": "train_fit",
        "TRAIN_STOP": "train_stop",
        "VALIDATION": "validation",
    }
)

# Forbidden label columns on all Gold scaffolds and feature tables (AC-03 / G_GATE_01)
FORBIDDEN_GOLD_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {"target", "target_amount"}
)

# Mandatory PIT disclaimers in Gold manifests (AC-04 / R12)
TEMPORAL_PIT_STATUS_CONSTANT: str = (
    "STRUCTURAL_DATE_FILTER_ONLY_PRODUCTION_PIT_NOT_VERIFIED"
)
CHRONOLOGY_DISCLAIMER_CONSTANT: str = (
    "num_group1 and num_group2 are structural indices, not chronological ordering. "
    "Filtering by date_decision <= T0 guards only against explicit post-decision "
    "date strings, not unrecorded provider snapshot mutations."
)

# Gold markers and manifest filenames (AC-06)
SUCCESS_GOLD_FOUNDATION_MARKER: str = "_SUCCESS_GOLD_FOUNDATION"
GOLD_RELEASE_MANIFEST_FILE: str = "gold_release_manifest.json"
GOLD_PIT_AUDIT_FILE: str = "gold_pit_audit_summary.parquet"
GOLD_MNAR_SUMMARY_FILE: str = "gold_mnar_coverage_summary.parquet"
GOLD_LABELS_FILE: str = "gold_labels.parquet"


class PITMode(str, Enum):
    """Structural PIT filtering modes for Gold historical table aggregations (AC-04)."""

    FILTER_INVALID_AND_POST_DECISION = "filter_invalid_and_post_decision"
    FAIL_ON_POST_DECISION = "fail_on_post_decision"
    FAIL_ON_ANY_INVALID_PIT = "fail_on_any_invalid_pit"


class GoldFoundationError(Exception):
    """Base exception for Gold Foundation errors."""


class UpstreamSilverReleaseError(GoldFoundationError, RuntimeError):
    """Raised when the upstream Silver release is not FULL_COMMITTED or fails gate checks (AC-01)."""


class ForbiddenGoldSplitError(GoldFoundationError, PermissionError, ValueError):
    """Raised when allowed_internal_splits is empty or contains non-allowlisted splits (AC-01)."""


class ForbiddenGoldLabelColumnError(GoldFoundationError, ValueError):
    """Raised when a forbidden label column ('target', 'target_amount') appears in scaffolds/features (AC-03)."""


class ScaffoldCardinalityMismatchError(GoldFoundationError, ValueError):
    """Raised when a scaffold or label table violates uniqueness, non-nullity, or 2-way set equality (AC-02)."""


class InvalidScaffoldDateError(GoldFoundationError, ValueError):
    """Raised when scaffold.date_decision is NULL or cannot be parsed as a valid ISO DATE (AC-04)."""


class PostDecisionLeakageError(GoldFoundationError, ValueError):
    """Raised in strict PIT modes when event_date > scaffold.date_decision is detected (AC-04)."""


class InvalidEventDateError(GoldFoundationError, ValueError):
    """Raised in strict PIT mode when event_date is NULL or unparseable (AC-04)."""


class GoldReleaseNotCommittedError(GoldFoundationError, FileNotFoundError):
    """Raised when reading from an uncommitted or incomplete Gold release (AC-06)."""


class GoldManifestIntegrityError(GoldFoundationError, ValueError):
    """Raised when a Gold release manifest or parquet SHA256 check fails (AC-06)."""


@dataclass(frozen=True)
class GoldFeatureGroupSpec:
    """Specification for aggregating a Silver historical table into a 1:1 Gold feature group."""

    feature_group_name: str
    source_table_name: str
    numeric_columns: tuple[str, ...]
    pit_date_columns: tuple[str, ...]
    requires_pit_filter: bool
    pit_mode: PITMode = PITMode.FILTER_INVALID_AND_POST_DECISION
    column_prefix: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "numeric_columns", tuple(self.numeric_columns))
        object.__setattr__(self, "pit_date_columns", tuple(self.pit_date_columns))
        if not self.feature_group_name or not self.feature_group_name.isidentifier():
            raise ValueError(
                f"Invalid feature_group_name '{self.feature_group_name}': must be a valid identifier."
            )
        if self.column_prefix is not None and not self.column_prefix.isidentifier():
            raise ValueError(
                f"Invalid column_prefix '{self.column_prefix}': must be a valid identifier."
            )
        if not self.numeric_columns:
            raise ValueError("numeric_columns must be a non-empty sequence.")
        for col in self.numeric_columns:
            if col.lower() in FORBIDDEN_GOLD_FEATURE_COLUMNS:
                raise ForbiddenGoldLabelColumnError(
                    f"Forbidden label column '{col}' cannot be aggregated into Gold features."
                )
        # AC-04 enforcement: historical tables with event date columns cannot skip PIT filtering
        from credit_risk.silver.contracts import _CANONICAL_SCHEMAS
        known_schema = _CANONICAL_SCHEMAS.get(self.source_table_name, {})
        has_date_cols = any(c.endswith("D") or "date" in c.lower() for c in known_schema)
        if has_date_cols:
            if not self.requires_pit_filter or not self.pit_date_columns:
                raise ValueError(
                    f"AC-04 Violation: Historical table '{self.source_table_name}' has event date column(s) "
                    "and cannot skip structural PIT filter (requires_pit_filter must be True and pit_date_columns non-empty)."
                )
        if self.requires_pit_filter and not self.pit_date_columns:
            raise ValueError(
                f"AC-04 violation: feature group '{self.feature_group_name}' requires PIT filtering "
                "but pit_date_columns is empty."
            )

    @property
    def prefix(self) -> str:
        """Resolved column prefix for feature table output columns."""
        if self.column_prefix is not None:
            return self.column_prefix
        if self.feature_group_name.startswith("d0"):
            return self.feature_group_name
        return self.source_table_name


def assert_safe_01_path(path_or_str: Any) -> None:
    """Enforce SAFE-01: forbid any path referencing test.parquet or wildcard globs (AC-01)."""
    if path_or_str is None:
        return
    raw_str = str(path_or_str)
    low_str = raw_str.lower()
    if any(ch in low_str for ch in ("*", "?", "[", "]")):
        raise PermissionError(
            f"SAFE-01 Violation: Wildcard glob pattern is strictly forbidden in Gold path: '{raw_str}'"
        )
    forbidden_holdout = f"{'test'}.{'parquet'}"
    p_name = Path(raw_str).name.lower()
    if forbidden_holdout in low_str or p_name in (forbidden_holdout, "test"):
        raise PermissionError(
            f"SAFE-01 Violation: Access to holdout test partition is strictly forbidden: '{raw_str}'"
        )


def validate_allowed_gold_splits(
    allowed_internal_splits: Sequence[str] | None,
    allowed_splits_override: frozenset[str] | None = None,
) -> tuple[str, ...]:
    """Validate that allowed_internal_splits is a non-empty sequence within ALLOWED_GOLD_SPLITS (AC-01).

    `allowed_splits_override` (default None -> ALLOWED_GOLD_SPLITS) is the opt-in perimeter of the Lockbox scorer only
    (SPEC-LOCKBOX-EVAL-V1.1, B1); every other caller keeps the fail-closed default.
    """
    allowed = ALLOWED_GOLD_SPLITS if allowed_splits_override is None else frozenset(allowed_splits_override)
    if (
        allowed_internal_splits is None
        or isinstance(allowed_internal_splits, (str, bytes))
        or len(allowed_internal_splits) == 0
    ):
        raise ForbiddenGoldSplitError(
            "AC-01 Violation: allowed_internal_splits must be a non-empty sequence of split names."
        )
    normalized: list[str] = []
    for item in allowed_internal_splits:
        if not isinstance(item, str) or not item.strip():
            raise ForbiddenGoldSplitError(
                f"AC-01 Violation: invalid split name '{item}'."
            )
        norm = item.strip().upper()
        if norm not in allowed:
            raise ForbiddenGoldSplitError(
                f"AC-01 Violation: split '{item}' is outside ALLOWED_GOLD_SPLITS {sorted(allowed)}."
            )
        if norm not in normalized:
            normalized.append(norm)
    return tuple(normalized)


def assert_no_forbidden_label_columns_in_parquet(parquet_path: Path | str) -> None:
    """Inspect physical Parquet schema footer and reject forbidden label columns (AC-03 / G_GATE_01)."""
    p = Path(parquet_path)
    assert_safe_01_path(p)
    if not p.exists() or p.stat().st_size == 0:
        raise FileNotFoundError(f"Parquet file missing or empty: '{p}'")
    with pq.ParquetFile(p) as pf:
        col_names = {name.lower() for name in pf.schema_arrow.names}
    forbidden_found = sorted(col_names.intersection(FORBIDDEN_GOLD_FEATURE_COLUMNS))
    if forbidden_found:
        raise ForbiddenGoldLabelColumnError(
            f"G_GATE_01 / AC-03 Violation: Forbidden label column(s) {forbidden_found} detected "
            f"in physical Parquet schema of '{p}'."
        )
