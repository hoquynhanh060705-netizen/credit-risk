"""Batch FTI Feature Pipeline package (P1.1: Canonical Source Views & Source DQ Gate)."""

from credit_risk.features.dq_gate import SourceDQReport, run_source_dq_gate
from credit_risk.features.sources import (
    ALLOWED_FEATURE_SPLITS,
    build_canonical_source_view,
    canonical_view_sql,
    detect_try_cast_errors,
    load_authorized_split_map,
    validate_allowed_splits,
    verify_bronze_source_shards,
)

__all__ = [
    "ALLOWED_FEATURE_SPLITS",
    "SourceDQReport",
    "build_canonical_source_view",
    "canonical_view_sql",
    "detect_try_cast_errors",
    "load_authorized_split_map",
    "run_source_dq_gate",
    "validate_allowed_splits",
    "verify_bronze_source_shards",
]
