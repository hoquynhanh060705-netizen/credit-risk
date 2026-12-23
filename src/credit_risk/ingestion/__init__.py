"""Bronze ingestion package for Home Credit 2024."""
from credit_risk.ingestion.discovery import (
    EXPECTED_TEST_PARTITIONS_V1,
    EXPECTED_TRAIN_PARTITIONS_V1,
    SourceFileInfo,
    TABLE_CATALOG,
    check_source_inventory_completeness,
    discover_landing_sources,
    parse_source_filename,
)
from credit_risk.ingestion.pipeline import (
    BatchIngestionResult,
    BronzeIngestionPipeline,
    ChecksumCollisionError,
    CorruptParquetError,
    FileIngestionRecord,
    ImmutableCommitError,
    IngestionError,
    SchemaValidationError,
)
from credit_risk.ingestion.validation import (
    ParquetValidationResult,
    compute_file_sha256,
    compute_schema_fingerprint,
    validate_parquet_file,
)
from credit_risk.ingestion.verification import (
    CommitState,
    CommitVerificationResult,
    verify_bronze_commit,
)

__all__ = [
    "BatchIngestionResult",
    "BronzeIngestionPipeline",
    "ChecksumCollisionError",
    "CommitState",
    "CommitVerificationResult",
    "CorruptParquetError",
    "EXPECTED_TEST_PARTITIONS_V1",
    "EXPECTED_TRAIN_PARTITIONS_V1",
    "FileIngestionRecord",
    "ImmutableCommitError",
    "IngestionError",
    "ParquetValidationResult",
    "SchemaValidationError",
    "SourceFileInfo",
    "TABLE_CATALOG",
    "check_source_inventory_completeness",
    "compute_file_sha256",
    "compute_schema_fingerprint",
    "discover_landing_sources",
    "parse_source_filename",
    "validate_parquet_file",
    "verify_bronze_commit",
]

