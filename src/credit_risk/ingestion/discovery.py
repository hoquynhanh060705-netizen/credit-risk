"""Home Credit 2024 source discovery and metadata catalog."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any, Sequence
import zipfile

logger = logging.getLogger(__name__)

# 17 logical tables in Home Credit 2024 competition
TABLE_CATALOG: dict[str, dict[str, object]] = {
    "base": {"depth": 0, "required_keys": ("case_id",)},
    "static_0": {"depth": 0, "required_keys": ("case_id",)},
    "static_cb_0": {"depth": 0, "required_keys": ("case_id",)},
    "applprev_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "applprev_2": {"depth": 2, "required_keys": ("case_id", "num_group1", "num_group2")},
    "credit_bureau_a_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "credit_bureau_a_2": {"depth": 2, "required_keys": ("case_id", "num_group1", "num_group2")},
    "credit_bureau_b_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "credit_bureau_b_2": {"depth": 2, "required_keys": ("case_id", "num_group1", "num_group2")},
    "deposit_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "debitcard_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "other_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "person_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "person_2": {"depth": 2, "required_keys": ("case_id", "num_group1", "num_group2")},
    "tax_registry_a_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "tax_registry_b_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
    "tax_registry_c_1": {"depth": 1, "required_keys": ("case_id", "num_group1")},
}

KNOWN_TABLES = sorted(TABLE_CATALOG.keys(), key=len, reverse=True)

# Versioned expected source inventories (Home Credit 2024 Official Kaggle Parquet distribution)
# Strictly distinguishes raw Kaggle competition splits ('train' / 'test') from internal downstream temporal splits.
EXPECTED_TRAIN_PARTITIONS_V1: dict[str, list[str]] = {
    "base": ["train_base.parquet"],
    "static_0": ["train_static_0_0.parquet", "train_static_0_1.parquet"],
    "static_cb_0": ["train_static_cb_0.parquet"],
    "applprev_1": ["train_applprev_1_0.parquet", "train_applprev_1_1.parquet"],
    "applprev_2": ["train_applprev_2.parquet"],
    "credit_bureau_a_1": [f"train_credit_bureau_a_1_{i}.parquet" for i in range(4)],
    "credit_bureau_a_2": [f"train_credit_bureau_a_2_{i}.parquet" for i in range(11)],
    "credit_bureau_b_1": ["train_credit_bureau_b_1.parquet"],
    "credit_bureau_b_2": ["train_credit_bureau_b_2.parquet"],
    "deposit_1": ["train_deposit_1.parquet"],
    "debitcard_1": ["train_debitcard_1.parquet"],
    "other_1": ["train_other_1.parquet"],
    "person_1": ["train_person_1.parquet"],
    "person_2": ["train_person_2.parquet"],
    "tax_registry_a_1": ["train_tax_registry_a_1.parquet"],
    "tax_registry_b_1": ["train_tax_registry_b_1.parquet"],
    "tax_registry_c_1": ["train_tax_registry_c_1.parquet"],
}

EXPECTED_TEST_PARTITIONS_V1: dict[str, list[str]] = {
    "base": ["test_base.parquet"],
    "static_0": ["test_static_0_0.parquet", "test_static_0_1.parquet", "test_static_0_2.parquet"],
    "static_cb_0": ["test_static_cb_0.parquet"],
    "applprev_1": ["test_applprev_1_0.parquet", "test_applprev_1_1.parquet", "test_applprev_1_2.parquet"],
    "applprev_2": ["test_applprev_2.parquet"],
    "credit_bureau_a_1": [f"test_credit_bureau_a_1_{i}.parquet" for i in range(4)],
    "credit_bureau_a_2": [f"test_credit_bureau_a_2_{i}.parquet" for i in range(12)],
    "credit_bureau_b_1": ["test_credit_bureau_b_1.parquet"],
    "credit_bureau_b_2": ["test_credit_bureau_b_2.parquet"],
    "deposit_1": ["test_deposit_1.parquet"],
    "debitcard_1": ["test_debitcard_1.parquet"],
    "other_1": ["test_other_1.parquet"],
    "person_1": ["test_person_1.parquet"],
    "person_2": ["test_person_2.parquet"],
    "tax_registry_a_1": ["test_tax_registry_a_1.parquet"],
    "tax_registry_b_1": ["test_tax_registry_b_1.parquet"],
    "tax_registry_c_1": ["test_tax_registry_c_1.parquet"],
}


@dataclass(frozen=True)
class SourceFileInfo:
    """Metadata describing a single Home Credit data file."""

    filename: str
    source_path: Path
    split: str  # 'train' | 'test' (Kaggle raw source split)
    table_name: str
    depth: int  # 0, 1, 2
    partition: int  # 0, 1, 2...
    is_zip: bool
    inner_filename: str
    destination_filename: str
    container_path: Path | None = None

    @property
    def required_keys(self) -> tuple[str, ...]:
        info = TABLE_CATALOG.get(self.table_name, {})
        keys = info.get("required_keys", ("case_id",))
        return tuple(keys)  # type: ignore[return-value]


def parse_source_filename(
    path: Path | str,
    container_path: Path | None = None,
    inner_name: str | None = None,
) -> SourceFileInfo | None:
    """Parse a Home Credit landing filename into structured metadata."""
    raw_str = inner_name if inner_name else (Path(path).name)
    is_zip = False
    clean = Path(raw_str).name

    if clean.endswith(".zip"):
        clean = clean[:-4]
        is_zip = True

    if not clean.endswith(".parquet"):
        return None

    stem = clean[:-8]
    parts = stem.split("_", 1)
    if len(parts) != 2:
        return None

    split, rest = parts
    if split not in ("train", "test"):
        return None

    matched_table = None
    for t in KNOWN_TABLES:
        if rest == t or rest.startswith(t + "_"):
            matched_table = t
            break

    if not matched_table:
        return None

    partition = 0
    remainder = rest[len(matched_table) :]
    if remainder.startswith("_") and remainder[1:].isdigit():
        partition = int(remainder[1:])

    info = TABLE_CATALOG[matched_table]
    depth = int(info["depth"])  # type: ignore[arg-type]
    actual_inner = inner_name if inner_name else (clean if is_zip else raw_str)
    destination_filename = clean

    p = Path(path)
    return SourceFileInfo(
        filename=p.name if not inner_name else f"{p.name}:{inner_name}",
        source_path=p,
        split=split,
        table_name=matched_table,
        depth=depth,
        partition=partition,
        is_zip=is_zip or (container_path is not None),
        inner_filename=actual_inner,
        destination_filename=destination_filename,
        container_path=container_path,
    )


def check_source_inventory_completeness(
    discovered_sources: Sequence[SourceFileInfo],
    split: str = "train",
) -> dict[str, Any]:
    """Check inventory completeness against versioned contract (EXPECTED_*_PARTITIONS_V1)."""
    expected_map = EXPECTED_TRAIN_PARTITIONS_V1 if split == "train" else EXPECTED_TEST_PARTITIONS_V1
    all_expected_files: set[str] = set()
    for parts in expected_map.values():
        all_expected_files.update(parts)

    discovered_by_dest = {s.destination_filename: s for s in discovered_sources if s.split == split}
    discovered_files = set(discovered_by_dest.keys())

    missing_files = sorted(all_expected_files - discovered_files)
    extra_files = sorted(discovered_files - all_expected_files)

    missing_tables: list[str] = []
    for tbl, parts in expected_map.items():
        if not any(p in discovered_files for p in parts):
            missing_tables.append(tbl)

    return {
        "split": split,
        "is_complete": len(missing_files) == 0,
        "expected_count": len(all_expected_files),
        "discovered_count": len(discovered_files),
        "missing_count": len(missing_files),
        "missing_files": missing_files,
        "missing_tables": sorted(missing_tables),
        "extra_files": extra_files,
    }


import hashlib

class IngestionError(Exception):
    """Base class for ingestion pipeline errors."""


class ChecksumCollisionError(IngestionError):
    """Raised when destination exists with differing checksum or duplicate sources conflict."""


def get_source_payload_sha(source: SourceFileInfo) -> str | None:
    """Compute SHA256 of the uncompressed parquet payload from loose or zipped source."""
    try:
        if source.is_zip:
            if zipfile.is_zipfile(source.source_path):
                with zipfile.ZipFile(source.source_path, "r") as zf:
                    with zf.open(source.inner_filename) as zstream:
                        h = hashlib.sha256()
                        while chunk := zstream.read(4 * 1024 * 1024):
                            h.update(chunk)
                        return h.hexdigest()
            else:
                # Fallback for dummy/mock test files where raw bytes represent the payload
                h = hashlib.sha256()
                with open(source.source_path, "rb") as stream:
                    while chunk := stream.read(4 * 1024 * 1024):
                        h.update(chunk)
                return h.hexdigest()
        else:
            h = hashlib.sha256()
            with open(source.source_path, "rb") as stream:
                while chunk := stream.read(4 * 1024 * 1024):
                    h.update(chunk)
            return h.hexdigest()
    except Exception:
        return None


def discover_landing_sources(
    landing_dir: Path | str,
    table_filter: str | Sequence[str] | None = None,
) -> list[SourceFileInfo]:
    """Scan a landing directory and discover all eligible Home Credit source files.

    Supports:
    - Loose .parquet files
    - Single-member .parquet.zip files
    - Multi-file container ZIP archives (e.g. home-credit-credit-risk-model-stability.zip)
    - Deduplicates .parquet and .parquet.zip representing the same logical payload (M02).
    - Detects and rejects conflicting sources representing the same logical destination with differing checksums.
    """
    landing_path = Path(landing_dir).resolve()
    if not landing_path.exists():
        raise FileNotFoundError(f"Landing directory does not exist: {landing_path}")

    filters = set()
    if table_filter:
        if isinstance(table_filter, str):
            filters.add(table_filter)
        else:
            filters.update(table_filter)

    # Collect candidates by destination filename with priority:
    # Priority: loose .parquet (rank 3) > direct .parquet.zip (rank 2) > container member (rank 1)
    candidates: dict[str, tuple[int, SourceFileInfo, str | None]] = {}

    def consider_candidate(source: SourceFileInfo, rank: int) -> None:
        dest = source.destination_filename
        if filters:
            stem = dest.replace(".parquet", "")
            normalized_filters = {f.replace(".parquet.zip", ".parquet") for f in filters} | filters
            if (
                source.table_name not in filters
                and stem not in filters
                and source.filename not in filters
                and dest not in filters
                and dest not in normalized_filters
            ):
                return

        if dest in candidates:
            existing_rank, existing_source, existing_sha = candidates[dest]
            if existing_sha is None:
                existing_sha = get_source_payload_sha(existing_source)
                candidates[dest] = (existing_rank, existing_source, existing_sha)
            source_sha = get_source_payload_sha(source)
            if existing_sha is None or source_sha is None or existing_sha != source_sha:
                raise ChecksumCollisionError(
                    f"Conflicting landing sources for destination '{dest}' have differing or unverified checksums. "
                    f"Source 1: {existing_source.filename} ({existing_sha[:16] if existing_sha else 'unreadable'}), "
                    f"Source 2: {source.filename} ({source_sha[:16] if source_sha else 'unreadable'})"
                )
            if rank > existing_rank:
                candidates[dest] = (rank, source, existing_sha)
        else:
            candidates[dest] = (rank, source, None)

    # 1. Direct files in landing_path
    for path in sorted(landing_path.glob("*.parquet")):
        parsed = parse_source_filename(path)
        if parsed is not None:
            consider_candidate(parsed, rank=3)

    for path in sorted(landing_path.glob("*.parquet.zip")):
        parsed = parse_source_filename(path)
        if parsed is not None:
            consider_candidate(parsed, rank=2)

    # 2. Inspect ZIP archives (including large competition container ZIPs)
    for zip_path in sorted(landing_path.glob("*.zip")):
        if zip_path.name.endswith(".parquet.zip"):
            continue  # Already handled as direct parquet zip
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    if member.endswith(".parquet"):
                        base_name = Path(member).name
                        parsed = parse_source_filename(zip_path, container_path=zip_path, inner_name=member)
                        if parsed is not None:
                            consider_candidate(parsed, rank=1)
        except (ChecksumCollisionError, IngestionError):
            raise
        except Exception as exc:
            logger.warning(f"Could not read zip archive {zip_path}: {exc}")

    results = [entry[1] for entry in candidates.values()]
    # Deterministic sorting
    results.sort(key=lambda s: (s.table_name, s.split, s.partition, s.destination_filename))
    return results
