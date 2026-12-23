"""Bronze Ingestion Pipeline for Home Credit 2024."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import uuid
import zipfile

from credit_risk.common.storage import PROJECT_ROOT, StorageResolver, get_resolver
from credit_risk.ingestion.discovery import (
    EXPECTED_TRAIN_PARTITIONS_V1,
    ChecksumCollisionError,
    IngestionError,
    SourceFileInfo,
    discover_landing_sources,
)
from credit_risk.ingestion.validation import (
    compute_file_sha256,
    validate_parquet_file,
)
from credit_risk.ingestion.verification import (
    CommitState,
    verify_bronze_commit,
)

logger = logging.getLogger(__name__)

# Absolute train perimeter: the only destinations Bronze may ever receive (TEST data is never ingested).
ALL_TRAIN_DESTINATIONS = {f for parts in EXPECTED_TRAIN_PARTITIONS_V1.values() for f in parts}


class ImmutableCommitError(IngestionError):
    """Raised when attempting to overwrite or re-ingest an already COMMITTED batch."""



class SchemaValidationError(IngestionError):
    """Raised when Parquet schema violates declared contract."""


class CorruptParquetError(IngestionError):
    """Raised when Parquet file footer cannot be parsed."""


@dataclass
class FileIngestionRecord:
    filename: str
    source_path: str
    bronze_path: str
    source_table: str
    split: str
    depth: int
    partition: int
    sha256: str
    size_bytes: int
    row_count: int
    column_count: int
    schema_fingerprint: str
    schema: list[tuple[str, str]]
    status: str  # 'INGESTED' | 'SKIPPED_IDENTICAL' | 'FAILED' | 'PENDING'
    container_sha256: str | None = None
    error: str | None = None


@dataclass
class BatchIngestionResult:
    batch_id: str
    status: str  # 'SUCCESS' | 'FAILED' | 'PARTIAL' | 'DRY_RUN'
    source_dataset: str
    ingestion_timestamp_utc: str
    manifest_version: str
    dry_run: bool
    total_files: int
    ingested_count: int
    skipped_count: int
    failed_count: int
    total_bytes: int
    total_rows: int
    files: dict[str, dict[str, object]]
    manifest_path: str | None = None
    success_marker_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class BronzeIngestionPipeline:
    """Manages memory-safe, byte-preserving raw Parquet ingestion into Bronze layer."""

    MANIFEST_VERSION = "1.0"
    SOURCE_DATASET = "home_credit_2024"

    def __init__(
        self,
        resolver: StorageResolver | None = None,
        landing_dir: Path | str | None = None,
        bronze_dir: Path | str | None = None,
        metadata_dir: Path | str | None = None,
        temp_dir: Path | str | None = None,
    ) -> None:
        self.resolver = resolver or get_resolver()
        self.landing_dir = (
            Path(landing_dir).resolve()
            if landing_dir
            else self.resolver.get_layer("landing")
        )
        self.bronze_dir = (
            Path(bronze_dir).resolve()
            if bronze_dir
            else self.resolver.get_layer("bronze")
        )
        self.metadata_dir = (
            Path(metadata_dir).resolve()
            if metadata_dir
            else self.resolver.get_layer("metadata_manifests") / "bronze_ingestion"
        )
        self.temp_dir = (
            Path(temp_dir).resolve()
            if temp_dir
            else self.resolver.get_layer("runtime_temp") / "ingestion_staging"
        )

    def _generate_batch_id(self) -> str:
        now_str = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        short_id = uuid.uuid4().hex[:8]
        return f"BRONZE_{now_str}_{short_id}"

    def _relative_to_root(self, path: Path) -> str:
        try:
            return path.relative_to(self.resolver.data_root).as_posix()
        except ValueError:
            try:
                return path.relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                return str(path)

    def ingest_batch(
        self,
        batch_id: str | None = None,
        table_filter: str | list[str] | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> BatchIngestionResult:
        """Execute a full or filtered ingestion batch from landing to Bronze."""
        active_batch_id = batch_id or self._generate_batch_id()
        now_utc = datetime.now(timezone.utc).isoformat()
        batch_meta_dir = self.metadata_dir / active_batch_id
        manifest_path = batch_meta_dir / "manifest.json"

        # H02: Enforce immutability of already COMMITTED batches
        if batch_meta_dir.exists():
            v_res = verify_bronze_commit(
                batch_meta_dir,
                bronze_dir=self.bronze_dir,
                metadata_dir=self.metadata_dir,
                check_payload_integrity=False,
            )
            if v_res.state == CommitState.COMMITTED:
                raise ImmutableCommitError(
                    f"Batch '{active_batch_id}' is already COMMITTED and immutable. Overwriting is forbidden."
                )

        # Determine expected destinations based on scope contract (H05)
        if table_filter is None:
            scope = "FULL_DATASET"
            expected_destinations = {f for parts in EXPECTED_TRAIN_PARTITIONS_V1.values() for f in parts}
        elif isinstance(table_filter, (list, tuple, set)):
            scope = "EXPLICIT_BATCH"
            expected_destinations = {f.replace(".parquet.zip", ".parquet") for f in table_filter}
        elif isinstance(table_filter, str):
            if table_filter.endswith(".parquet") or table_filter.endswith(".parquet.zip"):
                scope = "EXPLICIT_BATCH"
                expected_destinations = {table_filter.replace(".parquet.zip", ".parquet")}
            elif table_filter in EXPECTED_TRAIN_PARTITIONS_V1:
                scope = "SINGLE_TABLE"
                expected_destinations = set(EXPECTED_TRAIN_PARTITIONS_V1[table_filter])
            elif table_filter.removeprefix("train_") in EXPECTED_TRAIN_PARTITIONS_V1:
                scope = "SINGLE_TABLE"
                expected_destinations = set(EXPECTED_TRAIN_PARTITIONS_V1[table_filter.removeprefix("train_")])
            else:
                matched = next(
                    (t for t in EXPECTED_TRAIN_PARTITIONS_V1 if table_filter in (t, f"train_{t}") or table_filter.startswith(t + "_")),
                    None,
                )
                if matched:
                    scope = "SINGLE_TABLE"
                    expected_destinations = set(EXPECTED_TRAIN_PARTITIONS_V1[matched])
                else:
                    scope = "EXPLICIT_BATCH"
                    expected_destinations = {table_filter.replace(".parquet.zip", ".parquet")}
        else:
            scope = "UNKNOWN"
            expected_destinations = set()

        # Discover source files
        sources = discover_landing_sources(self.landing_dir, table_filter=table_filter)
        # Fail-closed TEST perimeter: runs unconditionally for every scope, before any completeness
        # check or file processing, so a leaked TEST/unapproved source can never reach Bronze.
        leaked = [
            s.filename for s in sources
            if s.split != "train" or s.destination_filename not in ALL_TRAIN_DESTINATIONS
        ]
        if leaked:
            raise IngestionError(f"CRITICAL: Unapproved/TEST sources detected and blocked: {leaked}")
        discovered_destinations = {s.destination_filename for s in sources}
        missing_destinations = expected_destinations - discovered_destinations

        if scope == "EXPLICIT_BATCH":
            # Explicit batch declares canonical destinations; accepts valid source mapping (.parquet, .parquet.zip, container)
            # Rejects if no valid discovered source maps to the declared destination
            declared_files = set(table_filter) if isinstance(table_filter, (list, tuple, set)) else {table_filter}
            for decl in declared_files:
                target_dest = decl.replace(".parquet.zip", ".parquet")
                matching = [s for s in sources if s.destination_filename == target_dest or s.filename == decl]
                if not matching:
                    raise IngestionError(
                        f"Explicit batch mapping error: declared destination '{decl}' has no valid source discovered in landing."
                    )

        if missing_destinations or not sources:
            raise IngestionError(
                f"Scope '{scope}' completeness check failed: missing expected partitions {sorted(missing_destinations)}"
            )

        file_records: dict[str, FileIngestionRecord] = {}
        ingested_count = 0
        skipped_count = 0
        failed_count = 0
        total_bytes = 0
        total_rows = 0

        self.bronze_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = self.temp_dir / active_batch_id
        if not dry_run:
            staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            for source in sources:
                rec = self._process_single_file(
                    source=source,
                    batch_id=active_batch_id,
                    staging_dir=staging_dir,
                    dry_run=dry_run,
                    force=force,
                )
                file_records[rec.filename] = rec
                if rec.status == "INGESTED":
                    ingested_count += 1
                    total_bytes += rec.size_bytes
                    total_rows += rec.row_count
                elif rec.status == "SKIPPED_IDENTICAL":
                    skipped_count += 1
                    total_bytes += rec.size_bytes
                    total_rows += rec.row_count
                elif rec.status == "FAILED":
                    failed_count += 1

            if failed_count == 0:
                final_status = "DRY_RUN" if dry_run else "SUCCESS"
            elif ingested_count > 0 or skipped_count > 0:
                final_status = "PARTIAL"
            else:
                final_status = "FAILED"

            # Post-check: ensure all files declared successful in Bronze actually exist and match hash
            if not dry_run and final_status == "SUCCESS":
                for rec in file_records.values():
                    dest_file = self.bronze_dir / Path(rec.bronze_path).name
                    if not dest_file.exists() or compute_file_sha256(dest_file) != rec.sha256:
                        final_status = "FAILED"
                        break

            batch_result = BatchIngestionResult(
                batch_id=active_batch_id,
                status=final_status,
                source_dataset=self.SOURCE_DATASET,
                ingestion_timestamp_utc=now_utc,
                manifest_version=self.MANIFEST_VERSION,
                dry_run=dry_run,
                total_files=len(sources),
                ingested_count=ingested_count,
                skipped_count=skipped_count,
                failed_count=failed_count,
                total_bytes=total_bytes,
                total_rows=total_rows,
                files={k: asdict(v) for k, v in file_records.items()},
                manifest_path=str(manifest_path) if not dry_run else None,
            )

            # Persist batch manifest atomically
            if not dry_run:
                batch_meta_dir.mkdir(parents=True, exist_ok=True)
                tmp_manifest = manifest_path.with_name(manifest_path.name + f".tmp.{uuid.uuid4().hex[:6]}")
                with open(tmp_manifest, "w", encoding="utf-8") as stream:
                    json.dump(batch_result.to_dict(), stream, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(tmp_manifest, manifest_path)

                # Write _SUCCESS marker only if 100% SUCCESS
                if final_status == "SUCCESS":
                    success_marker = batch_meta_dir / "_SUCCESS"
                    tmp_marker = success_marker.with_name(success_marker.name + f".tmp.{uuid.uuid4().hex[:6]}")
                    manifest_hash = compute_file_sha256(manifest_path)
                    with open(tmp_marker, "w", encoding="utf-8") as stream:
                        json.dump(
                            {
                                "batch_id": active_batch_id,
                                "status": "SUCCESS",
                                "manifest_sha256": manifest_hash,
                                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                "files_verified": len(sources),
                            },
                            stream,
                            indent=2,
                        )
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(tmp_marker, success_marker)
                    batch_result.success_marker_path = str(success_marker)

            return batch_result

        finally:
            # Clean up temporary staging directory
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    def _process_single_file(
        self,
        source: SourceFileInfo,
        batch_id: str,
        staging_dir: Path,
        dry_run: bool,
        force: bool,
    ) -> FileIngestionRecord:
        """Process, validate and ingest a single landing source file."""
        src_path = source.source_path
        dest_filename = source.destination_filename
        dest_path = self.bronze_dir / dest_filename

        bronze_rel = self._relative_to_root(dest_path)
        source_rel = self._relative_to_root(src_path)

        # Check source validity
        if not src_path.exists() or src_path.stat().st_size == 0:
            return FileIngestionRecord(
                filename=source.filename,
                source_path=source_rel,
                bronze_path=bronze_rel,
                source_table=source.table_name,
                split=source.split,
                depth=source.depth,
                partition=source.partition,
                sha256="",
                size_bytes=0,
                row_count=0,
                column_count=0,
                schema_fingerprint="",
                schema=[],
                status="FAILED",
                error=f"Source file missing or 0 bytes: {src_path}",
            )

        container_sha256 = compute_file_sha256(src_path) if source.is_zip else None
        staging_file = staging_dir / dest_filename

        try:
            # Handle dry run for ZIP without staging file (M04)
            if dry_run and source.is_zip:
                with zipfile.ZipFile(src_path, "r") as zf:
                    if source.inner_filename not in zf.namelist():
                        raise IngestionError(
                            f"Zip {src_path.name} does not contain expected member {source.inner_filename}"
                        )
                    # Compute hash by streaming zip
                    h = hashlib.sha256()
                    size = 0
                    with zf.open(source.inner_filename) as zstream:
                        while chunk := zstream.read(4 * 1024 * 1024):
                            h.update(chunk)
                            size += len(chunk)
                    payload_sha256 = h.hexdigest()
                    payload_size = size

                    # Validate parquet using streaming file-like object directly
                    with zf.open(source.inner_filename) as zfile:
                        validation = validate_parquet_file(
                            zfile,
                            expected_info=source,
                            verify_data_pages=True,
                        )

                if not validation.is_valid:
                    return FileIngestionRecord(
                        filename=source.filename,
                        source_path=source_rel,
                        bronze_path=bronze_rel,
                        source_table=source.table_name,
                        split=source.split,
                        depth=source.depth,
                        partition=source.partition,
                        sha256=payload_sha256,
                        size_bytes=payload_size,
                        row_count=validation.num_rows,
                        column_count=validation.num_columns,
                        schema_fingerprint=validation.schema_fingerprint,
                        schema=validation.schema_list,
                        status="FAILED",
                        container_sha256=container_sha256,
                        error=validation.error,
                    )

                # Check collision in bronze
                if dest_path.exists():
                    existing_sha256 = compute_file_sha256(dest_path)
                    existing_size = dest_path.stat().st_size
                    if existing_sha256 == payload_sha256 and existing_size == payload_size:
                        return FileIngestionRecord(
                            filename=source.filename,
                            source_path=source_rel,
                            bronze_path=bronze_rel,
                            source_table=source.table_name,
                            split=source.split,
                            depth=source.depth,
                            partition=source.partition,
                            sha256=existing_sha256,
                            size_bytes=existing_size,
                            row_count=validation.num_rows,
                            column_count=validation.num_columns,
                            schema_fingerprint=validation.schema_fingerprint,
                            schema=validation.schema_list,
                            status="SKIPPED_IDENTICAL",
                            container_sha256=container_sha256,
                            error=None,
                        )
                    else:
                        return FileIngestionRecord(
                            filename=source.filename,
                            source_path=source_rel,
                            bronze_path=bronze_rel,
                            source_table=source.table_name,
                            split=source.split,
                            depth=source.depth,
                            partition=source.partition,
                            sha256=payload_sha256,
                            size_bytes=payload_size,
                            row_count=validation.num_rows,
                            column_count=validation.num_columns,
                            schema_fingerprint=validation.schema_fingerprint,
                            schema=validation.schema_list,
                            status="FAILED",
                            container_sha256=container_sha256,
                            error=(
                                f"Collision: destination exists with differing checksum. "
                                f"Existing: {existing_sha256[:16]}, New: {payload_sha256[:16]}"
                            ),
                        )

                return FileIngestionRecord(
                    filename=source.filename,
                    source_path=source_rel,
                    bronze_path=bronze_rel,
                    source_table=source.table_name,
                    split=source.split,
                    depth=source.depth,
                    partition=source.partition,
                    sha256=payload_sha256,
                    size_bytes=payload_size,
                    row_count=validation.num_rows,
                    column_count=validation.num_columns,
                    schema_fingerprint=validation.schema_fingerprint,
                    schema=validation.schema_list,
                    status="PENDING",
                    container_sha256=container_sha256,
                    error=None,
                )

            # Normal path or non-zip dry-run
            if source.is_zip:
                # Extract single member to staging
                with zipfile.ZipFile(src_path, "r") as zf:
                    if source.inner_filename not in zf.namelist():
                        raise IngestionError(
                            f"Zip {src_path.name} does not contain expected member {source.inner_filename}"
                        )
                    with zf.open(source.inner_filename) as zstream, open(staging_file, "wb") as out_stream:
                        shutil.copyfileobj(zstream, out_stream, 4 * 1024 * 1024)
                        out_stream.flush()
                        os.fsync(out_stream.fileno())
                source_for_validation = staging_file
            else:
                source_for_validation = src_path

            # Compute SHA256 and size of the uncompressed Parquet payload
            payload_sha256 = compute_file_sha256(source_for_validation)
            payload_size = source_for_validation.stat().st_size

            # H04: Validate Parquet footer, schema AND data pages (verify_data_pages=True)
            validation = validate_parquet_file(
                source_for_validation,
                expected_info=source,
                verify_data_pages=True,
            )
            if not validation.is_valid:
                return FileIngestionRecord(
                    filename=source.filename,
                    source_path=source_rel,
                    bronze_path=bronze_rel,
                    source_table=source.table_name,
                    split=source.split,
                    depth=source.depth,
                    partition=source.partition,
                    sha256=payload_sha256,
                    size_bytes=payload_size,
                    row_count=validation.num_rows,
                    column_count=validation.num_columns,
                    schema_fingerprint=validation.schema_fingerprint,
                    schema=validation.schema_list,
                    status="FAILED",
                    container_sha256=container_sha256,
                    error=validation.error,
                )

            # H02: Check destination collision or idempotent presence
            # Differing checksum must NEVER be overwritten, even with force=True!
            if dest_path.exists():
                existing_sha256 = compute_file_sha256(dest_path)
                existing_size = dest_path.stat().st_size
                if existing_sha256 == payload_sha256 and existing_size == payload_size:
                    # Idempotent match: exactly identical content already present
                    return FileIngestionRecord(
                        filename=source.filename,
                        source_path=source_rel,
                        bronze_path=bronze_rel,
                        source_table=source.table_name,
                        split=source.split,
                        depth=source.depth,
                        partition=source.partition,
                        sha256=existing_sha256,
                        size_bytes=existing_size,
                        row_count=validation.num_rows,
                        column_count=validation.num_columns,
                        schema_fingerprint=validation.schema_fingerprint,
                        schema=validation.schema_list,
                        status="SKIPPED_IDENTICAL",
                        container_sha256=container_sha256,
                        error=None,
                    )
                else:
                    # Collision: same name, different contents!
                    return FileIngestionRecord(
                        filename=source.filename,
                        source_path=source_rel,
                        bronze_path=bronze_rel,
                        source_table=source.table_name,
                        split=source.split,
                        depth=source.depth,
                        partition=source.partition,
                        sha256=payload_sha256,
                        size_bytes=payload_size,
                        row_count=validation.num_rows,
                        column_count=validation.num_columns,
                        schema_fingerprint=validation.schema_fingerprint,
                        schema=validation.schema_list,
                        status="FAILED",
                        container_sha256=container_sha256,
                        error=(
                            f"Collision: destination exists with differing checksum. "
                            f"Existing: {existing_sha256[:16]}, New: {payload_sha256[:16]}. "
                            f"Canonical Bronze cannot be overwritten."
                        ),
                    )

            if dry_run:
                return FileIngestionRecord(
                    filename=source.filename,
                    source_path=source_rel,
                    bronze_path=bronze_rel,
                    source_table=source.table_name,
                    split=source.split,
                    depth=source.depth,
                    partition=source.partition,
                    sha256=payload_sha256,
                    size_bytes=payload_size,
                    row_count=validation.num_rows,
                    column_count=validation.num_columns,
                    schema_fingerprint=validation.schema_fingerprint,
                    schema=validation.schema_list,
                    status="PENDING",
                    container_sha256=container_sha256,
                    error=None,
                )

            # Atomic copy to destination
            if not source.is_zip:
                with open(src_path, "rb") as in_stream, open(staging_file, "wb") as out_stream:
                    shutil.copyfileobj(in_stream, out_stream, 4 * 1024 * 1024)
                    out_stream.flush()
                    os.fsync(out_stream.fileno())

            # Verify staging copy
            assert compute_file_sha256(staging_file) == payload_sha256
            assert staging_file.stat().st_size == payload_size

            # Atomic move from staging to final bronze location
            dest_tmp = dest_path.with_name(dest_path.name + f".tmp.{batch_id}.{uuid.uuid4().hex[:6]}")
            shutil.copy2(staging_file, dest_tmp)

            # Exclusive atomic publication (fails on Windows / NTFS if dest_path already exists without overwriting)
            try:
                os.rename(dest_tmp, dest_path)
            except FileExistsError:
                dest_tmp.unlink(missing_ok=True)
                existing_sha = compute_file_sha256(dest_path)
                if existing_sha != payload_sha256:
                    raise ChecksumCollisionError(
                        f"Concurrent race detected: canonical destination '{dest_path.name}' was published "
                        f"by another writer with differing checksum. Existing canonical Bronze bytes survive."
                    )
                else:
                    return FileIngestionRecord(
                        filename=source.filename,
                        source_path=source_rel,
                        bronze_path=bronze_rel,
                        source_table=source.table_name,
                        split=source.split,
                        depth=source.depth,
                        partition=source.partition,
                        sha256=existing_sha,
                        size_bytes=dest_path.stat().st_size,
                        row_count=validation.num_rows,
                        column_count=validation.num_columns,
                        schema_fingerprint=validation.schema_fingerprint,
                        schema=validation.schema_list,
                        status="SKIPPED_IDENTICAL",
                        container_sha256=container_sha256,
                        error=None,
                    )

            # Verify destination integrity after copy (H04)
            dest_sha = compute_file_sha256(dest_path)
            if dest_sha != payload_sha256:
                dest_path.unlink(missing_ok=True)
                return FileIngestionRecord(
                    filename=source.filename,
                    source_path=source_rel,
                    bronze_path=bronze_rel,
                    source_table=source.table_name,
                    split=source.split,
                    depth=source.depth,
                    partition=source.partition,
                    sha256=payload_sha256,
                    size_bytes=payload_size,
                    row_count=validation.num_rows,
                    column_count=validation.num_columns,
                    schema_fingerprint=validation.schema_fingerprint,
                    schema=validation.schema_list,
                    status="FAILED",
                    container_sha256=container_sha256,
                    error=f"Destination corruption after copy: expected {payload_sha256}, got {dest_sha}",
                )

            return FileIngestionRecord(
                filename=source.filename,
                source_path=source_rel,
                bronze_path=bronze_rel,
                source_table=source.table_name,
                split=source.split,
                depth=source.depth,
                partition=source.partition,
                sha256=payload_sha256,
                size_bytes=payload_size,
                row_count=validation.num_rows,
                column_count=validation.num_columns,
                schema_fingerprint=validation.schema_fingerprint,
                schema=validation.schema_list,
                status="INGESTED",
                container_sha256=container_sha256,
                error=None,
            )

        except Exception as exc:
            logger.error(f"Error processing {source.filename}: {exc}")
            return FileIngestionRecord(
                filename=source.filename,
                source_path=source_rel,
                bronze_path=bronze_rel,
                source_table=source.table_name,
                split=source.split,
                depth=source.depth,
                partition=source.partition,
                sha256="",
                size_bytes=0,
                row_count=0,
                column_count=0,
                schema_fingerprint="",
                schema=[],
                status="FAILED",
                container_sha256=container_sha256,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if staging_file.exists():
                try:
                    staging_file.unlink()
                except OSError:
                    pass

    def retry_batch(self, batch_id: str, dry_run: bool = False) -> BatchIngestionResult:
        """Retry a previously failed or partial batch, preserving full inventory and lineage (H03)."""
        batch_dir = self.metadata_dir / batch_id
        manifest_path = batch_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found for batch '{batch_id}' at: {manifest_path}")

        # If already committed, return existing manifest without mutating
        v_res = verify_bronze_commit(
            batch_dir,
            bronze_dir=self.bronze_dir,
            metadata_dir=self.metadata_dir,
        )
        if v_res.state == CommitState.COMMITTED:
            logger.info(f"Batch '{batch_id}' is already COMMITTED. Returning manifest.")
            with open(manifest_path, "r", encoding="utf-8") as f:
                old_manifest = json.load(f)
            return BatchIngestionResult(**old_manifest)

        if v_res.state == CommitState.CORRUPTED:
            raise IngestionError(
                f"Cannot retry corrupted batch '{batch_id}': integrity verification failed ({v_res.error}). "
                f"Corrupted batches cannot be retried or resealed."
            )

        with open(manifest_path, "r", encoding="utf-8") as f:
            old_manifest = json.load(f)

        old_files = old_manifest.get("files", {})
        if not old_files:
            raise IngestionError(f"Cannot retry batch '{batch_id}': old manifest has no files recorded.")

        # Invalidate any stale _SUCCESS marker before starting retry ONLY IF NOT DRY RUN
        marker_path = batch_dir / "_SUCCESS"
        if not dry_run and marker_path.exists():
            marker_path.unlink()

        # Separate files: preserved successful records vs files to retry
        final_file_records: dict[str, FileIngestionRecord] = {}
        files_to_retry: set[str] = set()

        for fname, finfo in old_files.items():
            status = finfo.get("status")
            dest_filename = finfo.get("destination_filename") or Path(finfo.get("bronze_path", fname)).name
            dest_file = self.bronze_dir / dest_filename
            expected_sha = finfo.get("sha256")

            # Check if file is already validly in bronze
            if (
                status in ("INGESTED", "SKIPPED_IDENTICAL")
                and dest_file.exists()
                and compute_file_sha256(dest_file) == expected_sha
            ):
                final_file_records[fname] = FileIngestionRecord(
                    filename=finfo["filename"],
                    source_path=finfo["source_path"],
                    bronze_path=finfo["bronze_path"],
                    source_table=finfo["source_table"],
                    split=finfo["split"],
                    depth=finfo["depth"],
                    partition=finfo["partition"],
                    sha256=finfo["sha256"],
                    size_bytes=finfo["size_bytes"],
                    row_count=finfo["row_count"],
                    column_count=finfo["column_count"],
                    schema_fingerprint=finfo["schema_fingerprint"],
                    schema=finfo["schema"],
                    status="SKIPPED_IDENTICAL" if status == "INGESTED" else status,
                    container_sha256=finfo.get("container_sha256"),
                    error=None,
                )
            else:
                files_to_retry.add(fname)
                files_to_retry.add(dest_filename)

        # Discover sources to retry
        discovered = discover_landing_sources(self.landing_dir)
        staging_dir = self.temp_dir / batch_id
        if not dry_run:
            staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            for source in discovered:
                dest_fn = source.destination_filename
                fn = source.filename
                if dest_fn in files_to_retry or fn in files_to_retry:
                    rec = self._process_single_file(
                        source=source,
                        batch_id=batch_id,
                        staging_dir=staging_dir,
                        dry_run=dry_run,
                        force=False,
                    )
                    final_file_records[rec.filename] = rec
                    files_to_retry.discard(dest_fn)
                    files_to_retry.discard(fn)

            # Any files remaining in files_to_retry that were not found in landing
            for missing_fn in list(files_to_retry):
                if missing_fn in old_files:
                    old_info = old_files[missing_fn]
                    final_file_records[missing_fn] = FileIngestionRecord(
                        filename=missing_fn,
                        source_path=old_info.get("source_path", ""),
                        bronze_path=old_info.get("bronze_path", ""),
                        source_table=old_info.get("source_table", ""),
                        split=old_info.get("split", "train"),
                        depth=old_info.get("depth", 0),
                        partition=old_info.get("partition", 0),
                        sha256="",
                        size_bytes=0,
                        row_count=0,
                        column_count=0,
                        schema_fingerprint="",
                        schema=[],
                        status="FAILED",
                        container_sha256=old_info.get("container_sha256"),
                        error="Source file not found during retry",
                    )

            # Recompute aggregated metrics across the entire preserved + retried inventory
            ingested_count = sum(1 for r in final_file_records.values() if r.status == "INGESTED")
            skipped_count = sum(1 for r in final_file_records.values() if r.status == "SKIPPED_IDENTICAL")
            failed_count = sum(1 for r in final_file_records.values() if r.status == "FAILED")
            total_bytes = sum(r.size_bytes for r in final_file_records.values() if r.status in ("INGESTED", "SKIPPED_IDENTICAL"))
            total_rows = sum(r.row_count for r in final_file_records.values() if r.status in ("INGESTED", "SKIPPED_IDENTICAL"))

            if failed_count == 0:
                final_status = "DRY_RUN" if dry_run else "SUCCESS"
            elif ingested_count > 0 or skipped_count > 0:
                final_status = "PARTIAL"
            else:
                final_status = "FAILED"

            now_utc = datetime.now(timezone.utc).isoformat()
            batch_result = BatchIngestionResult(
                batch_id=batch_id,
                status=final_status,
                source_dataset=self.SOURCE_DATASET,
                ingestion_timestamp_utc=now_utc,
                manifest_version=self.MANIFEST_VERSION,
                dry_run=dry_run,
                total_files=len(final_file_records),
                ingested_count=ingested_count,
                skipped_count=skipped_count,
                failed_count=failed_count,
                total_bytes=total_bytes,
                total_rows=total_rows,
                files={k: asdict(v) for k, v in final_file_records.items()},
                manifest_path=str(manifest_path) if not dry_run else None,
            )

            if not dry_run:
                batch_dir.mkdir(parents=True, exist_ok=True)
                tmp_manifest = manifest_path.with_name(manifest_path.name + f".tmp.{uuid.uuid4().hex[:6]}")
                with open(tmp_manifest, "w", encoding="utf-8") as stream:
                    json.dump(batch_result.to_dict(), stream, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(tmp_manifest, manifest_path)

                if final_status == "SUCCESS":
                    success_marker = batch_dir / "_SUCCESS"
                    tmp_marker = success_marker.with_name(success_marker.name + f".tmp.{uuid.uuid4().hex[:6]}")
                    manifest_hash = compute_file_sha256(manifest_path)
                    with open(tmp_marker, "w", encoding="utf-8") as stream:
                        json.dump(
                            {
                                "batch_id": batch_id,
                                "status": "SUCCESS",
                                "manifest_sha256": manifest_hash,
                                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                                "files_verified": len(final_file_records),
                            },
                            stream,
                            indent=2,
                        )
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(tmp_marker, success_marker)
                    batch_result.success_marker_path = str(success_marker)

            return batch_result

        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    def inspect_batch(self, batch_id: str) -> dict[str, object]:
        """Inspect and return the metadata and status of a batch, verified via Commit Verifier."""
        batch_dir = self.metadata_dir / batch_id
        manifest_path = batch_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found for batch '{batch_id}' at: {manifest_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)

        v_res = verify_bronze_commit(
            batch_dir,
            bronze_dir=self.bronze_dir,
            metadata_dir=self.metadata_dir,
            check_payload_integrity=True,
        )
        manifest_data["commit_state"] = v_res.state.value
        manifest_data["is_committed"] = v_res.is_valid_committed
        manifest_data["verification_error"] = v_res.error
        manifest_data["has_success_marker"] = (batch_dir / "_SUCCESS").exists()
        return manifest_data

    def list_batches(self) -> list[dict[str, object]]:
        """List all recorded ingestion batches in metadata layer with verified commit state."""
        if not self.metadata_dir.exists():
            return []

        batches = []
        for d in sorted(self.metadata_dir.iterdir()):
            if d.is_dir() and (d / "manifest.json").exists():
                try:
                    with open(d / "manifest.json", "r", encoding="utf-8") as f:
                        data = json.load(f)

                    v_res = verify_bronze_commit(
                        d,
                        bronze_dir=self.bronze_dir,
                        metadata_dir=self.metadata_dir,
                        check_payload_integrity=True,
                    )

                    batches.append(
                        {
                            "batch_id": data.get("batch_id", d.name),
                            "status": data.get("status"),
                            "commit_state": v_res.state.value,
                            "is_committed": v_res.is_valid_committed,
                            "ingestion_timestamp_utc": data.get("ingestion_timestamp_utc"),
                            "total_files": data.get("total_files"),
                            "ingested_count": data.get("ingested_count"),
                            "skipped_count": data.get("skipped_count"),
                            "failed_count": data.get("failed_count"),
                            "total_bytes": data.get("total_bytes"),
                            "total_rows": data.get("total_rows"),
                            "has_success_marker": (d / "_SUCCESS").exists(),
                        }
                    )
                except Exception as exc:
                    logger.warning(f"Could not read manifest in {d}: {exc}")
        return batches
