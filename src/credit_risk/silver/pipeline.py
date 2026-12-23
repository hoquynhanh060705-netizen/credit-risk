"""Silver Layer Pipeline and Out-of-Core Wave Orchestration Engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
from typing import Optional, Sequence

import duckdb

from credit_risk.silver.lifecycle import (
    ALL_17_TABLES,
    WAVE_TABLES,
    ReleaseManifest,
    ReleaseStatus,
    SilverLifecycleManager,
)
from credit_risk.silver.routing import SilverTableRouter
from credit_risk.silver.validation import ValidationResult
from credit_risk.silver.split_map import generate_pinned_case_split_map
from credit_risk.silver.storage import SilverStorageResolver

logger = logging.getLogger(__name__)


@dataclass
class WaveExecutionResult:
    """Result summary of a single wave execution."""

    release_id: str
    batch_id: str
    wave_name: str
    status: str
    tables_processed: list[str]
    total_source_rows: int
    accepted_rows: int
    quarantined_rows: int
    is_conserved: bool
    gate_07_passed: bool
    table_summaries: dict[str, ValidationResult] = field(default_factory=dict)


@dataclass
class FullPipelineResult:
    """End-to-end result of executing all 3 waves."""

    release_id: str
    release_status: ReleaseStatus
    wave_results: list[WaveExecutionResult]
    total_source_rows: int
    total_accepted_rows: int
    total_quarantined_rows: int
    all_conserved: bool
    all_gate_07_passed: bool


class SilverPipeline:
    """Orchestrates out-of-core streaming transformation from Bronze to Silver across 3 Waves."""

    def __init__(
        self,
        resolver: Optional[SilverStorageResolver] = None,
        memory_limit: str = "2GB",
        threads: int = 2,
    ) -> None:
        self.resolver = resolver or SilverStorageResolver()
        self.lifecycle_mgr = SilverLifecycleManager(self.resolver)
        self.router = SilverTableRouter(self.resolver)
        self.memory_limit = memory_limit
        self.threads = threads

    def _get_duckdb_session(self, batch_id: str | None = None) -> duckdb.DuckDBPyConnection:
        """Create a configured DuckDB connection adhering to resource limits and out-of-core spill."""
        con = duckdb.connect()
        try:
            con.execute(f"SET memory_limit = '{self.memory_limit}';")
            con.execute(f"SET threads = {self.threads};")
            con.execute("SET preserve_insertion_order = false;")
            if batch_id:
                spill_dir = self.resolver.get_duckdb_spill_dir(batch_id)
                con.execute(f"SET temp_directory = '{str(spill_dir.resolve()).replace(chr(92), '/')}';")
        except Exception as exc:
            logger.warning(f"Could not apply memory/spill settings to DuckDB: {exc}")
        return con

    def _find_table_shards(
        self,
        table_name: str,
        bronze_dir: Path,
        manifest_files: Optional[dict] = None,
        allow_mock_bronze: bool = False,
    ) -> list[Path]:
        """Locate exact source shards for a logical table.
        
        Enforces strict fail-closed boundary:
        - In production mode (allow_mock_bronze=False): manifest_files is strictly
          mandatory and non-empty. Shards are bound 100% to pinned Bronze manifest authority,
          rejecting and ignoring unlisted files. Fallback globbing is strictly forbidden.
        - In synthetic mock mode (allow_mock_bronze=True): allows fallback globbing only
          for isolated unit tests where no Bronze manifest exists.
        """
        if not allow_mock_bronze:
            if manifest_files is None or len(manifest_files) == 0:
                raise RuntimeError(
                    f"S_GATE_01 Fail-Closed: Pinned Bronze manifest files dictionary is required when allow_mock_bronze is False. "
                    f"Fallback globbing for table '{table_name}' is strictly forbidden."
                )
        else:
            # Environment and test-root isolation check:
            # allow_mock_bronze is strictly restricted to isolated test environments.
            from credit_risk.silver.storage import is_isolated_test_context
            if not is_isolated_test_context(bronze_dir):
                raise RuntimeError(
                    f"S_GATE_01 Security Violation: allow_mock_bronze=True is strictly forbidden "
                    f"outside an isolated test environment (path: '{bronze_dir}')."
                )

        if manifest_files:
            authorized_paths: list[Path] = []
            for file_info in manifest_files.values():
                if file_info.get("source_table") == table_name:
                    b_path_str = file_info.get("bronze_path", "")
                    fname = Path(b_path_str).name
                    target = bronze_dir / fname
                    if not target.exists():
                        raise FileNotFoundError(
                            f"S_GATE_01 Authority Violation: Authorized Bronze shard '{fname}' "
                            f"missing from '{bronze_dir}'."
                        )
                    sha_val = file_info.get("sha256")
                    if not sha_val:
                        if not allow_mock_bronze:
                            raise RuntimeError(
                                f"S_GATE_01 Authority Violation: Shard '{fname}' in Bronze manifest "
                                f"is missing mandatory sha256 checksum."
                            )
                    else:
                        from credit_risk.ingestion.verification import compute_file_sha256
                        act_sha = compute_file_sha256(target)
                        if act_sha != sha_val:
                            raise RuntimeError(
                                f"S_GATE_01 Authority Violation: Shard '{fname}' SHA256 mismatch: "
                                f"expected '{sha_val}', got '{act_sha}'."
                            )
                    authorized_paths.append(target)
            if not authorized_paths:
                raise FileNotFoundError(
                    f"No authorized Bronze shards for table '{table_name}' in pinned Bronze manifest."
                )
            authorized_paths.sort(key=lambda p: p.name)
            return authorized_paths

        # Fallback for synthetic/mock test mode ONLY when allow_mock_bronze=True
        pattern = re.compile(rf"^train_{re.escape(table_name)}(?:_[0-9]+)?\.parquet$")
        shards = [p for p in bronze_dir.glob("*.parquet") if pattern.match(p.name)]
        if not shards:
            # Check for direct naming without 'train_' prefix if applicable
            pattern_no_prefix = re.compile(rf"^{re.escape(table_name)}(?:_[0-9]+)?\.parquet$")
            shards = [p for p in bronze_dir.glob("*.parquet") if pattern_no_prefix.match(p.name)]
        if not shards:
            raise FileNotFoundError(f"No Bronze source shards found for table '{table_name}' in '{bronze_dir}'.")
        shards.sort(key=lambda p: p.name)
        return shards

    def run_wave(
        self,
        release_id: str,
        wave_name: str,
        bronze_dir: Path | str,
        batch_id: Optional[str] = None,
        bronze_batch_id: Optional[str] = None,
        bronze_manifest_sha256: Optional[str] = None,
        allow_mock_bronze: bool = False,
    ) -> WaveExecutionResult:
        """Execute a single Silver Wave (WAVE_1, WAVE_2, or WAVE_3)."""
        wave_upper = wave_name.upper()
        if wave_upper not in WAVE_TABLES:
            raise ValueError(f"Invalid wave name '{wave_name}'. Must be one of {list(WAVE_TABLES.keys())}.")

        tables = list(WAVE_TABLES[wave_upper])
        bronze_path = Path(bronze_dir).resolve()
        active_batch_id = batch_id or f"SBATCH_{wave_upper}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

        # Resolve bronze_batch_id and bronze_manifest_sha256
        resolved_bronze_batch_id = bronze_batch_id
        resolved_bronze_manifest_sha256 = bronze_manifest_sha256

        # Check existing release manifest first (read-only)
        rel = None
        try:
            rel = self.lifecycle_mgr.load_release_manifest(release_id)
            if rel.bronze_batch_id:
                if resolved_bronze_batch_id and rel.bronze_batch_id != resolved_bronze_batch_id:
                    raise RuntimeError(
                        f"S_GATE_01 Violation: Inconsistent bronze_batch_id across waves. "
                        f"Release has '{rel.bronze_batch_id}', but wave requested '{resolved_bronze_batch_id}'."
                    )
                resolved_bronze_batch_id = rel.bronze_batch_id
                resolved_bronze_manifest_sha256 = rel.bronze_manifest_sha256
        except Exception:
            rel = None

        # Preflight Check 1: Mock permission & Test-root isolation (R4-01 & R4-02)
        if allow_mock_bronze:
            from credit_risk.silver import storage
            if storage._TEST_HARNESS_ISOLATED_ROOT is None:
                raise RuntimeError(
                    "S_GATE_01 Security Violation: allow_mock_bronze=True is strictly forbidden: "
                    "no active test harness authority."
                )
            auth_root = storage._TEST_HARNESS_ISOLATED_ROOT.resolve()
            if not storage.is_isolated_test_context(auth_root):
                raise RuntimeError(
                    f"S_GATE_01 Security Violation: Active test harness root '{auth_root}' is outside isolated test context."
                )
            for root_name, path_val in [
                ("bronze_dir", bronze_path),
                ("resolver data_root", self.resolver.data_root.resolve()),
                ("resolver silver_root", self.resolver.silver_root.resolve()),
                ("resolver metadata_root", self.resolver.metadata_root.resolve()),
                ("resolver temp_root", self.resolver.temp_root.resolve()),
            ]:
                if not storage.is_isolated_test_context(path_val):
                    raise RuntimeError(
                        f"S_GATE_01 Security Violation: allow_mock_bronze=True is strictly forbidden "
                        f"when {root_name} is outside an isolated test environment ('{path_val}')."
                    )
                try:
                    path_val.relative_to(auth_root)
                except ValueError:
                    raise RuntimeError(
                        f"S_GATE_01 Security Violation: {root_name} ('{path_val}') is not within the authorized test root '{auth_root}'."
                    )

        # Preflight Check 2: Bronze batch ID requirement
        if not resolved_bronze_batch_id and not allow_mock_bronze:
            raise ValueError(
                "S_GATE_01 Fail-Closed: 'bronze_batch_id' is mandatory and must be explicitly provided. "
                "Automatic inference by newest directory is strictly prohibited by project governance."
            )

        # Preflight Check 3: Bronze COMMITTED and Manifest verification
        bronze_committed = False
        bronze_metadata_dir = (
            self.resolver.data_root
            / "06_metadata"
            / "manifests"
            / "bronze_ingestion"
        )
        manifest_files_payload: Optional[dict] = None

        if resolved_bronze_batch_id:
            from credit_risk.ingestion.verification import verify_bronze_commit
            v_res = verify_bronze_commit(
                resolved_bronze_batch_id,
                metadata_dir=bronze_metadata_dir,
                check_payload_integrity=False,
            )
            if not v_res.is_valid_committed:
                if not allow_mock_bronze:
                    raise RuntimeError(
                        f"S_GATE_01 Violation: Bronze batch '{resolved_bronze_batch_id}' is not COMMITTED: {v_res.error}"
                    )
                bronze_committed = False
            else:
                bronze_committed = True

            manifest_file = bronze_metadata_dir / resolved_bronze_batch_id / "manifest.json"
            if not manifest_file.exists():
                if not allow_mock_bronze:
                    raise FileNotFoundError(
                        f"S_GATE_01 Fail-Closed: Bronze manifest not found at '{manifest_file}'."
                    )
            else:
                from credit_risk.ingestion.verification import compute_file_sha256
                import json
                act_manifest_sha = compute_file_sha256(manifest_file)
                if resolved_bronze_manifest_sha256 and resolved_bronze_manifest_sha256 != act_manifest_sha:
                    raise RuntimeError(
                        f"S_GATE_01 Violation: Bronze manifest SHA256 mismatch for batch '{resolved_bronze_batch_id}': "
                        f"expected '{resolved_bronze_manifest_sha256}', got '{act_manifest_sha}'."
                    )
                resolved_bronze_manifest_sha256 = act_manifest_sha
                b_meta = json.loads(manifest_file.read_text(encoding="utf-8"))
                manifest_files_payload = b_meta.get("files", {})
        elif allow_mock_bronze:
            bronze_committed = True
        else:
            raise RuntimeError("S_GATE_01 Violation: bronze_batch_id is missing and allow_mock_bronze is False.")

        # Preflight Check 4 (R4-03): For Wave 2 and Wave 3, pre-validate Wave 1 base dependency BEFORE shard discovery & writes
        local_base_keys_path: Optional[Path] = None
        if wave_upper in ("WAVE_2", "WAVE_3"):
            if rel is None:
                raise RuntimeError(f"Cannot execute {wave_upper}: release '{release_id}' does not exist.")
            base_batch = rel.table_to_batch_map.get("base")
            if not base_batch:
                raise RuntimeError(f"Cannot execute {wave_upper}: base table is not yet committed.")

            base_keys_path = (
                self.resolver.get_diagnostics_dir(release_id, base_batch, is_staging=False)
                / "key_index"
                / "base_keys.parquet"
            )
            if not base_keys_path.exists():
                raise FileNotFoundError(f"Committed base_keys index not found at '{base_keys_path}'.")
            try:
                import pyarrow.parquet as pq
                import pyarrow as pa
                schema = pq.read_schema(base_keys_path)
                if "case_id" not in schema.names or schema.field("case_id").type != pa.int64():
                    raise RuntimeError(f"Committed base_keys index at '{base_keys_path}' is corrupt or unreadable: missing INT64 'case_id' column.")
            except Exception as e:
                raise RuntimeError(f"Committed base_keys index at '{base_keys_path}' is corrupt or unreadable: {e}")

            w1_active_batch = rel.active_wave_batches.get("WAVE_1")
            if not w1_active_batch:
                raise RuntimeError(
                    f"Cannot execute {wave_upper}: base table active WAVE_1 batch missing in release manifest '{release_id}'."
                )
            if base_batch != w1_active_batch:
                raise RuntimeError(
                    f"Cannot execute {wave_upper}: base table mapped to batch '{base_batch}' "
                    f"does not match active WAVE_1 batch '{w1_active_batch}' in release manifest."
                )

            # Verify Wave 1 batch manifest and _SUCCESS_WAVE marker
            b_dir = self.resolver.get_batch_dir(release_id, base_batch)
            b_manifest_path = b_dir / "batch_manifest.json"
            if not b_manifest_path.exists():
                raise RuntimeError(
                    f"Cannot execute {wave_upper}: Wave 1 batch manifest missing at '{b_manifest_path}'. "
                    f"Base batch '{base_batch}' is not COMMITTED."
                )
            from credit_risk.silver.lifecycle import BatchManifest, BatchStatus, SUCCESS_WAVE_MARKER, _safe_read_json
            w1_manifest = BatchManifest.from_dict(_safe_read_json(b_manifest_path))

            # Cross-check physical manifest metadata identities (R4-03 strict cross-check)
            if w1_manifest.silver_release_id != release_id:
                raise RuntimeError(
                    f"Cannot execute {wave_upper}: Wave 1 batch manifest release_id '{w1_manifest.silver_release_id}' "
                    f"does not match expected release_id '{release_id}'."
                )
            if w1_manifest.silver_batch_id != base_batch:
                raise RuntimeError(
                    f"Cannot execute {wave_upper}: Wave 1 batch manifest batch_id '{w1_manifest.silver_batch_id}' "
                    f"does not match expected base batch '{base_batch}'."
                )
            if w1_manifest.wave_name != "WAVE_1":
                raise RuntimeError(
                    f"Cannot execute {wave_upper}: Wave 1 batch manifest wave_name '{w1_manifest.wave_name}' "
                    f"is not 'WAVE_1'."
                )
            if w1_manifest.status != BatchStatus.COMMITTED:
                raise RuntimeError(
                    f"Cannot execute {wave_upper}: Wave 1 batch '{base_batch}' is not COMMITTED (status: {w1_manifest.status.value})."
                )
            if not (b_dir / SUCCESS_WAVE_MARKER).exists():
                raise RuntimeError(
                    f"Cannot execute {wave_upper}: Wave 1 batch '{base_batch}' missing _SUCCESS_WAVE marker. "
                    f"Base batch is not COMMITTED."
                )

            local_base_keys_path = base_keys_path

        # Preflight Check 5: Discover & validate 100% of shards across all tables BEFORE any lifecycle write
        table_shards_map: dict[str, list[Path]] = {}
        for tbl in tables:
            shards = self._find_table_shards(
                tbl,
                bronze_path,
                manifest_files=manifest_files_payload,
                allow_mock_bronze=allow_mock_bronze,
            )
            table_shards_map[tbl] = shards

        # MUTATION STAGE (Fail-Before-Write invariant: executed only after 100% preflight pass)
        # 1. Initialize or load release
        if rel is None:
            rel = self.lifecycle_mgr.create_release(
                release_id,
                source_split="train",
                bronze_batch_id=resolved_bronze_batch_id or "",
                bronze_manifest_sha256=resolved_bronze_manifest_sha256,
            )

        # 2. Create and start batch
        self.lifecycle_mgr.create_batch(release_id, active_batch_id, wave_upper, tables=tables)
        self.lifecycle_mgr.start_batch(release_id, active_batch_id)

        con = self._get_duckdb_session(active_batch_id)
        table_summaries: dict[str, ValidationResult] = {}
        total_src = 0
        total_acc = 0
        total_quar = 0
        all_conserved = True
        all_gate_07 = True

        try:
            # 2. Set up cross-table dependency views
            base_keys_arg: Optional[str] = None

            if wave_upper in ("WAVE_2", "WAVE_3") and local_base_keys_path is not None:
                con.execute(f"""
                    CREATE OR REPLACE TEMP VIEW _v_pipeline_base_keys AS 
                    SELECT case_id FROM read_parquet('{str(local_base_keys_path.resolve()).replace("\\", "/")}')
                """)
                base_keys_arg = "_v_pipeline_base_keys"

            # 3. Process each table in wave
            for tbl in tables:
                # Finding R2-05: If base is in this wave and has finished, load base_keys from staging for subsequent tables
                if wave_upper == "WAVE_1" and base_keys_arg is None and "base" in table_summaries:
                    base_keys_staging_path = (
                        self.resolver.get_diagnostics_dir(release_id, active_batch_id, is_staging=True)
                        / "key_index"
                        / "base_keys.parquet"
                    )
                    if base_keys_staging_path.exists():
                        con.execute(f"""
                            CREATE OR REPLACE TEMP VIEW _v_pipeline_base_keys AS 
                            SELECT case_id FROM read_parquet('{str(base_keys_staging_path.resolve()).replace("\\", "/")}')
                        """)
                        base_keys_arg = "_v_pipeline_base_keys"

                # Finding R2-05: Wire exact distinct parent keys for Depth 2 tables from committed key index
                parent_keys_arg = None
                from credit_risk.silver.contracts import get_table_contract
                contract = get_table_contract(tbl)
                if contract.depth == 2 and contract.parent_table:
                    parent_tbl = contract.parent_table
                    rel = self.lifecycle_mgr.load_release_manifest(release_id)
                    parent_batch = rel.table_to_batch_map.get(parent_tbl)
                    if parent_batch:
                        parent_keys_path = (
                            self.resolver.get_diagnostics_dir(release_id, parent_batch, is_staging=False)
                            / "key_index"
                            / f"{parent_tbl}_keys.parquet"
                        )
                        if parent_keys_path.exists():
                            con.execute(f"""
                                CREATE OR REPLACE TEMP VIEW _v_parent_{tbl} AS 
                                SELECT case_id, num_group1 FROM read_parquet('{str(parent_keys_path.resolve()).replace("\\", "/")}')
                            """)
                            parent_keys_arg = f"_v_parent_{tbl}"

                shards = table_shards_map[tbl]
                logger.info(f"Routing table '{tbl}' ({len(shards)} shards) in batch '{active_batch_id}'...")
                res = self.router.process_table(
                    table_name=tbl,
                    source_parquet_paths=shards,
                    release_id=release_id,
                    batch_id=active_batch_id,
                    con=con,
                    base_case_ids_table=base_keys_arg if not contract.is_root_anchor else None,
                    parent_keys_table=parent_keys_arg,
                    is_staging=True,
                )
                table_summaries[tbl] = res
                total_src += res.total_source_rows
                total_acc += res.accepted_rows
                total_quar += res.quarantined_rows
                if not res.is_conserved:
                    all_conserved = False
                if not res.gate_07_passed:
                    all_gate_07 = False

            # 4. If Wave 1: Generate pinned case split map from accepted base table
            if wave_upper == "WAVE_1" and "base" in tables:
                base_table_dir = self.resolver.get_table_dir(release_id, "base", active_batch_id, is_staging=True)
                base_shards = list(base_table_dir.glob("*.parquet"))
                if base_shards:
                    generate_pinned_case_split_map(
                        release_id=release_id,
                        batch_id=active_batch_id,
                        base_parquet_path=base_shards[0],
                        resolver=self.resolver,
                        is_staging=True,
                        con=con,
                        allow_synthetic_fallback=allow_mock_bronze,
                    )

            # Quality Gate aggregation across table summaries
            all_gate_02 = all(res.gate_02_passed for res in table_summaries.values())
            all_gate_03 = all(res.gate_03_passed for res in table_summaries.values())
            all_gate_04 = all(res.gate_04_passed for res in table_summaries.values())
            applicable_05_results = [res.gate_05_passed for res in table_summaries.values() if res.gate_05_applicable]
            all_gate_05 = all(applicable_05_results) if applicable_05_results else True
            has_depth_0 = any(res.gate_05_applicable for res in table_summaries.values())

            # Build row counts and table checkpoints for batch manifest
            row_counts_payload = {
                tbl: {
                    "source": res.total_source_rows,
                    "accepted": res.accepted_rows,
                    "quarantined": res.quarantined_rows,
                }
                for tbl, res in table_summaries.items()
            }
            checkpoints_payload = {
                tbl: {
                    "status": "COMMITTED",
                    "gate_02_passed": res.gate_02_passed,
                    "gate_03_passed": res.gate_03_passed,
                    "gate_04_passed": res.gate_04_passed,
                    "gate_05_passed": res.gate_05_passed,
                    "gate_05_applicable": res.gate_05_applicable,
                    "gate_06_conserved": res.is_conserved,
                    "gate_07_passed": res.gate_07_passed,
                }
                for tbl, res in table_summaries.items()
            }
            batch_meta = {
                "wave_name": wave_upper,
                "bronze_batch_id": resolved_bronze_batch_id,
                "bronze_manifest_sha256": resolved_bronze_manifest_sha256,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "gate_applicability": {
                    "S_GATE_05": {
                        "applicable": has_depth_0,
                        "evaluated_tables": [tbl for tbl, res in table_summaries.items() if res.gate_05_applicable],
                    }
                },
            }

            # 5. Verify batch quality gates (SPEC §4.6)
            gate_results = {
                "S_GATE_01": bronze_committed,
                "S_GATE_01_BRONZE_COMMITTED": bronze_committed,
                "S_GATE_02": all_gate_02,
                "S_GATE_03": all_gate_03,
                "S_GATE_04": all_gate_04,
                "S_GATE_05": all_gate_05,
                "S_GATE_06": all_conserved,
                "S_GATE_06_CONSERVATION": all_conserved,
                "S_GATE_07": all_gate_07,
                "S_GATE_07_BIT_EXACT_ROUNDTRIP": all_gate_07,
            }
            self.lifecycle_mgr.verify_batch(
                release_id,
                active_batch_id,
                gate_results=gate_results,
                row_counts=row_counts_payload,
                table_checkpoints=checkpoints_payload,
                metadata=batch_meta,
            )

            # Close DuckDB session before commit to cleanly release Windows file handles
            import gc
            import time
            con.close()
            del con
            con = None
            gc.collect()
            time.sleep(0.5)

            # 6. Commit batch
            self.lifecycle_mgr.commit_batch(release_id, active_batch_id)

            return WaveExecutionResult(
                release_id=release_id,
                batch_id=active_batch_id,
                wave_name=wave_upper,
                status="COMMITTED",
                tables_processed=tables,
                total_source_rows=total_src,
                accepted_rows=total_acc,
                quarantined_rows=total_quar,
                is_conserved=all_conserved,
                gate_07_passed=all_gate_07,
                table_summaries=table_summaries,
            )

        except Exception as exc:
            self.lifecycle_mgr.fail_batch(release_id, active_batch_id, str(exc), clean_staging=True)
            raise
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass

    def run_all_waves(
        self,
        release_id: str,
        bronze_dir: Path | str,
        bronze_batch_id: Optional[str] = None,
        bronze_manifest_sha256: Optional[str] = None,
        allow_mock_bronze: bool = False,
    ) -> FullPipelineResult:
        """Sequentially execute Wave 1, Wave 2, and Wave 3, transitioning release to FULL_COMMITTED."""
        wave_results: list[WaveExecutionResult] = []
        tot_src = 0
        tot_acc = 0
        tot_quar = 0
        all_cons = True
        all_g7 = True

        for wave in ("WAVE_1", "WAVE_2", "WAVE_3"):
            res = self.run_wave(
                release_id=release_id,
                wave_name=wave,
                bronze_dir=bronze_dir,
                bronze_batch_id=bronze_batch_id,
                bronze_manifest_sha256=bronze_manifest_sha256,
                allow_mock_bronze=allow_mock_bronze,
            )
            wave_results.append(res)
            tot_src += res.total_source_rows
            tot_acc += res.accepted_rows
            tot_quar += res.quarantined_rows
            if not res.is_conserved:
                all_cons = False
            if not res.gate_07_passed:
                all_g7 = False

        rel = self.lifecycle_mgr.load_release_manifest(release_id)
        if rel.status == ReleaseStatus.FULL_COMMITTED:
            # Promote as active release
            self.lifecycle_mgr.set_active_release(release_id, source_split="train")
            logger.info(f"Release '{release_id}' successfully published as active release!")

        return FullPipelineResult(
            release_id=release_id,
            release_status=rel.status,
            wave_results=wave_results,
            total_source_rows=tot_src,
            total_accepted_rows=tot_acc,
            total_quarantined_rows=tot_quar,
            all_conserved=all_cons,
            all_gate_07_passed=all_g7,
        )
