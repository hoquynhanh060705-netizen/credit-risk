"""Gold `pit1` release publisher and the runtime execution gate (PLAN SPEC-GOLD-PIT1-V1 V3, §2.5-2.7, R03).

`require_pit1_authorization` is the real protection of the pit1 pipeline. It runs FIRST at every real-data entry point
(G2 materialize, G3 matrix/fits, G4 evaluation), before any payload is read or any output is created. The static guard G16 in
`scripts/fast_check.py` only supports it. The publisher derives the release from the committed parent (`w4_rev1`): six groups are
byte copies, three are column projections; every group passes the same contract gate (byte parity is not PIT evidence).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import credit_risk
from credit_risk.gold import feature_contract as fc
from credit_risk.gold.contracts import (GOLD_SUBSPLITS, SUBSPLIT_TO_STEM, GoldManifestIntegrityError,
                                        assert_no_forbidden_label_columns_in_parquet, validate_allowed_gold_splits)
from credit_risk.gold.scaffold import (read_silver_for_gold, resolve_silver_split_map_path, verify_feature_table_against_scaffold,
                                       verify_scaffolds_and_labels_against_split_map, verify_upstream_silver_release)
from credit_risk.gold.storage import GoldStorageResolver, compute_file_sha256, gold_connect, verify_gold_manifest_artifacts
from credit_risk.silver.storage import SilverStorageResolver

PARENT_RELEASE_ID = "GREL_20261118_foundation_w4_rev1"
SILVER_RELEASE_ID = "SREL_20261110_train_v2"
APPROVAL_REL = "docs/handoffs/gold_pit1_approval.json"
LOCK_REL = "docs/handoffs/gold_pit1_lock.json"
STAGES = ("G2", "G3", "G4")
FEATURE_GROUPS = ("d01_applprev", "d02_bureau_summary", "d03_profile", "d04_bureau_b", "d05_bureau_a", "d06_person", "d07_static_app",
                  "d08_cashflow_liquidity", "d09_financial_ratios")
REWRITTEN_GROUPS = frozenset({"d03_profile", "d07_static_app", "d08_cashflow_liquidity"})  # the other six are byte copies
FIT_PROFILES = {"C125": "CONTROL_C125", "D126": "REMEDIATED_126", "E108": "CONSERVATIVE_108"}   # the only three fits of the task
MODEL_FILES = ("calibrator_params.json", "feature_list.json", "model.txt", "predictions_train_stop.parquet", "predictions_validation.parquet",
               "training_config.json")
MODEL_ROOT_REL = "models/challenger_v5/gold_pit1"
REPORT_REL = "reports/experiments/gold_pit1"
G4_PINS_REL = "docs/handoffs/gold_pit1_g4_input_pins.json"
CANDIDATE_REL = "docs/handoffs/cr_gold_pit1_candidate.json"


class Pit1AuthorizationError(PermissionError):
    """The execution gate refused: nothing was read and nothing was created."""


def worktree_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _inside(path: Path, root: Path) -> bool:
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


@dataclass(frozen=True)
class Pit1Authorization:
    stage: str
    data_root: Path
    output_roots: tuple[Path, ...]
    dec_id: str
    plan_sha256: str
    is_synthetic: bool = False

    @property
    def output_root(self) -> Path:
        return self.output_roots[0]

    def assert_stage(self, stage: str) -> None:
        if self.stage != stage:
            raise Pit1AuthorizationError(f"authorization is for stage {self.stage}, not {stage}")

    def assert_output(self, path: Path) -> Path:
        if not any(_inside(path, r) for r in self.output_roots):
            raise Pit1AuthorizationError(f"output {path} is outside the authorized output roots {[str(r) for r in self.output_roots]}")
        return Path(path)

    @classmethod
    def synthetic(cls, root: Path, stage: str = "G2") -> "Pit1Authorization":
        """Fixture-only authorization: refused for anything under the real data root or the repo's models/reports/docs."""
        root, repo = Path(root).resolve(), worktree_root()
        for real in (repo.parent / "credit-risk-data", repo / "models", repo / "reports", repo / "docs"):
            if _inside(root, real) or _inside(real, root):
                raise Pit1AuthorizationError(f"synthetic authorization refused for {root}: overlaps real root {real}")
        return cls(stage, root, (root,), "SYNTHETIC", "0" * 64, True)


# ------------------------------------------------------------------------------------------------ the gate
def _g0_module(root: Path):
    spec = importlib.util.spec_from_file_location("g0_snapshot_working_tree", root / "scripts" / "g0_snapshot_working_tree.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _data_root(source_repo: Path) -> Path:
    lock = json.loads((source_repo / "DATA_LOCK.json").read_text(encoding="utf-8"))
    manifest = (source_repo / lock["silver"]["manifest_path"]).resolve()
    return next(p.parent for p in manifest.parents if p.name == "06_metadata")


def update_lock(root: Path, key: str, value: Any) -> None:
    path = Path(root) / LOCK_REL
    lock = json.loads(path.read_text(encoding="utf-8"))
    lock[key] = value
    path.write_text(json.dumps(lock, indent=1, sort_keys=True), encoding="utf-8", newline="\n")


def record_created(root: Path, key: str, items: Sequence[str]) -> None:
    """Append to reports/experiments/gold_pit1/created_files.json: the ledger that bounds every rollback (PLAN §8)."""
    path = Path(root) / "reports" / "experiments" / "gold_pit1" / "created_files.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    ledger[key] = sorted({*ledger.get(key, []), *map(str, items)})
    path.write_text(json.dumps(ledger, indent=1, sort_keys=True), encoding="utf-8", newline="\n")


def load_g4_input_pins(root: Path) -> dict[str, str]:
    """Authoritative SHA-256 of the files G4 consumes that the lock does not pin (PIT1-I01).

    They come from the `file_inventory` of the candidate manifest published before the Codex review; the candidate itself is pinned in
    `gold_pit1_g4_input_pins.json` (value copied from the implementation handoff). No SHA-256 is computed from an unverified file here.
    """
    root = Path(root)
    pin_file = root / G4_PINS_REL
    if not pin_file.is_file():
        raise Pit1AuthorizationError(f"no pin record for the G4 inputs: {pin_file}")
    pinned = json.loads(pin_file.read_text(encoding="utf-8"))["candidate_sha256"]
    candidate = root / CANDIDATE_REL
    if not candidate.is_file() or compute_file_sha256(candidate) != pinned:
        raise Pit1AuthorizationError("candidate manifest is missing or differs from its pinned SHA-256")
    inventory = json.loads(candidate.read_text(encoding="utf-8"))["file_inventory"]
    wanted = (f"{REPORT_REL}/comparability.json", f"{REPORT_REL}/metrics_run1_incomplete.json")
    return {rel: meta["sha256"] for rel, meta in inventory.items() if rel.startswith(MODEL_ROOT_REL + "/") or rel in wanted}


def verify_g4_inputs(root: Path, data_root: Path, lock: Mapping[str, Any], extra_pins: Mapping[str, str] | None) -> None:
    """Every payload the G4 evaluation (and --report-only) consumes is verified here, BEFORE any evaluation and before any file is written.

    Read-only. Matrix labels/features: manifest pinned in the lock, then every file against the manifest. Prediction files, identity (C125/D126/E108),
    row counts, case_id order and value ranges are checked per fit; `extra_pins` must pin all six files of all three fits.
    """
    root, data_root = Path(root), Path(data_root)
    matrix_dir, model_root = data_root / "03_gold" / "model_matrices" / "v5_pit1", root / MODEL_ROOT_REL
    mat = lock.get("matrix") or {}
    manifest_path = matrix_dir / "matrix_manifest.json"
    if not manifest_path.is_file() or compute_file_sha256(manifest_path) != mat.get("manifest_sha256"):
        raise Pit1AuthorizationError("matrix manifest is missing or does not match the lock")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = {**{n: m["sha256"] for n, m in manifest["files"].items()}, manifest["categorical_vocabulary_file"]: manifest["categorical_vocabulary_file_sha256"]}
    for name, sha in payload.items():
        path = matrix_dir / name
        if not path.is_file():
            raise Pit1AuthorizationError(f"matrix payload missing: {name}")
        if compute_file_sha256(path) != sha:
            raise Pit1AuthorizationError(f"matrix payload differs from its manifest SHA-256: {name}")
    fits = lock.get("fits") or {}
    if set(fits) != set(FIT_PROFILES):
        raise Pit1AuthorizationError(f"G4 needs exactly the recorded fits {sorted(FIT_PROFILES)}, found {sorted(fits)}")
    pins = dict(extra_pins or {})
    ids = {s: pd.read_parquet(matrix_dir / f"y_{s}_pit1.parquet", columns=["case_id"])["case_id"].to_numpy() for s in ("train_stop", "validation")}
    for name, profile in FIT_PROFILES.items():
        folder = model_root / name
        for file in MODEL_FILES:
            rel = f"{MODEL_ROOT_REL}/{name}/{file}"
            if not (folder / file).is_file():
                raise Pit1AuthorizationError(f"payload of fit {name} missing: {file}")
            if rel not in pins:
                raise Pit1AuthorizationError(f"no authoritative pin for {rel}")
            if compute_file_sha256(folder / file) != pins[rel]:
                raise Pit1AuthorizationError(f"{rel} differs from its pinned SHA-256")
        if compute_file_sha256(folder / "predictions_validation.parquet") != fits[name]:
            raise Pit1AuthorizationError(f"prediction file of fit {name} differs from the SHA-256 recorded at fit time")
        cfg = json.loads((folder / "training_config.json").read_text(encoding="utf-8"))
        columns = list(fc.PROFILES[profile])
        if cfg.get("config") != name or cfg.get("profile") != profile or cfg.get("n_features") != len(columns) \
                or json.loads((folder / "feature_list.json").read_text(encoding="utf-8")) != columns:
            raise Pit1AuthorizationError(f"identity of {name} is wrong: expected profile {profile} with {len(columns)} columns")
        for split in ("train_stop", "validation"):
            pred = pd.read_parquet(folder / f"predictions_{split}.parquet")
            if list(pred.columns) != ["case_id", "raw_pd", "calibrated_pd"] or len(pred) != manifest["rows"][split] \
                    or not np.array_equal(pred["case_id"].to_numpy(), ids[split]):
                raise Pit1AuthorizationError(f"{name}/{split}: predictions are incomplete or not in the order of the matrix labels")
            values = pred[["raw_pd", "calibrated_pd"]].to_numpy(dtype=np.float64)
            if not (np.isfinite(values).all() and (values > 0).all() and (values < 1).all()):
                raise Pit1AuthorizationError(f"{name}/{split}: non-finite or out-of-range predictions")
    for rel, sha in pins.items():  # report inputs (comparability.json, metrics_run1_incomplete.json, ...)
        path = (root / rel).resolve()
        if not _inside(path, root) or not path.is_file() or compute_file_sha256(path) != sha:
            raise Pit1AuthorizationError(f"{rel} is missing or differs from its pinned SHA-256")


def require_pit1_authorization(source_repo: Path, stage: Literal["G2", "G3", "G4"], release_id: str | None = None,
                               profile: str | None = None, splits: Sequence[str] = GOLD_SUBSPLITS,
                               repo_root: Path | None = None, extra_pins: Mapping[str, str] | None = None) -> Pit1Authorization:
    """PLAN §2.6. Reads only small control files; raises Pit1AuthorizationError (or FeatureContractError) before any data I/O.

    Stage G4 verifies every consumed payload (`verify_g4_inputs`); `extra_pins` must then pin the six files of each of the three fits."""
    if stage not in STAGES:
        raise Pit1AuthorizationError(f"unknown stage {stage!r}")
    source_repo = Path(source_repo).resolve()
    root = Path(repo_root).resolve() if repo_root else worktree_root()
    if repo_root is None and not _inside(Path(credit_risk.__file__), root):
        raise Pit1AuthorizationError("credit_risk is not imported from the pit1 worktree (editable install of another checkout?)")
    if tuple(splits) != GOLD_SUBSPLITS:
        raise Pit1AuthorizationError(f"only {GOLD_SUBSPLITS} may be read, got {tuple(splits)}")
    validate_allowed_gold_splits(splits)  # rejects TEST and unknown splits
    fc.validate_lineage(fc.CONTRACT)
    if profile is not None:
        fc.assert_profile_allowed(profile)
    approval_path, lock_path = root / APPROVAL_REL, root / LOCK_REL
    if not approval_path.is_file() or not lock_path.is_file():
        raise Pit1AuthorizationError("no approval record or lock file: DEC-EXP-019 has not been recorded")
    approval, lock = (json.loads(p.read_text(encoding="utf-8")) for p in (approval_path, lock_path))
    problems = _g0_module(root).check_execution_gate(source_repo, Path(approval["backup_dir"]), approval)
    if problems:
        raise Pit1AuthorizationError("; ".join(problems))
    if lock.get("feature_contract_sha256") != fc.contract_sha256():
        raise Pit1AuthorizationError("feature contract changed since it was pinned in gold_pit1_lock.json")

    data_root = _data_root(source_repo)
    releases = data_root / "03_gold" / "foundation" / "releases"
    matrix_dir = data_root / "03_gold" / "model_matrices" / "v5_pit1"
    model_dir = root / "models" / "challenger_v5" / "gold_pit1"
    if stage == "G2":
        pinned = json.loads((source_repo / "DATA_LOCK.json").read_text(encoding="utf-8"))["gold_rev1"]
        parent_manifest = releases / PARENT_RELEASE_ID / "gold_release_manifest.json"
        if pinned["release_id"] != PARENT_RELEASE_ID or not parent_manifest.is_file() or compute_file_sha256(parent_manifest) != pinned["manifest_sha256"]:
            raise Pit1AuthorizationError("parent release does not match DATA_LOCK.json gold_rev1")
        if release_id and (releases / release_id).exists():
            raise Pit1AuthorizationError(f"target release {release_id} already exists")
        outputs = (data_root / "03_gold" / "foundation",)
    else:
        rel = lock.get("release")
        manifest_path = releases / rel["release_id"] / "gold_release_manifest.json" if rel else None
        if not rel or not manifest_path.is_file() or compute_file_sha256(manifest_path) != rel["manifest_sha256"]:
            raise Pit1AuthorizationError("lock holds no pit1 release or its manifest SHA-256 differs")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("feature_contract_sha256") != fc.contract_sha256() or manifest.get("profiles") != fc.profile_sha256s():
            raise Pit1AuthorizationError("contract or profile SHA-256 in the release manifest differs from the current contract")
        if stage == "G3":
            if matrix_dir.exists() or model_dir.exists():
                raise Pit1AuthorizationError("matrix or model output directory already exists")
        else:
            verify_g4_inputs(root, data_root, lock, extra_pins)
        outputs = (data_root / "03_gold" / "model_matrices", model_dir, root / "reports" / "experiments" / "gold_pit1", root / "docs" / "handoffs")
    return Pit1Authorization(stage, data_root, outputs, approval["dec_id"], approval["plan_sha256"])


# --------------------------------------------------------------------------------------------- contract gate
def physical_columns_by_group() -> dict[str, list[str]]:
    group_of = {c.name: c.group for c in fc.CONTRACT}
    return {g: [n for n in fc.PHYSICAL_COLUMNS if group_of[n] == g] for g in FEATURE_GROUPS}


def gate_contract_columns(feature_tables_dir: Path) -> int:
    """Every column of every parquet (all 9 groups, all 3 splits, copied or rewritten) must be in the contract; returns the column count."""
    fc.validate_lineage(fc.CONTRACT)
    known, expected = {c.name for c in fc.CONTRACT}, physical_columns_by_group()
    found = sorted(p.name for p in Path(feature_tables_dir).iterdir() if p.is_dir())
    if found != sorted(expected):
        raise fc.FeatureContractError(f"feature groups {found} differ from the contract groups {sorted(expected)}")
    total = 0
    for group in found:
        for sub in GOLD_SUBSPLITS:
            names = [n for n in pq.read_schema(Path(feature_tables_dir) / group / f"{SUBSPLIT_TO_STEM[sub]}.parquet").names if n != "case_id"]
            if [n for n in names if n not in known]:
                raise fc.FeatureContractError(f"{group}/{sub}: columns not in the contract: {[n for n in names if n not in known]}")
            if set(names) & fc.HARD_BLOCKED:
                raise fc.FeatureContractError(f"{group}/{sub}: hard-blocked columns present: {sorted(set(names) & fc.HARD_BLOCKED)}")
            if names != expected[group]:
                raise fc.FeatureContractError(f"{group}/{sub}: columns differ from the contract (order and set): {names}")
        total += len(expected[group])
    if total != len(fc.PHYSICAL_COLUMNS):
        raise fc.FeatureContractError(f"{total} physical columns, expected {len(fc.PHYSICAL_COLUMNS)}")
    return total


# -------------------------------------------------------------------------------------------------- publisher
def _sql_path(path: Path) -> str:
    return Path(path).resolve().as_posix()


def _project(con, src: Path, dst: Path, keep: Sequence[str], recon: pd.DataFrame | None, group: str) -> None:
    parent_cols = [n for n in pq.read_schema(src).names if n != "case_id"]
    if parent_cols != [c.name for c in fc.CONTRACT if c.group == group and c.name != fc.RECON]:
        raise fc.FeatureContractError(f"{group}: parent columns differ from the contract (a projection must not hide unknown columns): {parent_cols}")
    cols = ", ".join(f'd."{c}"' for c in ["case_id", *keep])
    join, extra = "", ""
    if recon is not None:
        con.register("pit1_recon", recon[["case_id", fc.RECON]])
        join, extra = " JOIN pit1_recon r ON d.case_id = r.case_id", f', r."{fc.RECON}"'
    dst.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (SELECT {cols}{extra} FROM read_parquet('{_sql_path(src)}') d{join} ORDER BY d.case_id) "
                f"TO '{_sql_path(dst)}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    if recon is not None:
        con.unregister("pit1_recon")


def _reconstruct_all(silver_release_id: str, silver_resolver: SilverStorageResolver, parent_layout, con) -> dict[str, pd.DataFrame]:
    """`pit_applprev_applications_30d` per split from applprev_1 (creationdate_885D in [T0 - 30, T0)); TASK 02C reconstruct()."""
    from credit_risk.models import v5_pit_remediation as R
    read_silver_for_gold("applprev_1", silver_release_id, GOLD_SUBSPLITS, silver_resolver, con=con).create_view("src", replace=True)
    out = {}
    for sub in GOLD_SUBSPLITS:
        scaffold = pd.read_parquet(parent_layout.get_scaffold_file(sub), columns=["case_id", "date_decision"])
        ids = pd.DataFrame({"case_id": scaffold["case_id"].to_numpy(), "t0": pd.to_datetime(scaffold["date_decision"]).dt.date})
        out[sub] = R.reconstruct(con, ids)
    return out


def _git_head(root: Path) -> str:
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, check=True, text=True).stdout.strip()


def _row_count(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def publish_gold_pit1_release(gold_release_id: str, parent_release_id: str, silver_release_id: str, gold_resolver: GoldStorageResolver,
                              silver_resolver: SilverStorageResolver, auth: Pit1Authorization) -> dict[str, Any]:
    auth.assert_stage("G2")
    auth.assert_output(gold_resolver.releases_root)
    validate_allowed_gold_splits(GOLD_SUBSPLITS)
    fc.validate_lineage(fc.CONTRACT)
    verify_upstream_silver_release(silver_release_id, silver_resolver)

    parent_dir = gold_resolver.get_release_dir(parent_release_id)
    parent = gold_resolver.get_layout(parent_dir)
    if not parent.success_marker_file.exists():
        raise FileNotFoundError(f"parent Gold release not committed: {parent_release_id}")
    verify_gold_manifest_artifacts(parent_dir)
    parent_manifest = json.loads(parent.manifest_file.read_text(encoding="utf-8"))
    if parent_manifest.get("source_silver_release_id") != silver_release_id:
        raise GoldManifestIntegrityError(f"parent was built from Silver {parent_manifest.get('source_silver_release_id')!r}, not {silver_release_id!r}")
    parent_sha = compute_file_sha256(parent.manifest_file)

    staging = gold_resolver.create_sibling_staging_layout(gold_release_id)
    con = gold_connect()
    try:
        for sub_dir in ("scaffolds_dir", "labels_dir", "diagnostics_dir"):
            shutil.copytree(getattr(parent, sub_dir), getattr(staging, sub_dir), dirs_exist_ok=True)
        recon = _reconstruct_all(silver_release_id, silver_resolver, parent, con)
        by_group = physical_columns_by_group()
        for sub in GOLD_SUBSPLITS:
            for group in FEATURE_GROUPS:
                src, dst = parent.get_feature_file(group, sub), staging.get_feature_file(group, sub)
                if group in REWRITTEN_GROUPS:
                    _project(con, src, dst, [c for c in by_group[group] if c != fc.RECON], recon[sub] if group == "d07_static_app" else None, group)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
        gate_contract_columns(staging.feature_tables_dir)  # all 9 groups, copied or rewritten, before the atomic rename
        expected_files = {staging.get_feature_file(g, s).resolve() for g in FEATURE_GROUPS for s in GOLD_SUBSPLITS}
        rogue = [p for p in staging.feature_tables_dir.rglob("*") if p.is_file() and p.resolve() not in expected_files]
        if rogue:
            raise GoldManifestIntegrityError(f"rogue feature file in staging: {rogue[0]}")
    except Exception:
        con.close()
        gold_resolver.cleanup_directory_safe(staging.root_dir)
        raise
    con.close()

    committed = gold_resolver.atomic_rename_staging_to_release(staging_dir=staging.root_dir, gold_release_id=gold_release_id)
    try:
        artifacts: dict[str, dict[str, Any]] = {}

        def register(path: Path, check_no_target: bool) -> None:
            if not path.is_file() or path.stat().st_size == 0:
                raise GoldManifestIntegrityError(f"expected Gold artifact missing or empty: {path}")
            if check_no_target:
                assert_no_forbidden_label_columns_in_parquet(path)
            artifacts[path.relative_to(committed.root_dir).as_posix()] = {"sha256": compute_file_sha256(path), "rows": _row_count(path),
                                                                          "size_bytes": path.stat().st_size}

        register(committed.labels_file, False)
        for sub in GOLD_SUBSPLITS:
            register(committed.get_scaffold_file(sub), True)
        for group in FEATURE_GROUPS:
            for sub in GOLD_SUBSPLITS:
                register(committed.get_feature_file(group, sub), True)
        register(committed.pit_audit_file, True)
        register(committed.mnar_summary_file, True)
        manifest = {
            "gold_release_id": gold_release_id, "source_silver_release_id": silver_release_id, "status": "COMMITTED",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "temporal_pit_status": parent_manifest.get("temporal_pit_status"),
            "chronology_disclaimer": parent_manifest.get("chronology_disclaimer"), "feature_groups": list(FEATURE_GROUPS),
            "parent_gold_release_id": parent_release_id, "parent_manifest_sha256": parent_sha,
            "feature_contract_sha256": fc.contract_sha256(), "physical_feature_count": len(fc.PHYSICAL_COLUMNS),
            "profiles": fc.profile_sha256s(), "pit_certification": "NONE", "test_rows": 0, "git_commit": _git_head(worktree_root()),
            "authorization": {"dec_id": auth.dec_id, "plan_sha256": auth.plan_sha256, "stage": auth.stage}, "artifacts": artifacts,
        }
        committed.manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        verify_scaffolds_and_labels_against_split_map(layout=committed, split_map_path=resolve_silver_split_map_path(silver_release_id, silver_resolver))
        verify_gold_manifest_artifacts(committed.root_dir)
        for group in FEATURE_GROUPS:
            for sub in GOLD_SUBSPLITS:
                verify_feature_table_against_scaffold(committed.get_feature_file(group, sub), committed.get_scaffold_file(sub))
        committed.success_marker_file.write_text(json.dumps({"gold_release_id": gold_release_id, "source_silver_release_id": silver_release_id,
                                                             "status": "COMMITTED", "feature_groups": list(FEATURE_GROUPS)}, indent=2), encoding="utf-8")
        return manifest
    except Exception:
        if committed.success_marker_file.exists():
            committed.success_marker_file.unlink()
        raise
