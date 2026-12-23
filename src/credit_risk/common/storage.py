"""Centralized Data Storage Path Resolver for Credit Risk System.

Follows the Medallion architecture (Landing -> Bronze -> Silver -> Gold -> Feature Store -> Artifacts -> Metadata -> Runtime)
and manages external data storage via the CREDIT_RISK_DATA_ROOT environment variable.
"""

from __future__ import annotations

import os
import hashlib
import json
import re
import logging
from pathlib import Path
from typing import Any
import yaml

logger = logging.getLogger(__name__)

# Repository Root (3 levels up from src/credit_risk/common/storage.py)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_FILE = PROJECT_ROOT / "configs" / "storage.yaml"

# Set of registered audit names used in mapping contract
AUDIT_NAMES = {
    "credit_bureau_b_audit",
    "feature_selection_audit",
    "master_feature_audit",
    "person_audit",
    "previous_application_audit",
    "static_audit",
    "temporal_feasibility_audit",
    "temporal_semantics_pit_audit",
    "temporal_split_audit",
}


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class StorageResolver:
    """Manages paths between source code repository and external data storage."""

    def __init__(self, config_path: str | Path | None = None, data_root: str | Path | None = None) -> None:
        self.config_path = Path(config_path) if config_path else CONFIG_FILE
        self._config = self._load_config()
        self._data_root = self._determine_data_root(data_root)

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Storage configuration file not found at: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _determine_data_root(self, explicit_root: str | Path | None = None) -> Path:
        if explicit_root:
            root = Path(explicit_root).resolve()
        else:
            env_var = self._config.get("storage", {}).get("env_var", "CREDIT_RISK_DATA_ROOT")
            env_val = os.environ.get(env_var)
            if env_val:
                root = Path(env_val).resolve()
            else:
                default_rel = self._config.get("storage", {}).get("default_relative_root", "../credit-risk-data")
                root = (PROJECT_ROOT / default_rel).resolve()

        if not root.exists():
            logger.warning(f"Data root directory does not exist: {root}")
        return root

    @property
    def data_root(self) -> Path:
        """Absolute path to the data storage root directory."""
        return self._data_root

    def publication_paths(self, kind: str, run_id: str) -> dict[str, Path]:
        """Immutable candidate runs; never promote or reuse Champion's pinned identity."""
        if kind not in ('v2', 'master') or not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
            raise ValueError('Invalid publication kind/run ID')
        if run_id == self._config.get('champion', {}).get('run_id'):
            raise ValueError('Cannot publish into pinned Champion run')
        dataset = ('03_gold/champion_v2_marts' if kind == 'v2' else '03_gold/feature_tables/master_runs')
        result = {'datasets': self.data_root / dataset / run_id,
                  'metadata': self.data_root / '06_metadata/manifests' / (kind + '_runs') / run_id,
                  'commit': self.data_root / '06_metadata/manifests/publications' / kind / (run_id + '.json')}
        if any(not p.resolve().is_relative_to(self.data_root) for p in result.values()):
            raise ValueError('Publication path escapes storage root')
        return result

    def get_layer(self, layer_name: str) -> Path:
        """Get the absolute path to a specific architectural layer."""
        layers = self._config.get("layers", {})
        if layer_name not in layers:
            raise KeyError(f"Layer '{layer_name}' not defined in storage config. Available: {list(layers.keys())}")
        layer_path = self.data_root / layers[layer_name]
        return layer_path

    def get_champion_artifact(self, artifact_name: str) -> Path:
        """Get the absolute path to a Champion A model artifact."""
        champion = self._config.get("champion", {})
        if artifact_name not in champion:
            raise KeyError(f"Champion artifact '{artifact_name}' not registered. Available: {list(champion.keys())}")
        return self.data_root / champion[artifact_name]

    def get_champion_v2_split(self, split_name: str, verify_sha256: bool = True) -> Path:
        """Get the absolute path to a pinned Champion V2 split dataset (113 cols, run 20261005T182032_dbf4896212).

        Enforces strict fail-closed contract with NO silent fallback to legacy analytical marts.
        """
        valid_splits = ("train", "validation", "test")
        if split_name not in valid_splits:
            raise ValueError(f"Invalid split_name '{split_name}'. Must be one of {valid_splits}")

        v2_splits = self._config.get("champion", {}).get("v2_splits", {})
        rel_path = v2_splits.get(split_name)
        if not rel_path:
            raise KeyError(f"V2 split '{split_name}' not found in storage config")

        split_path = (self.data_root / rel_path).resolve()
        if not split_path.is_relative_to(self.data_root):
            raise ValueError('Champion split escapes storage root')
        if not split_path.exists():
            raise FileNotFoundError(
                f"Pinned Champion V2 split '{split_name}' not found at: {split_path}. "
                "Refusing silent fallback to legacy analytical marts."
            )

        expected_hash = v2_splits.get(f"{split_name}_sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ValueError("Missing or invalid pinned split SHA256")
        if not verify_sha256:
            raise ValueError("Champion split integrity verification cannot be disabled")
        manifest = json.loads(self.get_champion_artifact('manifest').read_text(encoding='utf-8'))
        metadata_path = self.get_champion_artifact('split_metadata')
        if _compute_sha256(metadata_path) != manifest['artifacts']['split_metadata.json']['sha256']:
            raise ValueError('Champion split metadata integrity mismatch')
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        run_id = self._config['champion']['run_id']
        if run_id != metadata['run_id'] or split_path.parent.name != run_id:
            raise ValueError('Pinned split run identity mismatch')
        verification_path = self.get_champion_artifact('verification')
        if _compute_sha256(verification_path) != manifest['artifacts']['verification.json']['sha256']:
            raise ValueError('Champion verification metadata integrity mismatch')
        verification = json.loads(verification_path.read_text(encoding='utf-8'))
        suffix = f'/{run_id}/{split_name}.parquet'
        locked = {h for p, h in verification['protected_sha256'].items() if p.replace('\\', '/').endswith(suffix)}
        if locked != {expected_hash} or _compute_sha256(split_path) != expected_hash:
            raise ValueError('Checksum mismatch for Champion V2 split')
        import duckdb
        with duckdb.connect() as con:
            schema = [[r[0], r[1]] for r in con.execute('DESCRIBE SELECT * FROM read_parquet(?)', [str(split_path)]).fetchall()]
            rows = con.execute('SELECT sum(num_rows) FROM parquet_file_metadata(?)', [str(split_path)]).fetchone()[0]
        if schema != metadata['splits'][split_name]['schema'] or rows != metadata['splits'][split_name]['rows']:
            raise ValueError('Pinned split schema or row count mismatch')

        return split_path

    def get_feature_table(self, table_name: str) -> Path:
        """Get path to a domain feature table."""
        tables = self._config.get("feature_tables", {})
        if table_name not in tables:
            raise KeyError(f"Feature table '{table_name}' not found. Available: {list(tables.keys())}")
        return self.data_root / tables[table_name]

    def resolve(self, layer_name: str, subpath: str | Path = "") -> Path:
        """Resolve a subpath within a given architectural layer."""
        base = self.get_layer(layer_name)
        if subpath:
            return base / subpath
        return base

    def map_legacy_to_storage_relative(self, legacy_path: str | Path) -> str | None:
        """Deterministic mapping contract from legacy repository relative path to external storage relative path."""
        p = str(legacy_path).replace("\\", "/").strip("/")
        if '..' in p.split('/'):
            raise ValueError('Parent traversal is not a storage path')
        if p == 'data/raw':
            return '01_bronze/home_credit_2024'
        if p in ('models/champion_a', 'models/challengers'):
            return '05_artifacts/' + p
        if p == 'artifacts':
            return '05_artifacts/experiments'
        # Directory roots use the same contract as their children.
        roots = ['historical_replay_champion', 'historical_replay', 'champion_a_reproduction',
                 'model_runs', 'previous_set_runs', 'nb17_hybrid_runs', 'runs', 'orchestration', 'nb18_crossfit_runs', 'monitoring']
        if p in ['data/processed/' + x for x in roots] or p in ['data/processed/' + x for x in AUDIT_NAMES]:
            return self.map_legacy_to_storage_relative(p + '/__directory__').rsplit('/', 1)[0]

        # Landing: raw compressed zips
        if p.startswith("data/raw/") and p.endswith(".zip") and "depth2" not in p:
            return "00_landing/home_credit_2024/" + Path(p).name

        # Bronze: raw parquet files, depth2 zips, feature definitions
        if p.startswith("data/raw/depth2/bureau_a/"):
            return "01_bronze/home_credit_2024/depth2/bureau_a/" + Path(p).name
        if p.startswith("data/raw/") and (p.endswith(".parquet") or p.endswith(".csv")):
            return "01_bronze/home_credit_2024/" + Path(p).name

        # Gold: domain feature tables & clean master features
        if p.startswith("data/processed/features_") and p.endswith(".parquet"):
            return "03_gold/feature_tables/" + Path(p).name
        if p in ["data/processed/master_features.parquet", "data/processed/master_features_structural_clean.parquet"]:
            return "03_gold/feature_tables/" + Path(p).name

        # Gold: analytical marts (legacy 114 cols)
        if p in ["data/processed/train.parquet", "data/processed/validation.parquet", "data/processed/test.parquet"]:
            return "03_gold/analytical_marts/" + Path(p).name
        if p in ["data/processed/model_dataset.parquet", "data/processed/model_dataset_structural_clean.parquet"]:
            return "03_gold/analytical_marts/" + Path(p).name

        # Artifacts: models
        if p.startswith("models/champion_a/"):
            return "05_artifacts/models/champion_a/" + p[len("models/champion_a/"):]
        if p.startswith("models/challengers/"):
            return "05_artifacts/models/challengers/" + p[len("models/challengers/"):]

        # Artifacts: predictions
        if p.startswith("data/processed/historical_replay_champion/"):
            return "05_artifacts/predictions/historical_replay_champion/" + p[len("data/processed/historical_replay_champion/"):]
        if p.startswith("data/processed/historical_replay/"):
            return "05_artifacts/predictions/historical_replay/" + p[len("data/processed/historical_replay/"):]
        if p.startswith("data/processed/champion_a_reproduction/"):
            return "05_artifacts/predictions/champion_a_reproduction/" + p[len("data/processed/champion_a_reproduction/"):]

        # Artifacts: evaluations & model runs
        if p.startswith("data/processed/model_runs/"):
            return "05_artifacts/evaluations/model_runs/" + p[len("data/processed/model_runs/"):]
        if p.startswith("data/processed/previous_set_runs/"):
            return "05_artifacts/evaluations/previous_set_runs/" + p[len("data/processed/previous_set_runs/"):]
        if p.startswith("data/processed/nb17_hybrid_runs/"):
            return "05_artifacts/evaluations/nb17_hybrid_runs/" + p[len("data/processed/nb17_hybrid_runs/"):]
        if p.startswith("artifacts/"):
            return "05_artifacts/experiments/" + p[len("artifacts/"):]

        # Artifacts: reports & audits
        if p.startswith("data/processed/monitoring/"):
            return "05_artifacts/reports/monitoring/" + p[len("data/processed/monitoring/"):]
        for an in AUDIT_NAMES:
            if p.startswith(f"data/processed/{an}/"):
                return f"05_artifacts/reports/audits/{an}/" + p[len(f"data/processed/{an}/"):]

        # Metadata: manifests & orchestration
        if p.startswith("data/processed/runs/"):
            if p.endswith('.parquet'):
                return '03_gold/champion_v2_marts/' + p[len('data/processed/runs/'):]
            return "06_metadata/manifests/v2_runs/" + p[len("data/processed/runs/"):]
        if p.startswith("data/processed/orchestration/"):
            return "06_metadata/manifests/orchestration/" + p[len("data/processed/orchestration/"):]

        # Runtime: cache & temp
        if p.startswith("data/processed/nb18_crossfit_runs/"):
            suffix = p[len('data/processed/nb18_crossfit_runs/'):]
            name = Path(p).name
            if name.endswith(('.pt', '.txt', '.cbm')):
                return '05_artifacts/models/nb18_crossfit/' + suffix
            if any(x in name for x in ('oof', 'pred', 'embedding', 'folds')):
                return '05_artifacts/predictions/nb18_crossfit/' + suffix
            if '/cache/' not in p and name != '__directory__':
                return '05_artifacts/evaluations/nb18_crossfit/' + suffix
            return "07_runtime/temp/nb18_crossfit_runs/" + p[len("data/processed/nb18_crossfit_runs/"):]

        return None

    def external_path(self, legacy_path: str | Path, must_exist: bool = False) -> Path:
        relative = self.map_legacy_to_storage_relative(legacy_path)
        if relative is None:
            raise ValueError(f'Unregistered storage path: {legacy_path}')
        target = (self.data_root / relative).resolve()
        if not target.is_relative_to(self.data_root):
            raise ValueError('Storage path escapes root')
        if must_exist and not target.exists():
            raise FileNotFoundError(target)
        return target

    def document(self, value):
        """Resolve explicit storage URIs and historical metadata paths without rewriting artifacts."""
        if isinstance(value, dict):
            return {k: self.document(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.document(v) for v in value]
        if isinstance(value, str):
            if value.startswith('storage://'):
                target = (self.data_root / value[len('storage://'):]).resolve()
                if not target.is_relative_to(self.data_root):
                    raise ValueError('Storage URI escapes root')
                return str(target)
            normalized = value.replace('\\', '/')
            legacy = self._config['storage'].get('legacy_repository_root', '').replace('\\', '/').rstrip('/')
            old_storage = legacy.rsplit('/', 1)[0] + '/credit-risk-data' if legacy else ''
            if old_storage and normalized.startswith(old_storage + '/'):
                return self.document('storage://' + normalized[len(old_storage) + 1:])
            if not legacy or not normalized.startswith(legacy + '/'):
                return value
            # Absolute references in immutable historical JSON use registered legacy suffixes.
            relative = normalized[len(legacy) + 1:]
            for prefix in ('data/raw', 'data/processed', 'models/champion_a', 'models/challengers', 'artifacts'):
                if relative == prefix or relative.startswith(prefix + '/'):
                    return str(self.external_path(relative))
        return value

    def portable_document(self, value):
        """New metadata uses storage URIs so Windows and container readers share identity."""
        if isinstance(value, dict):
            return {k: self.portable_document(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.portable_document(v) for v in value]
        if isinstance(value, str):
            root = self.data_root.as_posix().rstrip('/') + '/'
            normalized = value.replace('\\', '/')
            if normalized.startswith(root):
                return 'storage://' + normalized[len(root):]
        return value

    def get_legacy_compatibility_path(self, legacy_path: str | Path, allow_legacy_fallback: bool = False) -> Path:
        """Map a legacy repository relative path to the new data storage location.

        Supports explicit backward compatibility for existing notebooks and scripts.
        """
        mapped_rel = self.map_legacy_to_storage_relative(legacy_path)

        if mapped_rel:
            new_target = self.data_root / mapped_rel
            if new_target.exists():
                return new_target

        # If not mapped or target does not exist in new storage:
        legacy_full = (PROJECT_ROOT / legacy_path).resolve()
        if allow_legacy_fallback:
            if legacy_full.exists():
                logger.info(f"Using legacy compatibility fallback: {legacy_full}")
                return legacy_full

        raise FileNotFoundError(
            f"Path not found in external data storage: {mapped_rel or legacy_path}. "
            f"(Legacy fallback {'enabled' if allow_legacy_fallback else 'disabled'})"
        )


# Global singleton instance for easy import
_default_resolver: StorageResolver | None = None


def get_resolver() -> StorageResolver:
    global _default_resolver
    if _default_resolver is None:
        _default_resolver = StorageResolver()
    return _default_resolver


def get_data_root() -> Path:
    return get_resolver().data_root


def get_layer_path(layer_name: str) -> Path:
    return get_resolver().get_layer(layer_name)


def get_champion_artifact(artifact_name: str) -> Path:
    return get_resolver().get_champion_artifact(artifact_name)


def get_champion_v2_split(split_name: str, verify_sha256: bool = True) -> Path:
    return get_resolver().get_champion_v2_split(split_name, verify_sha256)


def get_feature_table(table_name: str) -> Path:
    return get_resolver().get_feature_table(table_name)


def resolve_path(layer_name: str, subpath: str | Path = "") -> Path:
    return get_resolver().resolve(layer_name, subpath)


def get_legacy_compatibility_path(legacy_path: str | Path, allow_legacy_fallback: bool = False) -> Path:
    return get_resolver().get_legacy_compatibility_path(legacy_path, allow_legacy_fallback)


def load_storage_config() -> dict[str, Any]:
    return get_resolver()._config


def external_path(legacy_path: str | Path, must_exist: bool = False) -> Path:
    return get_resolver().external_path(legacy_path, must_exist)
