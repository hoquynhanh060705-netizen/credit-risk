import hashlib
import json
from pathlib import Path

import duckdb
import pytest
import yaml

from credit_risk.common.storage import StorageResolver


def locked_fixture(tmp_path):
    root = tmp_path / 'store'; root.mkdir()
    run = 'locked_run'
    split = root / '03_gold/champion_v2_marts' / run / 'train.parquet'
    split.parent.mkdir(parents=True)
    with duckdb.connect() as con:
        con.execute('COPY (SELECT 1::BIGINT AS case_id) TO ? (FORMAT PARQUET)', [str(split)])
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    meta = root / 'split.json'
    meta.write_text(json.dumps(dict(run_id=run, splits={'train': {'rows': 1, 'schema': [['case_id', 'BIGINT']]}})))
    verify = root / 'verification.json'
    verify.write_text(json.dumps({'protected_sha256': {f'old/{run}/train.parquet': sha(split)}}))
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps({'artifacts': {'split_metadata.json': {'sha256': sha(meta)}, 'verification.json': {'sha256': sha(verify)}}}))
    config = {'storage': {}, 'champion': {'run_id': run, 'manifest': 'manifest.json', 'split_metadata': 'split.json', 'verification': 'verification.json', 'v2_splits': {'train': split.relative_to(root).as_posix(), 'train_sha256': sha(split)}}}
    path = tmp_path / 'storage.yaml'; path.write_text(yaml.safe_dump(config))
    return root, path, config, split


def test_locked_split_validates_hash_schema_run_and_population(tmp_path):
    root, path, config, split = locked_fixture(tmp_path)
    assert StorageResolver(path, root).get_champion_v2_split('train') == split


@pytest.mark.parametrize('fault', ['missing_hash', 'bad_hash', 'wrong_run', 'corrupt_payload', 'missing_payload', 'metadata_tamper', 'disabled_verification'])
def test_split_fails_closed(tmp_path, fault):
    root, path, config, split = locked_fixture(tmp_path)
    if fault == 'missing_hash': config['champion']['v2_splits'].pop('train_sha256')
    elif fault == 'bad_hash': config['champion']['v2_splits']['train_sha256'] = '0' * 64
    elif fault == 'wrong_run': config['champion']['run_id'] = 'other'
    elif fault == 'corrupt_payload': split.write_bytes(b'bad')
    elif fault == 'missing_payload': split.unlink()
    elif fault == 'metadata_tamper': (root / 'split.json').write_text('{}')
    path.write_text(yaml.safe_dump(config))
    with pytest.raises((ValueError, FileNotFoundError)):
        StorageResolver(path, root).get_champion_v2_split('train', verify_sha256=fault != 'disabled_verification')


def test_directory_writes_and_missing_reads_are_distinct(tmp_path):
    resolver = StorageResolver(data_root=tmp_path)
    path = resolver.external_path('data/processed/historical_replay_champion')
    assert path == tmp_path / '05_artifacts/predictions/historical_replay_champion'
    assert not path.exists()
    with pytest.raises(FileNotFoundError):
        resolver.external_path('data/processed/historical_replay_champion', must_exist=True)
    with pytest.raises(FileNotFoundError):
        resolver.get_legacy_compatibility_path('data/raw/train_base.parquet')
    with pytest.raises(ValueError):
        resolver.document('storage://../../escape')


def test_metadata_portability_preserves_keys_and_explicit_fixture_paths(tmp_path):
    resolver = StorageResolver(data_root=tmp_path / 'external')
    physical = resolver.document('storage://05_artifacts/predictions/new.json')
    document = {physical: {'path': physical, 'fixture': str(tmp_path / 'data/processed/fixture.json')}}
    portable = resolver.portable_document(document)
    assert physical in portable
    assert portable[physical]['path'] == 'storage://05_artifacts/predictions/new.json'
    assert resolver.document(portable) == document
