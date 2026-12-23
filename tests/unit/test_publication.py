import json
from pathlib import Path

import pytest

from credit_risk.common.publication import publish_bundle, read_publication
from credit_risk.common.storage import StorageResolver


def bundle(tmp_path):
    stage = tmp_path/'stage'
    (stage/'master_feature_audit').mkdir(parents=True)
    (stage/'master_features.parquet').write_bytes(b'fixture-master')
    (stage/'model_dataset.parquet').write_bytes(b'fixture-model')
    (stage/'master_feature_audit/master_summary.json').write_text(json.dumps({'notebook_end_to_end':'PASS'}))
    return stage, StorageResolver(data_root=tmp_path/'external')


def test_layers_idempotency_and_payload_validation(tmp_path):
    stage, resolver = bundle(tmp_path)
    record = publish_bundle(stage, 'master', 'r1', lineage={'input':'locked'}, resolver=resolver)
    assert record['files']['master_features.parquet']['path'].startswith('03_gold/')
    assert record['files']['master_feature_audit/master_summary.json']['path'].startswith('06_metadata/')
    assert publish_bundle(stage, 'master', 'r1', lineage={'input':'locked'}, resolver=resolver) == record
    target = resolver.data_root/record['files']['master_features.parquet']['path']
    target.write_bytes(b'corrupt fixture')
    with pytest.raises(ValueError, match='payload mismatch'):
        read_publication('master', 'r1', resolver)


def test_collision_preserves_existing_payload_and_never_commits(tmp_path):
    stage, resolver = bundle(tmp_path)
    target = resolver.publication_paths('master','r1')['datasets']/'model_dataset.parquet'
    target.parent.mkdir(parents=True); target.write_bytes(b'locked')
    with pytest.raises(FileExistsError):
        publish_bundle(stage, 'master', 'r1', lineage={}, resolver=resolver)
    assert target.read_bytes() == b'locked'
    assert not resolver.publication_paths('master','r1')['commit'].exists()


def test_interrupted_commit_is_not_visible_and_can_resume(tmp_path, monkeypatch):
    import credit_risk.common.publication as module
    stage, resolver = bundle(tmp_path)
    real_link = module.os.link
    commit = resolver.publication_paths('master','r1')['commit']
    def fail_commit(source, dest):
        if Path(dest) == commit:
            raise OSError('injected commit interruption')
        return real_link(source, dest)
    monkeypatch.setattr(module.os, 'link', fail_commit)
    with pytest.raises(OSError, match='interruption'):
        publish_bundle(stage, 'master', 'r1', lineage={}, resolver=resolver)
    with pytest.raises(FileNotFoundError):
        read_publication('master', 'r1', resolver)
    assert not list(commit.parent.glob('*.tmp.*'))
    monkeypatch.setattr(module.os, 'link', real_link)
    assert publish_bundle(stage, 'master', 'r1', lineage={}, resolver=resolver)['status']=='COMMITTED'


def test_protected_run_and_incomplete_bundle_are_rejected(tmp_path):
    stage, resolver = bundle(tmp_path)
    with pytest.raises(ValueError, match='pinned'):
        publish_bundle(stage, 'v2', resolver._config['champion']['run_id'], lineage={}, resolver=resolver)
    with pytest.raises(ValueError, match='Incomplete'):
        publish_bundle(stage, 'v2', 'candidate', lineage={}, resolver=resolver)
    assert not resolver.data_root.exists()
