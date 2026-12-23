"""Recovery publishes only complete, unchanged bundles; TEST is never rerun."""
import json

import pytest

from credit_risk.artifacts import sha256, write_json
from credit_risk.experiments.previous_set_publish import publish_completed_run


@pytest.fixture
def bundle(tmp_path):
    stage = tmp_path / 'data/processed/previous_set_runs/.fixture.staging'
    stage.mkdir(parents=True)
    (stage / 'reports').mkdir()
    names = ['candidate_lock.json', 'model.pt', 'control_model.pt',
             'predictions_test_B.parquet', 'predictions_test_C.parquet',
             'reports/summary.md', 'reports/validation_comparison.csv',
             'reports/test_comparison.csv', 'reports/seed_stability.csv',
             'reports/validation_depth_comparison.csv', 'reports/test_depth_comparison.csv']
    for name in names:
        (stage / name).write_bytes(b'validated fixture')
    lock_hash = sha256(stage / 'candidate_lock.json')
    write_json(stage / 'test_evaluation_receipt.json', {
        'status': 'SUCCESS', 'evaluation_calls': 1, 'lock_sha256': lock_hash})
    (tmp_path / 'input').write_bytes(b'unchanged input')
    (tmp_path / 'source').write_bytes(b'unchanged source')
    write_json(stage / 'run_manifest.json', {
        'status': 'SUCCESS', 'run_id': 'fixture', 'test_evaluation_calls': 1,
        'lock_sha256': lock_hash,
        'artifacts': {name: sha256(stage / name)
                      for name in names + ['test_evaluation_receipt.json']},
        'protected_input_sha256': {'input': sha256(tmp_path / 'input')},
        'source_code_sha256': {'source': sha256(tmp_path / 'source')},
    })
    return tmp_path, stage


def test_publish_verified_bundle_preserves_single_test_receipt(bundle):
    root, stage = bundle
    receipt_hash = sha256(stage / 'test_evaluation_receipt.json')
    final, manifest = publish_completed_run(root, 'fixture')
    assert not stage.exists()
    assert sha256(final / 'test_evaluation_receipt.json') == receipt_hash
    assert manifest['publication_recovery']['additional_test_evaluation_calls'] == 0
    report = root / manifest['report_directory']
    assert (report / 'summary.md').exists()
    for name, digest in manifest['artifacts'].items():
        path = root / name if name.startswith('reports/') else final / name
        assert sha256(path) == digest
    with pytest.raises(FileExistsError):
        publish_completed_run(root, 'fixture')


@pytest.mark.parametrize('changed', ['checkpoint', 'input', 'receipt', 'incomplete'])
def test_recovery_refuses_tampered_or_incomplete_bundle(bundle, changed):
    root, stage = bundle
    if changed == 'checkpoint':
        (stage / 'model.pt').write_bytes(b'changed')
    elif changed == 'input':
        (root / 'input').write_bytes(b'changed')
    elif changed == 'receipt':
        receipt = json.loads((stage / 'test_evaluation_receipt.json').read_text())
        receipt['evaluation_calls'] = 2
        write_json(stage / 'test_evaluation_receipt.json', receipt)
    else:
        manifest = json.loads((stage / 'run_manifest.json').read_text())
        del manifest['artifacts']['reports/summary.md']
        write_json(stage / 'run_manifest.json', manifest)
    with pytest.raises(ValueError):
        publish_completed_run(root, 'fixture')
    assert stage.exists()
    assert not (stage.parent / 'fixture').exists()
