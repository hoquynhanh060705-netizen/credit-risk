"""Publish an already evaluated NB15 bundle without fitting or accessing TEST.

Recovery is allowed only after the runner persisted a complete SUCCESS manifest.
Every recorded artifact, protected input and experiment source must still match.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from credit_risk.artifacts import sha256, write_json


def _contained(directory, relative):
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError('Manifest path escapes its directory')
    return path


def publish_completed_run(root, run_id):
    root = Path(root).resolve()
    parent = root / 'data/processed/previous_set_runs'
    stage = _contained(parent, f'.{run_id}.staging')
    final = _contained(parent, run_id)
    report = _contained(root / 'reports/previous_application_set_experiment', run_id)
    if final.exists() or report.exists():
        raise FileExistsError('Refusing to overwrite a published run or report')
    manifest = json.loads((stage / 'run_manifest.json').read_text(encoding='utf-8'))
    receipt = json.loads((stage / 'test_evaluation_receipt.json').read_text(encoding='utf-8'))
    lock_hash = sha256(stage / 'candidate_lock.json')
    if (manifest['status'] != 'SUCCESS' or manifest['run_id'] != run_id
            or manifest['test_evaluation_calls'] != 1
            or receipt['status'] != 'SUCCESS' or receipt['evaluation_calls'] != 1
            or manifest['lock_sha256'] != lock_hash or receipt['lock_sha256'] != lock_hash):
        raise ValueError('A complete validated single-TEST bundle is required')
    artifacts = manifest['artifacts']
    required = {'candidate_lock.json', 'test_evaluation_receipt.json', 'model.pt',
                'control_model.pt', 'predictions_test_B.parquet', 'predictions_test_C.parquet',
                'reports/summary.md', 'reports/validation_comparison.csv',
                'reports/test_comparison.csv', 'reports/seed_stability.csv',
                'reports/validation_depth_comparison.csv', 'reports/test_depth_comparison.csv'}
    if not required.issubset(artifacts):
        raise ValueError('Incomplete artifact manifest')
    for relative, expected in artifacts.items():
        if sha256(_contained(stage, relative)) != expected:
            raise ValueError('Artifact changed: ' + relative)
    for group in ('protected_input_sha256', 'source_code_sha256'):
        for relative, expected in manifest[group].items():
            if sha256(_contained(root, relative)) != expected:
                raise ValueError('Protected input or training source changed: ' + relative)
    # No training, inference or metric recomputation happens during publication.
    manifest['publication_recovery'] = {
        'reason': 'Original process exited after validated manifest, before publication',
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'additional_training_calls': 0,
        'additional_test_evaluation_calls': 0,
        'publisher_sha256': sha256(Path(__file__)),
    }
    manifest['report_directory'] = report.relative_to(root).as_posix()
    manifest['artifacts'] = {
        (manifest['report_directory'] + '/' + key[len('reports/'):]
         if key.startswith('reports/') else key): digest
        for key, digest in artifacts.items()
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    stage.replace(final)
    (final / 'reports').replace(report)
    write_json(final / 'run_manifest.json', manifest)
    return final, manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    final, _ = publish_completed_run(args.root, args.run_id)
    print('PUBLISHED WITHOUT RE-EVALUATION: ' + str(final))
