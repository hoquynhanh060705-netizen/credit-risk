"""Benchmark isolation and categorical information-set checks; no model fit."""
import importlib.util
from pathlib import Path

import duckdb
import pytest


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[2] / 'scripts/catboost_baseline.py'
    spec = importlib.util.spec_from_file_location('catboost_baseline', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_holdout_values_do_not_expand_train_vocabulary(runner):
    vocabulary = ["O'Reilly", 'm:', 'a55475b1']
    original = vocabulary.copy()
    with duckdb.connect() as con:
        con.execute('CREATE TABLE input(feature VARCHAR)')
        con.executemany('INSERT INTO input VALUES (?)', [(v,) for v in [None, 'new', 'm:', "O'Reilly", 'a55475b1']])
        values = con.execute('SELECT ' + runner.categorical_sql('feature', vocabulary) + ' FROM input').fetchall()
    assert vocabulary == original
    # Unknown and NULL have the same information partition as champion native
    # negative codes, while real reserved-looking values and masked codes survive.
    assert values == [('m:',), ('m:',), ('v:m:',), ("v:O'Reilly",), ('v:a55475b1',)]


def test_publication_refuses_to_overwrite_old_artifact(runner, tmp_path):
    target = tmp_path / 'config.json'
    runner.save(target, {'seed': 42})
    fingerprint = runner.digest(target)
    with pytest.raises(FileExistsError):
        runner.save(target, {'seed': 43})
    assert runner.digest(target) == fingerprint


def test_single_cpu_baseline_and_probability_objective(runner):
    assert runner.CONFIG['random_seed'] == 42
    assert runner.CONFIG['thread_count'] == 2
    assert runner.CONFIG['task_type'] == 'CPU'
    assert runner.CONFIG['loss_function'] == 'Logloss'
    assert runner.CONFIG['auto_class_weights'] == 'None'
    assert runner.CONFIG['counter_calc_method'] == 'SkipTest'
    assert runner.CONFIG['nan_mode'] == 'Min'


def test_seed43_only_changes_seed_and_rejects_modified_reference(runner, tmp_path):
    runner.ROOT = tmp_path
    reference = tmp_path / 'baseline'
    reference.mkdir()
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'model.cbm').write_bytes(b'locked model')
    runner.save(reference / 'config.json', {'catboost': runner.CONFIG})
    runner.save(reference / 'preflight.json', {'model_directory': 'model'})
    runner.save(reference / 'baseline_lock.json', {
        'status': 'VALIDATED_BASELINE_LOCKED', 'seed': 42,
        'artifact_sha256': {'config.json': runner.digest(reference / 'config.json')},
        'model_sha256': runner.digest(model / 'model.cbm'),
    })
    seed43 = runner.seed_configuration(reference, 43)
    differences = {k: (runner.CONFIG[k], seed43[k]) for k in seed43 if runner.CONFIG[k] != seed43[k]}
    assert differences == {'random_seed': (42, 43)}
    assert runner.read(reference / 'config.json')['catboost']['random_seed'] == 42
    (model / 'model.cbm').write_bytes(b'modified model')
    with pytest.raises(ValueError, match='Seed-42 model changed'):
        runner.seed_configuration(reference, 43)
