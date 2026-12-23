"""Synthetic raw batches; scoring stubs are explicit, never champion evidence."""
import json
from pathlib import Path

import duckdb
import numpy as np
import pytest

from credit_risk.replay import pipeline as p
from credit_risk.contracts import qi, qs


@pytest.fixture
def config(tmp_path):
    root = Path(__file__).resolve().parents[2]
    template = p.read_json(root/'configs/historical_replay.json')
    raw = tmp_path/'raw'
    raw.mkdir()
    with duckdb.connect() as con:
        for name, schema, files in [('base', template['base_schema'], ['train_base.parquet']),
                                    *[(n, i['schema'], i['files']) for n, i in template['sources'].items()]]:
            fields = []
            for column, dtype in schema:
                expression = ('id' if column == 'case_id' else '10 + id - 1' if column == 'WEEK_NUM'
                    else "DATE '2020-01-01' + CAST(id AS INTEGER)" if column == 'date_decision'
                    else '0' if column in {'num_group1', 'target'} else 'NULL')
                fields.append(f'CAST({expression} AS {dtype}) AS {qi(column)}')
            for index, file in enumerate(files):
                # Empty shard and absent case history are valid; source file absence is not.
                predicate = 'id < 0' if index else 'id = 1' if name not in {'base', 'static'} else 'id > 0'
                con.execute('COPY (SELECT '+', '.join(fields)+' FROM range(1, 3) t(id) WHERE '+predicate
                            +f') TO {qs(str(raw/file))} (FORMAT PARQUET)')
    cfg_path = tmp_path/'config.json'
    p.configure(root, cfg_path, raw=raw, output=tmp_path/'output')
    return p.load_config(cfg_path)


def test_normal_next_rerun_and_target_isolation(config, monkeypatch):
    calls = []
    def scoring_stub(con, cfg):
        cols = {r[0] for r in con.execute('DESCRIBE features').fetchall()}
        assert 'target' not in cols
        calls.append(con.execute('SELECT DISTINCT WEEK_NUM FROM features').fetchall())
        return np.full(con.execute('SELECT COUNT(*) FROM features').fetchone()[0], .2)
    monkeypatch.setattr(p, 'score', scoring_stub)
    first = p.run_week(config, 10)
    following = p.run_week(config, 11)
    again = p.run_week(config, 10)
    assert first['status'] == following['status'] == 'SUCCESS'
    assert again['skipped'] and len(calls) == 2
    assert calls == [[(10,)], [(11,)]]
    with duckdb.connect() as con:
        path = following['outputs']['features']['path']
        row = con.execute('SELECT prev_application_count, person_record_count, cba_record_count, has_credit_bureau_a FROM read_parquet(?)', [path]).fetchone()
        assert row == (None, None, 0, 0)
        pred = first['outputs']['predictions']['path']
        assert con.execute('SELECT COUNT(*), COUNT(DISTINCT case_id) FROM read_parquet(?)', [pred]).fetchone() == (1, 1)


def test_invalid_week_records_failure(config):
    with pytest.raises(ValueError, match='empty base'):
        p.run_week(config, 999)
    runs = list((Path(config['output_root'])/'metadata/week_999').glob('*.json'))
    assert len(runs) == 1 and p.read_json(runs[0])['status'] == 'FAILED'


def test_missing_source_fails_not_no_history(config):
    (Path(config['raw_root'])/'train_person_1.parquet').unlink()
    with pytest.raises(FileNotFoundError):
        p.run_week(config, 10, features_only=True)
    assert not (Path(config['output_root'])/'incoming/week_010/manifest.json').exists()


def test_incoming_tamper_fails(config):
    manifest = p.release_week(config, 10)
    Path(manifest['sources']['person']['path']).write_bytes(b'broken')
    with pytest.raises(ValueError, match='integrity/schema'):
        p.run_week(config, 10, features_only=True)


def test_features_only_rerun_and_missing_champion(config):
    first = p.run_week(config, 10, features_only=True)
    assert first['status'] == 'SUCCESS' and first['scoring_status'] == 'DEFERRED'
    assert first['prediction_rows_created'] == 0
    assert p.run_week(config, 10, features_only=True)['skipped']
    with pytest.raises(ValueError, match='Champion weights missing'):
        p.run_week(config, 10)
    assert not (Path(config['output_root'])/'metadata/week_010/success.json').exists()


def test_scoring_schema_and_train_vocabulary(config, tmp_path, monkeypatch):
    weights, preprocessing = tmp_path/'test.txt', tmp_path/'pre.json'
    weights.write_text('explicit test double, not a trained model')
    p.write_json(preprocessing, {'predictors': ['amount', 'category'], 'categorical_vocabulary': {'category': ['known']}})
    config['model'] = {'path': str(weights), 'sha256': p.sha256(weights),
        'preprocessing_path': str(preprocessing), 'preprocessing_sha256': p.sha256(preprocessing),
        'feature_names': ['amount', 'category']}
    class BoosterDouble:
        def __init__(self, **kwargs): pass
        def feature_name(self): return ['amount', 'category']
        def num_feature(self): return 2
        def predict(self, matrix, **kwargs):
            assert matrix[:, 1].tolist() == [0, -2, -1]
            assert np.isnan(matrix[2, 0])
            return np.array([.1, .2, .3])
    monkeypatch.setattr(p.lgb, 'Booster', BoosterDouble)
    with duckdb.connect() as con:
        con.execute("CREATE TABLE features AS SELECT * FROM (VALUES (1, 2., 'known'), (2, 3., 'unseen'), (3, NULL, NULL)) t(case_id, amount, category)")
        assert p.score(con, config).tolist() == [.1, .2, .3]
        con.execute('ALTER TABLE features DROP COLUMN amount')
        with pytest.raises(ValueError, match='schema mismatch'):
            p.score(con, config)


def test_force_replaces_pointer_and_lock_excludes_concurrency(config):
    first = p.run_week(config, 10, features_only=True)
    second = p.run_week(config, 10, force=True, features_only=True)
    assert first['run_id'] != second['run_id']
    latest = p.read_json(Path(config['output_root'])/'metadata/week_010/features_success.json')
    assert latest['run_id'] == second['run_id']
    with p.batch_lock(config, 10):
        with pytest.raises(RuntimeError, match='already running'):
            p.run_week(config, 10, features_only=True)
