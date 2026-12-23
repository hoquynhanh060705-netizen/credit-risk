import numpy as np
import pandas as pd
import pytest
from credit_risk.monitoring import performance as p

CFG = {'minimum_class_count': 2, 'low_support_class_count': 30}


def population(n=400):
    y = np.tile([0, 1], n//2)
    pred = pd.DataFrame({'case_id': np.arange(n), 'week_num': 73, 'risk_score': np.where(y, .9, .1), 'model_version': 'test'})
    outcome = pd.DataFrame({'case_id': np.arange(n), 'week_num': 73, 'target': y})
    return pred, outcome


def reference():
    return {'metrics': {'roc_auc': .8, 'average_precision': .8, 'log_loss': .4, 'brier': .1, 'gini': .6}, 'thresholds': {n: {'warning': .05, 'critical': .1} for n in [*p.NAMES, 'gini']}}


@pytest.mark.parametrize('scenario,expected', [('perfect', 'OK'), ('random', 'CRITICAL'), ('inverted', 'CRITICAL')])
def test_controlled_predictions(scenario, expected):
    pred, out = population()
    if scenario == 'random': pred['risk_score'] = np.random.default_rng(42).uniform(size=len(pred))
    if scenario == 'inverted': pred['risk_score'] = 1-pred.risk_score
    joined = p.align(pred, out.sample(frac=1, random_state=5), 73, 'test')
    support, metrics, reason = p.calculate(joined, CFG)
    assert reason is None
    assert metrics['gini'] == 2*metrics['roc_auc']-1
    assert p.severity('roc_auc', metrics['roc_auc'], reference())[0] == expected
    if scenario == 'perfect':
        assert metrics['roc_auc'] == metrics['average_precision'] == 1
        assert metrics['log_loss'] == pytest.approx(-np.log(.9))
        assert metrics['brier'] == pytest.approx(.01)
    if scenario == 'random': assert abs(metrics['roc_auc']-.5) < .1
    if scenario == 'inverted': assert metrics['roc_auc'] == 0


def test_one_class_and_low_support():
    pred, out = population()
    out['target'] = 0
    support, values, reason = p.calculate(p.align(pred, out, 73, 'test'), CFG)
    assert all(v is None for v in values.values()) and reason
    out.loc[:4, 'target'] = 1
    support, values, reason = p.calculate(p.align(pred, out, 73, 'test'), CFG)
    assert support['sample_support'] == 'LOW_SAMPLE_SUPPORT'
    assert reason is None


@pytest.mark.parametrize('problem', ['missing_target', 'missing_prediction', 'missing_outcome', 'duplicate_prediction', 'duplicate_outcome', 'week', 'model', 'probability', 'leakage', 'null_case', 'invalid_target'])
def test_alignment_rejects_bad_inputs(problem):
    pred, out = population()
    if problem == 'missing_target': out.loc[0, 'target'] = np.nan
    if problem == 'missing_prediction': pred = pred.iloc[1:]
    if problem == 'missing_outcome': out = out.iloc[1:]
    if problem == 'duplicate_prediction': pred = pd.concat([pred, pred.iloc[:1]])
    if problem == 'duplicate_outcome': out = pd.concat([out, out.iloc[:1]])
    if problem == 'week': out.loc[0, 'week_num'] = 74
    if problem == 'model': pred.loc[0, 'model_version'] = 'wrong'
    if problem == 'probability': pred.loc[0, 'risk_score'] = 2
    if problem == 'leakage': pred['target'] = out.target
    if problem == 'null_case': pred.loc[0, 'case_id'] = np.nan
    if problem == 'invalid_target': out.loc[0, 'target'] = 2
    with pytest.raises(ValueError): p.align(pred, out, 73, 'test')


@pytest.mark.parametrize('metric,value,expected', [('roc_auc', .8, 'OK'), ('roc_auc', .73, 'WARNING'), ('roc_auc', .6, 'CRITICAL'), ('log_loss', .48, 'WARNING'), ('log_loss', .6, 'CRITICAL'), ('roc_auc', None, 'NOT_EVALUABLE')])
def test_severity_direction_and_reference(metric, value, expected):
    status, delta = p.severity(metric, value, reference())
    assert status == expected
    assert delta == (None if value is None else value-reference()['metrics'][metric])


def environment(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'BASE', tmp_path)
    monkeypatch.setattr(p, 'config', lambda: {**CFG, 'reference_id': 'fixture'})
    monkeypatch.setattr(p, 'context', lambda pred: {'feature_drift': 'CRITICAL', 'score_drift': 'OK', 'drift_monitoring_run_id': 'drift-1'})
    pred, out = population()
    pp = tmp_path/'pred.parquet'; op = tmp_path/'out.parquet'
    p.parquet(pp, pred); p.parquet(op, out)
    metadata = {'path': str(pp), 'sha256': p.sha256(pp), 'week_num': 73, 'model_version': 'test', 'run_id': 'r1', 'split': 'test', 'cohort_id': 'test_week_073'}
    monkeypatch.setattr(p, 'prediction', lambda cohort: metadata)
    ref = {**reference(), 'reference_id': 'fixture', 'config_hash': p.digest(p.config()), 'model_version': 'test'}
    p.write_json(tmp_path/'reference/fixture/metadata.json', ref)
    return metadata, op, out


def test_release_timing_persistence_idempotency_and_changed_outcome(tmp_path, monkeypatch):
    pred, op, out = environment(tmp_path, monkeypatch)
    cohort = 'test_week_073'
    assert p.evaluate(cohort)['state'] == 'OUTCOME_NOT_AVAILABLE'
    p.write_json(tmp_path/'released_outcomes'/cohort/'current.json', {'path': str(op), 'sha256': p.sha256(op), 'prediction_sha256': pred['sha256']})
    first = p.evaluate(cohort)
    assert first['state'] == 'EVALUATED'
    assert p.evaluate(cohort)['action'] == 'SKIP'
    directory = p.Path(first['report_path'])
    assert {x.name for x in directory.iterdir()} == {'summary.json', 'metrics.json', 'alerts.json', 'context.json'}
    assert p.read_json(directory/'context.json')['drift_monitoring_run_id'] == 'drift-1'
    out['target'] = 1-out.target
    p.parquet(op, out)
    p.write_json(tmp_path/'released_outcomes'/cohort/'current.json', {'path': str(op), 'sha256': p.sha256(op), 'prediction_sha256': pred['sha256']})
    second = p.evaluate(cohort)
    assert second['monitoring_run_id'] != first['monitoring_run_id']
    assert second['evaluation_status'] == 'CRITICAL'
    alerts = p.read_json(p.Path(second['report_path'])/'alerts.json')
    assert all({'alert_id', 'monitoring_run_id', 'run_id', 'week_num', 'metric_name', 'metric_value', 'reference_value', 'delta', 'severity', 'case_count', 'positive_count', 'message', 'created_at'} <= set(a) for a in alerts)


def test_artifact_tampering_rejected(tmp_path, monkeypatch):
    pred, op, out = environment(tmp_path, monkeypatch)
    p.write_json(tmp_path/'released_outcomes/test_week_073/current.json', {'path': str(op), 'sha256': 'bad', 'prediction_sha256': pred['sha256']})
    with pytest.raises(ValueError, match='integrity'): p.evaluate('test_week_073')


def test_query_week_filter(tmp_path, monkeypatch, capsys):
    import sys, json
    monkeypatch.setattr(p, 'BASE', tmp_path)
    for week in [53, 73, 91]:
        p.write_json(tmp_path/f'reports/week_{week:03d}/test/r/summary.json', {'week_num': week, 'cohort_id': str(week), 'reference_id': 'r', 'config_hash': 'c', 'created_at': '2026-10-07'})
    monkeypatch.setattr(sys, 'argv', ['performance', 'query', '--start-week', '73', '--end-week', '91'])
    p.main()
    assert [r['week_num'] for r in json.loads(capsys.readouterr().out)] == [73, 91]

def test_explicit_release_is_idempotent_and_filters_week(tmp_path, monkeypatch):
    pred, op, out = environment(tmp_path, monkeypatch)
    source = tmp_path/'raw_simulation.parquet'
    raw = out.rename(columns={'week_num': 'WEEK_NUM'})
    extra = pd.DataFrame({'case_id': [9999], 'WEEK_NUM': [91], 'target': [1]})
    p.parquet(source, pd.concat([raw, extra]))
    first = p.release('test_week_073', source)
    second = p.release('test_week_073', source)
    assert first == second
    released = p.frame(first['path'])
    assert len(released) == 400 and released.week_num.eq(73).all()
    assert 'target' not in p.frame(pred['path'])
    raw.loc[0, 'target'] = 1
    p.parquet(source, raw)
    changed = p.release('test_week_073', source)
    assert changed['sha256'] != first['sha256']
    assert p.Path(first['path']).exists()


def test_one_class_persists_null_metrics(tmp_path, monkeypatch):
    pred, op, out = environment(tmp_path, monkeypatch)
    out['target'] = 1
    p.parquet(op, out)
    p.write_json(tmp_path/'released_outcomes/test_week_073/current.json', {'path': str(op), 'sha256': p.sha256(op), 'prediction_sha256': pred['sha256']})
    summary = p.evaluate('test_week_073')
    assert summary['evaluation_status'] == 'NOT_EVALUABLE'
    rows = p.read_json(p.Path(summary['report_path'])/'metrics.json')
    assert all(r['metric_value'] is None and r['reason'] for r in rows)


def test_reference_cannot_be_rebuilt_silently(tmp_path, monkeypatch):
    environment(tmp_path, monkeypatch)
    with pytest.raises(FileExistsError): p.build_reference()
    refpath = tmp_path/'reference/fixture/metadata.json'
    ref = p.read_json(refpath); ref['config_hash'] = 'changed'; p.write_json(refpath, ref)
    pred = p.prediction('test_week_073'); op = tmp_path/'out.parquet'
    p.write_json(tmp_path/'released_outcomes/test_week_073/current.json', {'path': str(op), 'sha256': p.sha256(op), 'prediction_sha256': pred['sha256']})
    with pytest.raises(ValueError, match='Reference config'): p.evaluate('test_week_073')
