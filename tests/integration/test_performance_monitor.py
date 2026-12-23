"""Exercise the separate release/reference/evaluation pipeline on synthetic files."""
import numpy as np
import pandas as pd
import pytest
from credit_risk.monitoring import performance as p


def test_separate_outcome_flow_and_reference_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'BASE', tmp_path)
    cfg = {'reference_id': 'synthetic_validation', 'minimum_class_count': 2, 'low_support_class_count': 30, 'warning_quantile': .90, 'critical_quantile': .99}
    monkeypatch.setattr(p, 'config', lambda: cfg)
    monkeypatch.setattr(p, 'context', lambda pred: {'feature_drift': 'NOT_AVAILABLE', 'score_drift': 'NOT_AVAILABLE'})
    raw = []
    for week in [53, 54]:
        y = np.tile([0, 1], 100)
        scores = np.where(y, .8, .2) if week == 53 else np.where(y, .7, .3)
        ids = np.arange(200)+week*1000
        predictions = pd.DataFrame({'case_id': ids, 'week_num': week, 'model_version': 'synthetic', 'risk_score': scores})
        cohort = f'validation_week_{week:03d}'
        destination = tmp_path/'stored_predictions'/cohort
        p.parquet(destination/'predictions.parquet', predictions)
        p.write_json(destination/'current.json', {'cohort_id': cohort, 'run_id': cohort, 'split': 'validation', 'week_num': week, 'path': str(destination/'predictions.parquet'), 'sha256': p.sha256(destination/'predictions.parquet'), 'model_version': 'synthetic'})
        raw.append(pd.DataFrame({'case_id': ids, 'WEEK_NUM': week, 'target': y}))
    source = tmp_path/'historical_outcomes.parquet'
    p.parquet(source, pd.concat(raw))
    assert p.evaluate('validation_week_053')['state'] == 'OUTCOME_NOT_AVAILABLE'
    for week in [53, 54]: p.release(f'validation_week_{week:03d}', source)
    ref = p.build_reference()
    assert ref['split'] == 'VALIDATION' and ref['case_count'] == 400
    assert len(ref['provenance']) == 2 and len(ref['calibration_weeks']) == 2
    assert ref['metrics']['roc_auc'] == 1
    assert ref['thresholds']['log_loss']['critical'] >= ref['thresholds']['log_loss']['warning']
    first = p.evaluate('validation_week_053')
    assert first['evaluation_status'] == 'OK'
    assert p.evaluate('validation_week_053')['action'] == 'SKIP'
    with pytest.raises(FileExistsError): p.build_reference()
    original = p.sha256(tmp_path/'reference/synthetic_validation/metadata.json')
    assert p.evaluate('validation_week_054')['evaluation_status'] == 'CRITICAL'
    assert p.sha256(tmp_path/'reference/synthetic_validation/metadata.json') == original
