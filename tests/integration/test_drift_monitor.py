"""Real committed weekly reports: identity/provenance; no rescoring or fitting."""
from pathlib import Path
import pytest

from credit_risk.monitoring import drift
from credit_risk.common.storage import external_path
from credit_risk.replay.pipeline import load_config,read_json


def test_real_report_idempotency_and_model_mismatch(tmp_path):
    root=Path(__file__).resolve().parents[2]
    reference=external_path('data/processed/monitoring/drift')/read_json(root/'configs/drift.json')['reference_id']/'metadata.json'
    if not reference.exists():pytest.skip('Local drift reference not installed')
    replay=load_config(root/'configs/replay_champion.json')
    record=read_json(external_path('data/processed/historical_replay_champion/metadata/week_010/success.json', must_exist=True))
    first=drift.monitor(replay,record,report_root=tmp_path);second=drift.monitor(replay,record,report_root=tmp_path)
    assert first['monitoring_run_id']==second['monitoring_run_id']
    assert first['monitored_feature_count']+first['excluded_feature_count']==108
    assert first['evaluation_scope']=='IN_REFERENCE_SANITY_CHECK'
    bad={**replay,'model':{**replay['model'],'version':'another_model'}}
    with pytest.raises(ValueError,match='champion mismatch'):
        drift.load_reference(read_json(root/'configs/drift.json'),bad)


def test_critical_dq_limits_interpretation(tmp_path):
    root=Path(__file__).resolve().parents[2]
    if not (external_path('data/processed/monitoring/drift')/read_json(root/'configs/drift.json')['reference_id']/'metadata.json').exists():pytest.skip('Local drift reference not installed')
    replay=load_config(root/'configs/replay_champion.json')
    record=read_json(external_path('data/processed/historical_replay_champion/metadata/week_010/success.json', must_exist=True))
    record['data_quality_post']={'critical_count':1,'overall_status':'CRITICAL','report_path':'injected_dq_test_context'}
    report=drift.monitor(replay,record,report_root=tmp_path)
    assert report['drift_interpretation_status']=='LIMITED_BY_DATA_QUALITY'
