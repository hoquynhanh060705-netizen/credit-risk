import importlib.util
from pathlib import Path

import duckdb
import pytest

from credit_risk.monitoring import data_quality as dq
from credit_risk.replay import pipeline as p

spec=importlib.util.spec_from_file_location('replay_test_fixture',Path(__file__).with_name('test_historical_replay.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
config=module.config


def test_pipeline_monitoring_and_pre_block(config,tmp_path,monkeypatch):
    reference=tmp_path/'ref.json';p.write_json(reference,{'version':'test','metrics':{}})
    settings=tmp_path/'dq.json';p.write_json(settings,{'output_root':str(tmp_path/'reports'),
        'reference_path':str(reference),'reference_sha256':p.sha256(reference),
        'replay_root':config['output_root'],'columns':{},'strict_schema':True})
    monkeypatch.setattr(dq,'SETTINGS',settings)
    good=p.run_week(config,10,features_only=True)
    assert good['data_quality_pre']['overall_status']=='OK'
    assert good['data_quality_post']['overall_status']=='OK'
    manifest=p.release_week(config,11)
    base=Path(manifest['base']['path'])
    with duckdb.connect() as con:
        con.read_parquet(str(base)).create('copied')
        con.execute('INSERT INTO copied SELECT * FROM copied')
        base.unlink()
        p.export(con,'copied',base)
    manifest['base']['sha256']=p.sha256(base)
    p.write_json(Path(config['output_root'])/'incoming/week_011/manifest.json',manifest)
    with pytest.raises(ValueError,match='CRITICAL data quality'):
        p.run_week(config,11,features_only=True)
    summaries=[p.read_json(x) for x in (tmp_path/'reports').rglob('summary.json')]
    assert any(s['week_num']==11 and s['critical_count']>0 and s['action']=='BLOCK' for s in summaries)
    assert not (Path(config['output_root'])/'metadata/week_011/features_success.json').exists()
