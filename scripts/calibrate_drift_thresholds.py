"""Audit natural TRAIN-week variation; calibrate all features, never replay-only tuning."""
from pathlib import Path
from credit_risk.common.storage import external_path, get_champion_artifact, get_champion_v2_split
from collections import defaultdict
import numpy as np
from credit_risk.artifacts import sha256
from credit_risk.replay.pipeline import read_json,write_json
from credit_risk.monitoring.drift_metrics import severity

ROOT=Path(__file__).resolve().parents[1]


def main():
    config=read_json(ROOT/'configs/drift.json')
    directory=external_path('data/processed/monitoring/drift')/config['reference_id']
    backtest=read_json(directory/'backtest.json');values=defaultdict(list)
    for week in backtest['weeks']:
        for f in week['features']:values[f['feature']].append(f['value'])
    thresholds={n:{'psi_warning':max(config['psi_warning'],float(np.quantile(v,.95))),
        'psi_critical':max(config['psi_critical'],float(max(v))+1e-12),'reference_weeks':len(v)} for n,v in values.items()}
    destination=directory.parent/(config['reference_id']+'_thresholds_v1.json')
    if destination.exists(): raise FileExistsError('Threshold artifact immutable')
    write_json(destination,{'version':'train_weekly_thresholds_v1','reference_id':config['reference_id'],
        'reference_metadata_sha256':sha256(directory/'metadata.json'),'backtest_sha256':sha256(directory/'backtest.json'),
        'rule':'warning=max(0.10,TRAIN-week p95); critical=max(0.25,TRAIN-week max+1e-12)','features':thresholds})
    config.update(feature_threshold_policy='train_weekly_envelope',threshold_artifact=str(destination),
        threshold_sha256=sha256(destination),feature_threshold_overrides={})
    write_json(ROOT/'configs/drift.json',config)
    for week in backtest['weeks']:
        for f in week['features']:f['severity']=severity(f['value'],thresholds[f['feature']])
        week['warning_features']=sum(f['severity']=='WARNING' for f in week['features'])
        week['critical_features']=sum(f['severity']=='CRITICAL' for f in week['features'])
        week['top_drifting_features']=sorted(week['features'],key=lambda f:f['value'],reverse=True)[:5]
    for level in ('warning','critical'):
        backtest[level+'_week_count']=sum(w[level+'_features']>0 for w in backtest['weeks'])
    backtest['feature_thresholds']=thresholds
    backtest['threshold_policy']='Per-feature TRAIN natural-variation envelope; score thresholds unchanged'
    write_json(ROOT/'docs/drift_train_backtest_calibrated.json',backtest)
    print({k:backtest[k] for k in ['warning_week_count','critical_week_count','score_warning_week_count','score_critical_week_count']})


if __name__=='__main__':main()
