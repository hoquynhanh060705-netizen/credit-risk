"""Check real weekly predictions against champion inference on frozen V2 rows."""
import json
import argparse
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if str(root / 'src') not in sys.path:
    sys.path.insert(0, str(root / 'src'))

import duckdb
import lightgbm as lgb
import numpy as np

from credit_risk.baseline import load_matrix
from credit_risk.common.storage import get_champion_v2_split, external_path
from credit_risk.replay.pipeline import load_config, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[1]
    config = load_config(root/'configs/replay_champion.json')
    pre = read_json(config['model']['preprocessing_path'])
    booster = lgb.Booster(model_str=Path(config['model']['path']).read_text(encoding='utf-8'))
    splits = [str(get_champion_v2_split(s)) for s in ('train', 'validation', 'test')]
    report = {'status': 'PASS', 'model_version': config['model']['version'], 'weeks': {}}
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        con.read_parquet(splits).create_view('offline')
        for week in (10, 11):
            record = read_json(external_path(f'data/processed/historical_replay_champion/metadata/week_{week:03d}/success.json', must_exist=True))
            predictions = con.read_parquet(record['outputs']['predictions']['path']).order('case_id').df()
            assert record['status'] == record['scoring_status'] == 'SUCCESS'
            assert predictions.case_id.is_unique and len(predictions) == record['records_received']
            assert predictions.week_num.eq(week).all()
            assert predictions.model_version.eq(config['model']['version']).all()
            con.register('prediction_ids', predictions[['case_id']])
            con.execute('CREATE OR REPLACE TEMP VIEW input_replay AS SELECT o.* FROM offline o SEMI JOIN prediction_ids USING(case_id)')
            matrix, meta = load_matrix(con, 'replay', pre['predictors'], pre['categorical_vocabulary'])
            assert np.array_equal(meta.case_id.to_numpy(), predictions.case_id.to_numpy())
            expected = booster.predict(matrix, num_threads=2)
            difference = np.abs(predictions.risk_score.to_numpy()-expected)
            assert difference.max() <= 1e-12
            report['weeks'][str(week)] = {'rows': len(predictions), 'status': 'PASS',
                'max_absolute_prediction_error_vs_frozen_v2': float(difference.max()),
                'risk_score_min': float(predictions.risk_score.min()),
                'risk_score_max': float(predictions.risk_score.max()),
                'predictions_path': record['outputs']['predictions']['path']}
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
