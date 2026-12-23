"""Verify weekly replay features against unchanged NB03–07 offline outputs."""
import argparse
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if str(root / 'src') not in sys.path:
    sys.path.insert(0, str(root / 'src'))

import duckdb

from credit_risk.contracts import qi
from credit_risk.common.storage import external_path
from credit_risk.master_table.build import discover_sources
from credit_risk.replay.pipeline import load_config, read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/historical_replay.json')
    parser.add_argument('--weeks', nargs='+', type=int, default=[10, 11])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[1]
    config = load_config(args.config)
    sources, _ = discover_sources(root)
    report = {'simulation': 'HISTORICAL_REPLAY', 'scoring': 'NOT_VERIFIED_CHAMPION_MISSING', 'weeks': {}}
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        for week in args.weeks:
            target = Path(config['output_root'])/'metadata'/f'week_{week:03d}'/'features_success.json'
            if not target.exists():
                target = external_path(f'data/processed/historical_replay/metadata/week_{week:03d}/features_success.json', must_exist=True)
            success = read_json(target)
            con.read_parquet(success['outputs']['features']['path']).create_view('batch', replace=True)
            row_count, unique, distinct_weeks = con.execute('SELECT COUNT(*), COUNT(DISTINCT case_id), COUNT(DISTINCT WEEK_NUM) FROM batch').fetchone()
            assert row_count == unique == success['feature_rows_created'] and distinct_weeks == 1
            assert con.execute('SELECT MIN(WEEK_NUM),MAX(WEEK_NUM) FROM batch').fetchone() == (week, week)
            checks = []
            for source in sources:
                con.read_parquet(str(source['file_path'])).create_view('offline', replace=True)
                schema = con.execute('DESCRIBE offline').fetchall()
                batch_types = dict((n, t) for n, t, *_ in con.execute('DESCRIBE batch').fetchall())
                conditions = []
                for name, dtype, *_ in schema:
                    if name == 'case_id':
                        continue
                    assert batch_types[name] == dtype, (name, dtype, batch_types[name])
                    left, right = 'b.'+qi(name), 'o.'+qi(name)
                    if dtype in {'FLOAT', 'DOUBLE', 'REAL'}:
                        conditions.append(f'(({left} IS NULL) != ({right} IS NULL)) OR '
                            f'ABS({left}-{right}) > 1e-10*GREATEST(1,ABS({right}))')
                    else:
                        conditions.append(f'{left} IS DISTINCT FROM {right}')
                failures = con.execute('SELECT COUNT(*) FROM batch b LEFT JOIN offline o USING(case_id) WHERE '
                                       'o.case_id IS NULL OR '+ ' OR '.join(conditions)).fetchone()[0]
                checks.append({'source': source['source_name'], 'columns': len(schema)-1,
                               'different_rows': failures, 'status': 'PASS' if failures == 0 else 'FAIL'})
            report['weeks'][str(week)] = {'rows': row_count, 'checks': checks}
    report['status'] = 'PASS' if all(c['status'] == 'PASS' for w in report['weeks'].values() for c in w['checks']) else 'FAIL'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
