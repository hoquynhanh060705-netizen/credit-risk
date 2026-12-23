"""External-input replay/scoring/monitoring proof in an isolated temporary checkout.

Never trains. Refuses to write outside --work-dir; never changes source payloads.
The temporary checkout has no legacy data/models/artifacts directories.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def worker(root, work, storage, legacy_root):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / 'src'))
    os.environ['CREDIT_RISK_DATA_ROOT'] = str(storage)
    blocked = []

    def guard(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if str(path).upper().endswith('NUL'):
                return
            mode, flags = args[1:3]
            write = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
            if write and not path.is_relative_to(work):
                blocked.append(str(path)); raise PermissionError('Write outside verification work directory')
            if not write and any(path.is_relative_to(legacy_root / name) for name in ('data', 'models', 'artifacts')):
                blocked.append(str(path)); raise PermissionError('Legacy payload read forbidden')
    sys.addaudithook(guard)
    from credit_risk.common.storage import get_resolver
    from credit_risk.replay import pipeline as replay
    from credit_risk.monitoring import performance
    from credit_risk.orchestration import tasks
    import duckdb
    import numpy as np

    resolver = get_resolver()
    fresh = work / 'fresh_config.json'
    configured = replay.read_json(root/'configs/replay_champion.json')
    assert Path(configured['output_root']).resolve().is_relative_to(storage)
    configured['output_root'] = str(work/'replay')
    replay.write_json(fresh, configured)
    # Only temporary configuration/output roots change; model, FE recipes and refs do not.
    shutil.copy2(fresh, root/'configs/replay_champion.json')
    dq = replay.read_json(root/'configs/data_quality.json')
    dq.update(replay_root=str(work/'replay'), output_root=str(work/'dq'))
    replay.write_json(root/'configs/data_quality.json', dq)
    drift = replay.read_json(root/'configs/drift.json')
    drift['output_root'] = str(work/'drift')
    replay.write_json(root/'configs/drift.json', drift)
    original_performance = performance.BASE
    performance.BASE = work/'performance'
    reference_id = performance.config()['reference_id']
    source_reference = original_performance/'reference'/reference_id/'metadata.json'
    replay.write_json(performance.BASE/'reference'/reference_id/'metadata.json', replay.read_json(source_reference))
    tasks.ORCHESTRATION_ROOT = work/'orchestration'
    cfg = tasks.configuration()
    assert Path(cfg['raw_root']).resolve().is_relative_to(storage)
    for key in ('path', 'preprocessing_path', 'provenance_path'):
        assert Path(cfg['model'][key]).resolve().is_relative_to(storage)
    meta = tasks.validate_parameters({'week_num': 10, 'release_outcome': True})
    scored = tasks.run_replay_pipeline(meta)
    checked = tasks.verify_outputs(scored)
    receipt = tasks.finalize(checked, 'scoring')
    released = tasks.release_outcome(meta)
    validated = tasks.validate_outcome(released)
    evaluated = tasks.evaluate_performance(validated)
    tasks.verify_performance_report(evaluated)
    perf_receipt = tasks.finalize(evaluated, 'evaluation')
    repeat = tasks.run_replay_pipeline(meta)
    assert repeat['status'] == 'SKIP'
    record = replay.read_json(Path(cfg['output_root'])/'metadata/week_010/success.json')
    frozen = resolver.external_path('data/processed/historical_replay_champion/metadata/week_010/success.json', True)
    baseline = replay.read_json(frozen)
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        current = con.read_parquet(record['outputs']['predictions']['path']).order('case_id').df()
        expected = con.read_parquet(baseline['outputs']['predictions']['path']).order('case_id').df()
    assert np.array_equal(current.case_id, expected.case_id)
    error = float(np.abs(current.risk_score.to_numpy()-expected.risk_score.to_numpy()).max())
    assert error <= 1e-12
    result = dict(status='PASS', legacy_directories_absent=all(not (root/n).exists() for n in ('data','models','artifacts')),
                  rows=len(current), max_absolute_error=error, scoring_receipt=receipt['receipt_path'],
                  performance_receipt=perf_receipt['receipt_path'], rerun=repeat['status'],
                  data_quality=record['data_quality_post']['overall_status'], drift=record['drift_monitoring']['score_status'],
                  blocked_access_attempts=blocked,
                  scope='Real TRAIN week 10; external immutable inputs; isolated temporary outputs; no Airflow scheduler or OS namespace isolation')
    assert not blocked
    (work/'runtime_result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-dir', required=True, type=Path)
    parser.add_argument('--storage-root', required=True, type=Path)
    parser.add_argument('--worker-root', type=Path)
    parser.add_argument('--legacy-root', type=Path)
    args = parser.parse_args()
    work, storage = args.work_dir.resolve(), args.storage_root.resolve()
    if args.worker_root:
        worker(args.worker_root.resolve(), work, storage, args.legacy_root.resolve())
        return
    work.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    checkout = work/'checkout'; checkout.mkdir()
    for name in ('src','configs'):
        shutil.copytree(root/name, checkout/name, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (checkout/'notebooks').mkdir()
    shutil.copy2(root/'notebooks/03_credit_bureau_a_feature_engineering.ipynb', checkout/'notebooks/03_credit_bureau_a_feature_engineering.ipynb')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--work-dir', str(work),
                             '--storage-root', str(storage), '--worker-root', str(checkout), '--legacy-root', str(root)], env=env)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
