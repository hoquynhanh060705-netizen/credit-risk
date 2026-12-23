"""Read-only verification of locked Champion assets and complete holdout parity."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    import duckdb
    import lightgbm as lgb
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from credit_risk.baseline import load_matrix
    from credit_risk.common.storage import get_resolver
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    resolver = get_resolver()
    model = resolver.get_champion_artifact('model_file')
    read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
    manifest = read(model.parent / 'manifest.json')
    verified = read(model.parent / 'verification.json')
    # Preserve the historical source lock while checking that the inference transform did not change.
    snapshot = resolver.data_root / '06_metadata/lineage/champion_a_source/baseline.py'
    def transform(path):
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        return ast.dump(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'load_matrix'), include_attributes=False)
    assert transform(snapshot) == transform(ROOT / 'src/credit_risk/baseline.py')
    result = {'status': 'PASS', 'artifacts': {}, 'protected': {}, 'splits': {}, 'parity': {}}
    for name, spec in manifest['artifacts'].items():
        external = model.parent / name
        assert digest(external) == spec['sha256'], name
        assert external.stat().st_size == spec['size'], name
        result['artifacts'][name] = spec['sha256']
    for original, expected in verified['protected_sha256'].items():
        relative = original.replace('\\', '/').split('/Credit Risk/', 1)[1]
        if relative == 'src/credit_risk/baseline.py':
            external = resolver.data_root / '06_metadata/lineage/champion_a_source/baseline.py'
        elif relative.startswith('notebooks/'):
            external = ROOT / relative
        else:
            external = resolver.external_path(relative, True)
        assert digest(external) == expected, relative
        result['protected'][relative] = expected
    pre = read(model.parent / 'preprocessing_manifest.json')
    features = read(model.parent / 'feature_list.json')
    booster = lgb.Booster(model_str=model.read_text(encoding='utf-8'))
    assert features == pre['predictors'] == booster.feature_name()
    assert len(features) == booster.num_feature() == 108
    assert booster.current_iteration() == 234
    result.update(features=108, iterations=234, model_version=manifest['model_version'])
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        for split in ('train', 'validation', 'test'):
            path = resolver.get_champion_v2_split(split)
            relation = con.read_parquet(str(path))
            result['splits'][split] = {'sha256': digest(path), 'columns': len(relation.columns), 'rows': relation.count('*').fetchone()[0]}
            if split == 'train':
                continue
            relation.create_view('input_' + split)
            matrix, meta = load_matrix(con, split, pre['predictors'], pre['categorical_vocabulary'])
            scores = booster.predict(matrix, num_threads=2)
            baseline_path = resolver.external_path('data/processed/model_runs/' + manifest['baseline_run_id'] + '/predictions_' + split + '.parquet', True)
            baseline = con.read_parquet(str(baseline_path)).filter("model = 'lightgbm'").order('case_id').df()
            assert np.array_equal(meta.case_id, baseline.case_id)
            assert np.array_equal(meta.target, baseline.y_true)
            error = float(np.abs(scores - baseline.y_score.to_numpy()).max())
            auc = float(roc_auc_score(meta.target, scores))
            assert error <= verified['prediction_atol']
            assert abs(auc - verified['metrics'][split]['ROC_AUC']) <= verified['metric_atol']
            result['parity'][split] = {'rows': len(meta), 'max_absolute_error': error, 'exact_equal': bool(np.array_equal(scores, baseline.y_score)), 'ROC_AUC': auc}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in ('protected', 'artifacts')}, indent=2))


if __name__ == '__main__':
    main()
