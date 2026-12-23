"""Reproducible Phase 3C simulation; reuses stored scores, never infers/trains."""
from credit_risk.monitoring import performance as p
from credit_risk.common.storage import get_resolver


def main():
    p.import_stored()
    for path in sorted((p.BASE/'stored_predictions').glob('*/current.json')):
        p.release(path.parent.name)
    if not (p.BASE/'reference'/p.config()['reference_id']/'metadata.json').exists():
        p.build_reference()
    distributions = p.backtest()
    replay = []
    for week in [53, 73, 91]:
        cohort = f'replay_week_{week:03d}'
        p.release(cohort)
        first = p.evaluate(cohort)
        assert p.evaluate(cohort)['action'] == 'SKIP'
        replay.append(first)
    resolver = get_resolver()
    champion = p.read_json(resolver.get_champion_artifact('verification'))
    for path, checksum in champion['protected_sha256'].items():
        relative = path.replace('\\', '/').split('/Credit Risk/', 1)[1]
        if relative == 'src/credit_risk/baseline.py':
            resolved = resolver.data_root/'06_metadata/lineage/champion_a_source/baseline.py'
        elif relative.startswith('notebooks/'):
            resolved = p.ROOT/relative
        else:
            resolved = resolver.external_path(relative, must_exist=True)
        assert p.sha256(resolved) == checksum
    p.write_json(p.ROOT/'docs/performance_real_results.json', {'distributions': distributions, 'replay_weeks': replay, 'protected_artifacts': 'UNCHANGED_SHA256', 'rerun': 'SKIP_NO_DUPLICATE', 'training': False, 'rescoring': False})
    print('Phase 3C backtest and replay evaluations complete; protected artifacts unchanged.')


if __name__ == '__main__':
    main()
