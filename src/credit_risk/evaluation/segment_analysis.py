"""Descriptive TEST segment analysis using existing, locked LightGBM scores.

Bin fitting reads only record counts. Targets/scores enter metric calculation
after overall reproduction and segment definitions have been established.
"""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from credit_risk.artifacts import check_physical_schema, sha256, write_json
from credit_risk.contracts import qi, schema
from credit_risk.quality.joins import guarded_left_join
from credit_risk.quality.keys import check_keys, check_population, check_required_columns
from credit_risk.quality.results import require, result
from credit_risk.temporal.split import check_decision_dates


BASELINE_RUN_ID = '20261005T185700_73caf4be66'
HISTORY = {
    'credit_bureau_a': ('cba_record_count', 'has_credit_bureau_a'),
    'credit_bureau_b': ('cbb_record_count', 'has_credit_bureau_b'),
    'previous_application': ('prev_application_count', None),
    'person': ('person_record_count', None),
}
OBSERVED_FIELDS = {
    'cba_active_limit_observed_count': 'credit_bureau_a',
    'cba_closed_limit_observed_count': 'credit_bureau_a',
    'cbb_active_limit_observed_count': 'credit_bureau_b',
}
RATIO_FIELDS = {
    'prev_credit_amount_missing_ratio': 'previous_application',
    'prev_main_income_missing_ratio': 'previous_application',
    'person_main_income_missing_ratio': 'person',
}
SEGMENT_COLUMNS = tuple(dict.fromkeys([
    *[column for pair in HISTORY.values() for column in pair if column],
    *OBSERVED_FIELDS, *RATIO_FIELDS, 'static_primary_income_missing_flag',
]))
METRIC_MAP = {
    'rows': 'n_cases', 'positive_rate': 'default_rate', 'ROC_AUC': 'roc_auc',
    'PR_AUC': 'average_precision', 'BRIER': 'brier_score',
    'LOG_LOSS': 'log_loss', 'mean_prediction': 'mean_prediction',
}


@dataclass(frozen=True)
class SegmentConfig:
    min_cases: int = 1000
    min_positives: int = 50
    min_negatives: int = 50
    depth_quantiles: tuple[float, ...] = (0.25, 0.5, 0.75)
    overall_metric_tolerance: float = 1e-12

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in
               (self.min_cases, self.min_positives, self.min_negatives)):
            raise ValueError('Reliability minimums must be positive integers')
        quantiles = self.depth_quantiles
        if not quantiles or tuple(sorted(set(quantiles))) != tuple(quantiles):
            raise ValueError('Depth quantiles must be nonempty, unique and increasing')
        if any(not math.isfinite(q) or not 0 < q < 1 for q in quantiles):
            raise ValueError('Depth quantiles must be strictly between zero and one')
        if not math.isfinite(self.overall_metric_tolerance) or self.overall_metric_tolerance < 0:
            raise ValueError('Invalid reproduction tolerance')


def fit_depth_bins(record_counts, quantiles=(0.25, 0.5, 0.75)):
    """Empirical inverse-CDF quantiles among cases with records; never split ties.

    Duplicate cut points and a cut at the maximum are removed. Integer intervals
    partition positive counts; the final interval remains open-ended. No target
    or prediction argument is accepted by this function.
    """
    counts = pd.to_numeric(pd.Series(record_counts), errors='raise')
    observed = counts.dropna()
    if ((observed < 0) | (observed != np.floor(observed)) | ~np.isfinite(observed)).any():
        raise ValueError('Record counts must be finite nonnegative integers or NULL')
    distribution = counts[counts > 0].value_counts().sort_index()
    histogram = [{'record_count': int(value), 'n_cases': int(n)} for value, n in distribution.items()]
    total = int(distribution.sum())
    quantile_values, cuts, bins = [], [], []
    if total:
        cumulative = distribution.cumsum()
        maximum = int(distribution.index.max())
        for q in quantiles:
            if not math.isfinite(q) or not 0 < q < 1:
                raise ValueError('Invalid quantile')
            rank = max(1, math.ceil(q * total))
            value = int(cumulative[cumulative >= rank].index[0])
            quantile_values.append({'quantile': float(q), 'record_count': value})
            if value < maximum and value not in cuts:
                cuts.append(value)
        lower = 1
        for upper in [*cuts, None]:
            label = (str(lower) if lower == upper else f'{lower}-{upper}') if upper is not None else f'{lower}+'
            in_bin = distribution.index >= lower
            if upper is not None:
                in_bin &= distribution.index <= upper
            values = distribution[in_bin]
            bins.append(dict(label=label, lower_inclusive=lower, upper_inclusive=upper,
                observed_min=int(values.index.min()), observed_max=int(values.index.max()),
                n_cases=int(values.sum())))
            if upper is not None:
                lower = upper + 1
    return dict(method='empirical_inverse_cdf_quantiles', fit_population='TEST_CASES_WITH_HISTORY',
        quantiles=list(quantiles), quantile_values=quantile_values, distinct_cut_points=cuts,
        tie_policy='Equal record counts always remain in the same bin; duplicate cuts are removed',
        target_used=False, predictions_used=False, performance_used=False,
        history_cases=total, histogram=histogram, bins=bins)


def _presence(frame):
    presence = {}
    for source, (count_column, flag_column) in HISTORY.items():
        values = frame[count_column]
        observed = values.dropna()
        if ((observed < 0) | (observed != np.floor(observed)) | ~np.isfinite(observed)).any():
            raise ValueError('Invalid record counts: ' + count_column)
        if flag_column:
            if values.isna().any() or frame[flag_column].isna().any() or not frame[flag_column].isin([0,1]).all():
                raise ValueError('Invalid Bureau presence/count contract: ' + source)
            present = frame[flag_column].eq(1)
            if not present.equals(values.gt(0)):
                # dtype differences are irrelevant to boolean contract equality.
                if not np.array_equal(present.to_numpy(), values.gt(0).to_numpy()):
                    raise ValueError('Presence/count disagreement: ' + source)
        else:
            if (observed <= 0).any():
                raise ValueError('Zero is not a valid joined-history count: ' + count_column)
            present = values.notna()
        presence[source] = present.to_numpy(dtype=bool)
    return presence


def build_segments(frame, config=SegmentConfig()):
    """Define membership using only the approved TEST input columns and anchor."""
    required = {'date_decision', *SEGMENT_COLUMNS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError('Missing segmentation columns: ' + str(sorted(missing)))
    presence = _presence(frame)
    definitions = dict(config=asdict(config), depth={}, history_presence={}, field_coverage={},
        source_coverage={'sources': list(HISTORY), 'denominator': 4,
            'static_excluded': 'Application-level table, not a history source'},
        source_patterns={'flag_order': list(HISTORY), 'groups': 'Observed combinations only'},
        time_periods={'column': 'date_decision', 'frequency': 'calendar_month',
            'partial_months': 'Explicit first/last observed dates; do not extrapolate'},
        membership_inputs=list(sorted(required)), target_used_for_membership=False,
        score_used_for_membership=False, interpretation='DESCRIPTIVE_NON_CAUSAL',
        rankings={'metrics':['roc_auc','average_precision'],
            'eligible':'RELIABLE and PRIMARY; invariant dimensions excluded',
            'overlap_policy':'Identical case_id populations shown once; CSV dimensional rows retained'})
    segments = []

    def add(family, dimension, labels):
        labels = np.asarray(labels, dtype=str)
        groups = sorted(np.unique(labels))
        for group in groups:
            segments.append(dict(family=family, dimension=dimension, segment=group,
                mask=labels == group, comparison_role='PRIMARY' if len(groups)>1 else 'DESCRIPTIVE_ONLY_INVARIANT'))

    for source, (count_column, flag_column) in HISTORY.items():
        available = presence[source]
        definitions['history_presence'][source] = dict(count_column=count_column,
            flag_column=flag_column, no_history_rule=f'{flag_column}=0' if flag_column else f'{count_column} IS NULL',
            history_cases=int(available.sum()), no_history_cases=int((~available).sum()),
            comparison_role='PRIMARY' if available.any() and (~available).any() else 'DESCRIPTIVE_ONLY_INVARIANT')
        add('history_presence', source, np.where(available, 'WITH_HISTORY', 'NO_HISTORY'))
        definition = fit_depth_bins(frame[count_column], config.depth_quantiles)
        definition['column'] = count_column
        definition['no_history_rule'] = definitions['history_presence'][source]['no_history_rule']
        definitions['depth'][source] = definition
        labels = np.full(len(frame), 'NO_HISTORY', dtype=object)
        counts = frame[count_column].fillna(0).to_numpy()
        for interval in definition['bins']:
            mask = available & (counts >= interval['lower_inclusive'])
            if interval['upper_inclusive'] is not None:
                mask &= counts <= interval['upper_inclusive']
            labels[mask] = interval['label']
        add('history_depth', source, labels)
    source_count = sum(presence.values())
    add('source_coverage', 'history_sources', [f'{n}_OF_4' for n in source_count])
    patterns = ['|'.join(f'{name}={int(presence[name][i])}' for name in HISTORY) for i in range(len(frame))]
    add('source_patterns', 'history_sources', patterns)
    for column, source in OBSERVED_FIELDS.items():
        values = frame[column]
        if values.isna().any() or (values < 0).any() or (values > frame[HISTORY[source][0]]).any():
            raise ValueError('Invalid observed-count coverage: ' + column)
        labels = np.where(~presence[source], 'NO_HISTORY', np.where(values.gt(0), 'OBSERVED', 'HISTORY_WITHOUT_OBSERVATION'))
        definitions['field_coverage'][column] = dict(source=source, type='observed_count',
            groups=['NO_HISTORY','HISTORY_WITHOUT_OBSERVATION','OBSERVED'])
        add('field_coverage', column, labels)
    for column, source in RATIO_FIELDS.items():
        values = frame[column]
        available = presence[source]
        if values[available].isna().any() or not values[available].between(0,1).all() or values[~available].notna().any():
            raise ValueError('Invalid missing-ratio coverage: ' + column)
        labels = np.where(~available, 'NO_HISTORY', np.where(values.eq(0), 'NONE_MISSING',
            np.where(values.eq(1), 'ALL_MISSING', 'PARTLY_MISSING')))
        definitions['field_coverage'][column] = dict(source=source, type='missing_ratio',
            groups={'NO_HISTORY':'No source records', 'NONE_MISSING':'ratio=0',
                'PARTLY_MISSING':'0<ratio<1', 'ALL_MISSING':'ratio=1'})
        add('field_coverage', column, labels)
    column = 'static_primary_income_missing_flag'
    if frame[column].isna().any() or not frame[column].isin([0,1]).all():
        raise ValueError('Invalid Static missing flag')
    add('field_coverage', column, np.where(frame[column].eq(1), 'MISSING', 'OBSERVED'))
    definitions['field_coverage'][column] = dict(source='static', type='missing_flag', groups={'OBSERVED':0,'MISSING':1})
    dates = pd.to_datetime(frame.date_decision, errors='raise')
    if dates.isna().any():
        raise ValueError('Missing decision anchor')
    add('time_periods', 'date_decision', dates.dt.to_period('M').astype(str))
    for segment in (s for s in segments if s['family']=='time_periods'):
        selected = dates[segment['mask']]
        first, last = selected.min(), selected.max()
        month = first.to_period('M')
        definitions['time_periods'].setdefault('periods', {})[segment['segment']] = dict(
            observed_start=first.date().isoformat(), observed_end=last.date().isoformat(),
            partial_month=dates.min()>month.start_time or dates.max().normalize()<month.end_time.normalize())
    # Every dimension must be a partition, with exactly one assignment per case.
    dimensions = {(s['family'],s['dimension']) for s in segments}
    for family, dimension in dimensions:
        masks = [s['mask'] for s in segments if s['family']==family and s['dimension']==dimension]
        if not np.all(np.sum(masks, axis=0)==1):
            raise ValueError('Invalid segment partition: ' + str((family,dimension)))
    return definitions, segments


def segment_metrics(y_true, y_score, config=SegmentConfig(), overall=None):
    """Same metric definitions as baseline; single-class discrimination is NA."""
    y, score = np.asarray(y_true), np.asarray(y_score, dtype=float)
    if y.ndim!=1 or score.ndim!=1 or len(y)!=len(score) or not np.isin(y,[0,1]).all():
        raise ValueError('Invalid binary targets')
    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError('Invalid cached probabilities')
    n, positives = len(y), int(y.sum())
    negatives = n-positives
    both = positives>0 and negatives>0
    reasons = []
    for value, minimum, name in [(n,config.min_cases,'cases'),
            (positives,config.min_positives,'positives'), (negatives,config.min_negatives,'negatives')]:
        if value < minimum:
            reasons.append(f'{name}<{minimum}')
    metrics = dict(n_cases=n, positives=positives, negatives=negatives,
        default_rate=float(y.mean()) if n else None,
        roc_auc=float(roc_auc_score(y,score)) if both else None,
        average_precision=float(average_precision_score(y,score)) if both else None,
        brier_score=float(brier_score_loss(y,score)) if n else None,
        log_loss=float(log_loss(y,score,labels=[0,1])) if n else None,
        mean_prediction=float(score.mean()) if n else None,
        status='INSUFFICIENT_SAMPLE' if reasons else 'RELIABLE',
        reliability_reason='; '.join(reasons))
    for column, output in [('roc_auc','delta_roc_auc_vs_overall'), ('average_precision','delta_ap_vs_overall')]:
        metrics[output] = metrics[column]-overall[column] if overall is not None and metrics[column] is not None and overall[column] is not None else None
    ap, rate = metrics['average_precision'], metrics['default_rate']
    metrics['ap_to_default_rate_ratio'] = ap/rate if ap is not None and rate else None
    return metrics


def analyze_segments(frame, expected_metrics, config=SegmentConfig()):
    """Reproduce overall first, then freeze feature-only definitions and evaluate."""
    overall = segment_metrics(frame.y_true, frame.y_score, config)
    checks = []
    for baseline_key, output_key in METRIC_MAP.items():
        expected, actual = float(expected_metrics[baseline_key]), overall[output_key]
        difference = abs(actual-expected) if actual is not None else float('inf')
        check = result('overall_reproduction', output_key, actual, expected,
            int(difference > config.overall_metric_tolerance), 'Locked TEST metric reproduction')
        checks.append(require(check))
    # Remove outcomes/scores entirely from the bin/membership API call.
    definitions, segments = build_segments(frame[['date_decision', *SEGMENT_COLUMNS]], config)
    overall['delta_roc_auc_vs_overall'] = overall['delta_ap_vs_overall'] = 0.0
    rows = []
    for segment in segments:
        mask = segment['mask']
        metrics = segment_metrics(frame.y_true.to_numpy()[mask], frame.y_score.to_numpy()[mask], config, overall)
        keys = np.sort(frame.case_id.to_numpy()[mask]).astype('<i8')
        population_fingerprint = hashlib.sha256(keys.tobytes()).hexdigest()
        rows.append(dict(model='lightgbm', split='test',
            **{k:v for k,v in segment.items() if k!='mask'}, **metrics,
            population_fingerprint=population_fingerprint,
            rank_eligible=metrics['status']=='RELIABLE' and segment['comparison_role']=='PRIMARY'))
    table = pd.DataFrame(rows)
    tables = {'overall_metrics': pd.DataFrame([dict(model='lightgbm',split='test',**overall)])}
    for family in ['history_presence','history_depth','source_coverage','source_patterns','field_coverage','time_periods']:
        tables[family] = table.loc[table.family==family].reset_index(drop=True)
    for column in ('observed_start','observed_end','partial_month'):
        tables['time_periods'][column] = tables['time_periods'].segment.map(
            lambda period: definitions['time_periods']['periods'][period][column])
    return tables, definitions, checks


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _contained_path(directory, relative):
    directory = Path(directory).resolve()
    path = (directory / str(relative).replace('\\','/')).resolve()
    if not path.is_relative_to(directory):
        raise ValueError('Manifest path escapes directory: ' + str(path))
    return path


def _verify_artifact(directory, manifest, key):
    entry = manifest['artifacts'][key]
    path = _contained_path(directory, entry['path'])
    if not path.is_file() or sha256(path) != entry['sha256']:
        raise ValueError('Artifact hash mismatch: ' + str(path))
    return path


def load_locked_test(root, baseline_run_id=BASELINE_RUN_ID):
    """Read the run's linked TEST, never a latest/globbed replacement split."""
    root = Path(root).resolve()
    directory = _contained_path(root/'data/processed/model_runs', baseline_run_id)
    model_path = directory/'model_run_manifest.json'
    model_manifest = _read_json(model_path)
    if model_manifest.get('status')!='SUCCESS' or model_manifest.get('run_id')!=baseline_run_id:
        raise ValueError('Baseline must be the requested SUCCESS run')
    if model_manifest.get('preferred_baseline')!='lightgbm' or model_manifest.get('test_evaluation_calls')!=1:
        raise ValueError('Expected validation-locked LightGBM with one recorded TEST prediction call')
    baseline_source = root/'src/credit_risk/baseline.py'
    if sha256(baseline_source)!=model_manifest['source_code_sha256']:
        raise ValueError('Baseline source differs from the recorded run')
    for relative, expected in model_manifest['source_sha256'].items():
        path = _contained_path(root, relative)
        if not path.is_file() or sha256(path)!=expected:
            raise ValueError('Baseline source artifact changed: ' + str(path))
    for key in model_manifest['artifacts']:
        _verify_artifact(directory, model_manifest, key)
    lock_path = _verify_artifact(directory, model_manifest, 'model_lock')
    lock = _read_json(lock_path)
    if sha256(lock_path)!=model_manifest['model_lock_sha256'] or lock.get('selected_using')!='VALIDATION_ONLY':
        raise ValueError('Invalid validation model lock')
    if lock.get('preferred_baseline')!='lightgbm' or lock.get('thresholds')!=model_manifest['thresholds']:
        raise ValueError('Model choice or locked thresholds differ')
    v2_directory = _contained_path(root/'data/processed/runs', model_manifest['input_v2_run_id'])
    v2_path = v2_directory/'run_manifest.json'
    v2_manifest = _read_json(v2_path)
    if v2_manifest.get('status')!='SUCCESS' or v2_manifest.get('quality_status')!='PASS':
        raise ValueError('Linked V2 run must have SUCCESS/PASS status')
    if v2_manifest.get('run_id')!=model_manifest['input_v2_run_id']:
        raise ValueError('Linked V2 run ID mismatch')
    test_path = _verify_artifact(v2_directory, v2_manifest, 'test')
    selection = _read_json(v2_directory/'selection_manifest.json')
    if not set(SEGMENT_COLUMNS) <= set(selection['selected_predictors']):
        raise ValueError('Segment fields must be existing locked model inputs')
    predictions_path = _verify_artifact(directory, model_manifest, 'predictions_test')
    metrics_path = _verify_artifact(directory, model_manifest, 'metrics_summary')
    # Protect all current processed artifacts, notebooks and existing core source.
    protected = {p for p in (root/'data/processed').rglob('*') if p.is_file()}
    protected.update((root/'notebooks').glob('*.ipynb'))
    protected.update((root/'src').rglob('*.py'))
    protected.add(root/'pyproject.toml')
    hashes = {p:sha256(p) for p in sorted(protected)}
    checks = []
    with duckdb.connect() as con:
        con.execute("SET memory_limit='1GB'")
        con.execute('SET threads=2')
        for path in (test_path, predictions_path, metrics_path):
            checks.append(require(check_physical_schema(con, path)))
        con.read_parquet(str(test_path)).create_view('locked_test')
        checks += [require(check_keys(con,'locked_test')),
                   require(check_required_columns(con,'locked_test',['case_id','target','date_decision',*SEGMENT_COLUMNS])),
                   require(check_decision_dates(con,'locked_test'))]
        actual_rows = con.execute('SELECT COUNT(*) FROM locked_test').fetchone()[0]
        expected_rows = model_manifest['split_rows']['test']
        checks.append(require(result('test_rows','locked_test',actual_rows,expected_rows,
            int(actual_rows!=expected_rows or actual_rows!=v2_manifest['splits']['test']['rows']),
            'Both recorded runs must identify the same TEST population')))
        invalid = con.execute('SELECT COUNT(*) FROM locked_test WHERE target IS NULL OR target NOT IN (0,1)').fetchone()[0]
        checks.append(require(result('targets','locked_test',invalid,0,invalid,'Binary TEST target')))
        cutoff = v2_manifest['boundaries']['validation_end_date']
        invalid = con.execute('SELECT COUNT(*) FROM locked_test WHERE TRY_CAST(date_decision AS DATE)<=CAST(? AS DATE)', [cutoff]).fetchone()[0]
        checks.append(require(result('test_boundary','locked_test',invalid,0,invalid,'Use the existing temporal TEST boundary')))
        con.read_parquet(str(predictions_path)).create_view('all_predictions')
        checks.append(require(check_required_columns(con,'all_predictions',
            ['model','case_id','date_decision','y_true','y_score','y_pred'])))
        con.execute("CREATE VIEW locked_predictions AS SELECT * EXCLUDE(model) FROM all_predictions WHERE model='lightgbm'")
        checks += [require(check_keys(con,'locked_predictions')),
                   require(check_population(con,'locked_test','locked_predictions')),
                   require(check_decision_dates(con,'locked_predictions'))]
        projection = ', '.join(map(qi, SEGMENT_COLUMNS))
        con.execute('CREATE VIEW segment_inputs AS SELECT case_id, target AS input_target, '
                    'date_decision AS input_date_decision, '+projection+' FROM locked_test')
        checks += guarded_left_join(con,'locked_predictions','segment_inputs','evaluation_cases')
        mismatches = con.execute('SELECT COUNT(*) FROM evaluation_cases WHERE '
            'y_true IS DISTINCT FROM input_target OR date_decision IS DISTINCT FROM input_date_decision').fetchone()[0]
        checks.append(require(result('target_date_consistency','evaluation_cases',mismatches,0,mismatches,
            'Prediction target/date must match its linked TEST input')))
        invalid = con.execute('SELECT COUNT(*) FROM evaluation_cases WHERE y_score IS NULL '
            'OR NOT isfinite(y_score) OR y_score<0 OR y_score>1').fetchone()[0]
        checks.append(require(result('cached_scores','evaluation_cases',invalid,0,invalid,
            'Cached probabilities are finite and in [0,1]; no clipping')))
        mismatches = con.execute('SELECT COUNT(*) FROM evaluation_cases WHERE '
            'y_pred IS DISTINCT FROM CAST(y_score>=? AS INTEGER)', [lock['thresholds']['lightgbm']]).fetchone()[0]
        checks.append(require(result('cached_threshold','evaluation_cases',mismatches,0,mismatches,
            'Existing predicted labels match the locked validation threshold')))
        con.read_parquet(str(metrics_path)).create_view('recorded_metrics')
        expected = con.execute("SELECT * FROM recorded_metrics WHERE model='lightgbm' AND split='test'").df()
        if len(expected)!=1:
            raise ValueError('Expected exactly one recorded LightGBM TEST metrics row')
        frame = con.execute('SELECT * FROM evaluation_cases ORDER BY case_id').df()
    provenance = dict(baseline_run_id=baseline_run_id, input_v2_run_id=model_manifest['input_v2_run_id'],
        prediction_path=predictions_path.relative_to(root).as_posix(),
        test_path=test_path.relative_to(root).as_posix(), thresholds=lock['thresholds'],
        original_test_evaluation_calls=model_manifest['test_evaluation_calls'],
        temporal_capabilities=_read_json(v2_directory/'temporal_capability_matrix.json'))
    return frame, expected.iloc[0].to_dict(), checks, hashes, provenance


def ranked_segments(tables, metric='roc_auc', descending=False):
    """Descriptive ranking; insufficient and invariant segments never enter it."""
    frame = pd.concat([table for name,table in tables.items() if name!='overall_metrics'], ignore_index=True)
    frame = frame.loc[frame.rank_eligible & frame[metric].notna()]
    # The same case population can appear as presence, depth, coverage and pattern.
    # Preserve all dimensional tables but present each identical population once.
    priority = {name:i for i,name in enumerate([
        'history_presence','history_depth','source_coverage','source_patterns','field_coverage','time_periods'])}
    frame = frame.assign(_priority=frame.family.map(priority))
    return (frame.sort_values([metric,'_priority','dimension','segment'],
            ascending=[not descending,True,True,True])
        .drop_duplicates('population_fingerprint').drop(columns='_priority').reset_index(drop=True))


def _markdown_rows(frame):
    columns = ['family','dimension','segment','n_cases','positives','roc_auc','average_precision','default_rate','delta_roc_auc_vs_overall']
    lines = ['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
    for row in frame[columns].itertuples(index=False, name=None):
        lines.append('| '+' | '.join(f'{v:.6f}' if isinstance(v,float) else str(v).replace('|',' / ') for v in row)+' |')
    return '\n'.join(lines)


def summarize_analysis(tables, definitions, provenance):
    overall = tables['overall_metrics'].iloc[0]
    text = ['# Phase 0B: descriptive LightGBM segment analysis', '',
        f"Locked baseline: `{provenance['baseline_run_id']}`; linked V2: `{provenance['input_v2_run_id']}`.",
        'Existing TEST probabilities only. No fitting, prediction generation, threshold changes or feature engineering.', '',
        f"Overall: {overall.n_cases:,} cases, {overall.positives:,} defaults; "
        f"ROC-AUC={overall.roc_auc:.6f}, AP={overall.average_precision:.6f}, "
        f"Brier={overall.brier_score:.6f}, log loss={overall.log_loss:.6f}, "
        f"default rate={overall.default_rate:.6f}, mean prediction={overall.mean_prediction:.6f}.",
        'All recorded overall metrics reproduced within the declared floating-point tolerance.', '',
        '## Depth bins', '',
        'Empirical inverse-CDF Q25/Q50/Q75 among cases with positive record counts. '
        'Duplicate quantile cuts collapse; equal counts are never split. '
        'No target, scores or performance select a boundary. Full histograms and intervals are in segment_definitions.json.', '']
    for source, definition in definitions['depth'].items():
        text.append(f"- {source}: {', '.join(b['label'] for b in definition['bins'])}; "
                    f"cuts={definition['distinct_cut_points']}. NO_HISTORY is a separate group only when present.")
    config = definitions['config']
    text += ['', '## Reliability and rankings', '',
        f"RELIABLE requires n_cases>={config['min_cases']}, positives>={config['min_positives']}, "
        f"negatives>={config['min_negatives']}. This is a sample-adequacy heuristic, not a confidence interval.",
        'INSUFFICIENT_SAMPLE and invariant dimensions are excluded. Person presence is descriptive only when all cases have records.', '',
        'Lowest ROC-AUC among eligible segments:', '', _markdown_rows(ranked_segments(tables).head(10)), '',
        'Highest ROC-AUC among eligible segments:', '', _markdown_rows(ranked_segments(tables,descending=True).head(10)), '',
        'Lowest AP among eligible segments:', '', _markdown_rows(ranked_segments(tables,metric='average_precision').head(5)), '',
        'Highest AP among eligible segments:', '', _markdown_rows(ranked_segments(tables,metric='average_precision',descending=True).head(5)), '',
        '## History, coverage and time', '',
        'History presence (Person is an invariant descriptive row):', '',
        _markdown_rows(tables['history_presence']), '',
        'History depth (observed counts, without chronological claims):', '',
        _markdown_rows(tables['history_depth']), '',
        'Number of history sources available per case:', '', _markdown_rows(tables['source_coverage']), '',
        'Monthly TEST performance; partial-month flags and observed date ranges are in time_periods.csv:', '',
        _markdown_rows(tables['time_periods']), '',
        '## Interpretation', '',
        'These are overlapping descriptive partitions of the same TEST population. '
        'Do not add case counts across dimensions or treat correlated rows as independent findings. '
        'Ranking tables show identical case populations once, using a case_id fingerprint; '
        'the CSV tables preserve every original dimensional row. '
        'ROC-AUC and AP rankings are shown separately; they do not define a single universal winner. '
        'AP and Brier/log loss depend on default prevalence. The AP/default-rate ratio is a descriptive reference, not adjusted causal evidence.', '',
        'Lower/higher performance on a segment does not imply history availability, '
        'source coverage or calendar time caused the difference. No hypothesis testing, '
        'confidence intervals or adjustment for multiple comparisons is performed.', '',
        'The analysis can prioritize hypotheses for a separately approved next experiment. '
        'It cannot establish a gain from NB14, authorize chronological/PIT features or certify production availability. '
        'TEST has now been inspected by segment; do not use these findings to tune a new model and then describe this same TEST as untouched.', '',
        '## Reproduce', '', '```powershell', "$env:PYTHONPATH = 'src'",
        f".\\.venv\\Scripts\\python.exe -m credit_risk.evaluation.segment_analysis --root . --baseline-run {provenance['baseline_run_id']}",
        '```', '', 'Reliability thresholds are configurable with --min-cases, --min-positives and --min-negatives.',
        'All inputs remain read-only. Reports are staged/read back before publication; analysis_manifest.json is published last.', '']
    return '\n'.join(text)


def run_segment_analysis(root, *, baseline_run_id=BASELINE_RUN_ID, output_dir=None,
                         config=SegmentConfig(), progress=None):
    """Validate immutable inputs, analyze cached scores, publish separate reports."""
    root = Path(root).resolve()
    destination = Path(output_dir).resolve() if output_dir else root/'reports/baseline_segment_analysis'
    notify = progress or (lambda message: None)
    notify('Verify locked baseline artifacts and TEST join/population/target/date')
    frame, expected, checks, hashes, provenance = load_locked_test(root, baseline_run_id)
    notify('Reproduce overall TEST metrics, then fit count-only quantile bins')
    tables, definitions, overall_checks = analyze_segments(frame, expected, config)
    checks += overall_checks
    definitions['baseline_run_id'] = provenance['baseline_run_id']
    definitions['input_v2_run_id'] = provenance['input_v2_run_id']
    summary = summarize_analysis(tables, definitions, provenance)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.segment_analysis_stage_', dir=destination.parent) as temporary:
        stage = Path(temporary)
        for name, table in tables.items():
            path = stage/(name+'.csv')
            table.to_csv(path, index=False, encoding='utf-8-sig')
            loaded = pd.read_csv(path, encoding='utf-8-sig', float_precision='round_trip', dtype={'segment':str})
            # CSV encodes both undefined metrics and empty reasons as missing cells.
            expected_csv = table.astype(object).replace('', None).where(pd.notna(table), None)
            loaded_csv = loaded.astype(object).where(pd.notna(loaded), None)
            pd.testing.assert_frame_equal(expected_csv, loaded_csv, check_dtype=False, check_exact=True)
        write_json(stage/'segment_definitions.json', definitions)
        if _read_json(stage/'segment_definitions.json') != json.loads(json.dumps(definitions)):
            raise ValueError('Segment definitions round-trip differs')
        (stage/'summary.md').write_text(summary, encoding='utf-8')
        changed = [p.relative_to(root).as_posix() for p,digest in hashes.items() if not p.is_file() or sha256(p)!=digest]
        checks.append(require(result('protected_inputs','existing artifacts/notebooks/core',changed,[],len(changed),
            'Baseline, TEST, feature engineering and existing core remain unchanged')))
        manifest = dict(status='SUCCESS', analysis='DESCRIPTIVE_SEGMENT_ANALYSIS', model='lightgbm', split='test',
            provenance=provenance, config=asdict(config), training_calls=0, new_prediction_calls=0,
            model_or_threshold_changed=False, target_used_for_bin_selection=False, performance_used_for_bin_selection=False,
            overall_reproduction='PASS', protected_inputs='UNCHANGED',
            protected_sha256={p.relative_to(root).as_posix():digest for p,digest in hashes.items()},
            source_code_sha256=sha256(Path(__file__)), checks=[c.to_dict() for c in checks],
            artifacts={p.name:dict(sha256=sha256(p), bytes=p.stat().st_size) for p in sorted(stage.iterdir())})
        write_json(stage/'analysis_manifest.json', manifest)
        destination.mkdir(parents=True, exist_ok=True)
        paths = sorted(stage.iterdir(), key=lambda p:(p.name=='analysis_manifest.json',p.name))
        for path in paths:
            path.replace(destination/path.name)
    notify('PASS: overall reproduced; separate segment reports written; inputs unchanged')
    return tables, definitions, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--baseline-run', default=BASELINE_RUN_ID)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--min-cases', type=int, default=1000)
    parser.add_argument('--min-positives', type=int, default=50)
    parser.add_argument('--min-negatives', type=int, default=50)
    args = parser.parse_args()
    config = SegmentConfig(min_cases=args.min_cases, min_positives=args.min_positives, min_negatives=args.min_negatives)
    run_segment_analysis(args.root, baseline_run_id=args.baseline_run, output_dir=args.output_dir, config=config, progress=print)


if __name__ == '__main__':
    main()
