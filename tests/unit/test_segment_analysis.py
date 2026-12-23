import numpy as np
import pandas as pd
import pytest

from credit_risk.baseline import probability_metrics
from credit_risk.evaluation.segment_analysis import (
    SegmentConfig, analyze_segments, build_segments, fit_depth_bins,
    ranked_segments, segment_metrics,
)
from credit_risk.quality.results import QualityError


@pytest.fixture
def evaluation_cases():
    cba = np.array([0,0,9,9,9,10,11,12,15,20,40,80])
    cbb = np.array([0,0,0,1,2,2,3,3,4,5,6,7])
    previous = [None,1,None,2,3,4,5,6,7,8,9,10]
    person = [1,1,1,1,1,2,2,2,2,3,4,6]
    frame = pd.DataFrame(dict(
        case_id=np.arange(1,13,dtype=np.int64),
        date_decision=[f'2020-04-{10+i:02d}' for i in range(6)]+[f'2020-05-{1+i:02d}' for i in range(6)],
        y_true=[0,1]*6, y_score=[0.1,0.4,0.2,0.7,0.3,0.6,0.4,0.5,0.2,0.8,0.6,0.7],
        cba_record_count=cba, has_credit_bureau_a=(cba>0).astype(int),
        cbb_record_count=cbb, has_credit_bureau_b=(cbb>0).astype(int),
        prev_application_count=pd.array(previous,dtype='Int64'), person_record_count=person,
        cba_active_limit_observed_count=(cba>0).astype(int),
        cba_closed_limit_observed_count=(cba>0).astype(int),
        cbb_active_limit_observed_count=(cbb>0).astype(int),
        prev_credit_amount_missing_ratio=[None,0,None,0.5,1,0,0.2,0.5,0.7,0.2,0,1],
        prev_main_income_missing_ratio=[None,0,None,0.5,1,0,0.2,0.5,0.7,0.2,0,1],
        person_main_income_missing_ratio=[0,0,0,0,0.2,0.5,0.5,0,0,0,0.5,0.8],
        static_primary_income_missing_flag=[0,1]*6,
    ))
    frame.loc[2,'cba_active_limit_observed_count'] = 0
    frame.loc[4,'cbb_active_limit_observed_count'] = 0
    return frame


def test_quantile_bins_collapse_mass_point_ties_without_splitting_equal_counts():
    bins = fit_depth_bins([None,0]+[9]*60+[10]*10+[12]*15+[30]*15)
    assert bins['distinct_cut_points'] == [9,12]
    assert [b['label'] for b in bins['bins']] == ['1-9','10-12','13+']
    assert [b['n_cases'] for b in bins['bins']] == [60,25,15]
    assert [q['record_count'] for q in bins['quantile_values']] == [9,9,12]
    assert bins['target_used'] is False and bins['performance_used'] is False


@pytest.mark.parametrize('counts,expected', [([1]*10, ['1+']), ([0,None], [])])
def test_constant_and_absent_histories_do_not_invent_depth_groups(counts, expected):
    assert [b['label'] for b in fit_depth_bins(counts)['bins']] == expected


@pytest.mark.parametrize('counts', [[-1,2], [1.5,2], [float('inf')]])
def test_invalid_history_counts_are_rejected(counts):
    with pytest.raises(ValueError):
        fit_depth_bins(counts)


def test_bin_definitions_and_memberships_ignore_outcomes_and_scores(evaluation_cases):
    original_definitions, original_segments = build_segments(evaluation_cases)
    changed = evaluation_cases.copy()
    changed['y_true'] = 1-changed.y_true
    changed['y_score'] = 1-changed.y_score
    definitions, segments = build_segments(changed)
    assert definitions == original_definitions
    for before, after in zip(original_segments, segments):
        assert before['segment'] == after['segment']
        assert np.array_equal(before['mask'],after['mask'])
    assert 'y_true' not in definitions['membership_inputs']
    assert 'y_score' not in definitions['membership_inputs']


def test_metrics_match_baseline_conventions_and_include_deltas(evaluation_cases):
    overall = segment_metrics(evaluation_cases.y_true, evaluation_cases.y_score, SegmentConfig(1,1,1))
    reference = probability_metrics(evaluation_cases.y_true, evaluation_cases.y_score)
    for source, name in [('ROC_AUC','roc_auc'),('PR_AUC','average_precision'),('BRIER','brier_score'),('LOG_LOSS','log_loss')]:
        assert overall[name] == reference[source]
    mask = evaluation_cases.has_credit_bureau_a.eq(0)
    metrics = segment_metrics(evaluation_cases.y_true[mask], evaluation_cases.y_score[mask], SegmentConfig(1,1,1), overall)
    assert metrics['delta_roc_auc_vs_overall'] == metrics['roc_auc']-overall['roc_auc']
    assert metrics['delta_ap_vs_overall'] == metrics['average_precision']-overall['average_precision']
    assert metrics['ap_to_default_rate_ratio'] == metrics['average_precision']/metrics['default_rate']


@pytest.mark.parametrize('positive_count,negative_count,status', [
    (50,950,'RELIABLE'), (49,951,'INSUFFICIENT_SAMPLE'),
    (951,49,'INSUFFICIENT_SAMPLE'), (50,949,'INSUFFICIENT_SAMPLE'),
])
def test_reliability_respects_all_three_configurable_minimums(positive_count, negative_count, status):
    y = [1]*positive_count+[0]*negative_count
    metrics = segment_metrics(y, [0.2]*len(y))
    assert metrics['status'] == status


@pytest.mark.parametrize('y', [[0]*10,[1]*10,[]])
def test_single_class_and_empty_segments_have_no_discrimination_metrics(y):
    metrics = segment_metrics(y,[0.2]*len(y))
    assert metrics['roc_auc'] is None and metrics['average_precision'] is None
    assert metrics['status'] == 'INSUFFICIENT_SAMPLE'
    assert metrics['ap_to_default_rate_ratio'] is None
    if y:
        assert np.isfinite(metrics['brier_score']) and np.isfinite(metrics['log_loss'])


@pytest.mark.parametrize('score', [[np.nan,0.1],[np.inf,0.1],[-0.1,0.1],[1.1,0.1]])
def test_invalid_probabilities_are_not_clipped_or_imputed(score):
    with pytest.raises(ValueError):
        segment_metrics([0,1],score)


def test_person_presence_invariant_is_reported_but_excluded_from_rankings(evaluation_cases):
    expected = probability_metrics(evaluation_cases.y_true, evaluation_cases.y_score)
    tables, definitions, _ = analyze_segments(evaluation_cases,expected,SegmentConfig(1,1,1))
    person = tables['history_presence'].query("dimension=='person'")
    assert person.segment.tolist() == ['WITH_HISTORY']
    assert person.comparison_role.tolist() == ['DESCRIPTIVE_ONLY_INVARIANT']
    assert not person.rank_eligible.any()
    ranked = ranked_segments(tables)
    assert not ((ranked.family=='history_presence') & (ranked.dimension=='person')).any()
    assert definitions['config']['min_cases'] == 1


def test_insufficient_samples_never_enter_either_rank_direction(evaluation_cases):
    expected = probability_metrics(evaluation_cases.y_true, evaluation_cases.y_score)
    tables, _, _ = analyze_segments(evaluation_cases,expected)
    assert ranked_segments(tables).empty
    assert ranked_segments(tables,metric='average_precision',descending=True).empty


def test_rankings_do_not_count_identical_populations_as_independent_segments(evaluation_cases):
    expected = probability_metrics(evaluation_cases.y_true, evaluation_cases.y_score)
    tables, _, _ = analyze_segments(evaluation_cases,expected,SegmentConfig(1,1,1))
    all_segments = pd.concat([table for name,table in tables.items() if name!='overall_metrics'])
    assert all_segments.loc[all_segments.rank_eligible,'population_fingerprint'].duplicated().any()
    ranked = ranked_segments(tables)
    assert ranked.population_fingerprint.is_unique
    assert ranked.status.eq('RELIABLE').all()


def test_overall_mismatch_fails_before_segment_definition(evaluation_cases, monkeypatch):
    import credit_risk.evaluation.segment_analysis as module
    expected = probability_metrics(evaluation_cases.y_true,evaluation_cases.y_score)
    expected['ROC_AUC'] = 0.0
    def forbidden(*args,**kwargs):
        raise AssertionError('Segments must not be fitted before overall reproduces')
    monkeypatch.setattr(module,'build_segments',forbidden)
    with pytest.raises(QualityError,match='overall_reproduction'):
        analyze_segments(evaluation_cases,expected)


def test_case_partitions_cover_every_input_exactly_once(evaluation_cases):
    definitions, segments = build_segments(evaluation_cases)
    for family, dimension in {(s['family'],s['dimension']) for s in segments}:
        masks = [s['mask'] for s in segments if s['family']==family and s['dimension']==dimension]
        assert np.all(np.sum(masks,axis=0)==1)
    assert definitions['time_periods']['periods']['2020-04']['partial_month']


def test_month_without_cases_on_last_weekend_is_not_called_partial(evaluation_cases):
    frame = evaluation_cases.copy()
    frame['date_decision'] = ['2020-04-10','2020-06-05']+['2020-05-04']*5+['2020-05-29']*5
    definitions, _ = build_segments(frame)
    assert not definitions['time_periods']['periods']['2020-05']['partial_month']


@pytest.mark.parametrize('column,value', [
    ('has_credit_bureau_a',2), ('cba_record_count',None),
    ('prev_application_count',0), ('person_record_count',0),
    ('cba_active_limit_observed_count',1000), ('person_main_income_missing_ratio',1.5),
])
def test_history_and_coverage_contract_violations_fail(evaluation_cases,column,value):
    frame = evaluation_cases.copy()
    frame.loc[0,column] = value
    with pytest.raises(ValueError):
        build_segments(frame)
