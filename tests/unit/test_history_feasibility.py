"""Structural/temporal gates and candidate retention, without outcomes."""
import duckdb
import pytest

from credit_risk.evaluation.history_feasibility import (
    AuditConfig, _depth_case, date_candidates, date_role, field_flags,
    field_profiles, source_decision, temporal_profiles,
)
from credit_risk.evaluation.segment_analysis import fit_depth_bins
from credit_risk.temporal.policy import TemporalEvidence


@pytest.mark.parametrize('coverage,dominant,sparse,constant', [
    (0,0,True,False), (0.005,1,True,True), (0.01,0.99,False,True), (0.8,0.98,False,False),
])
def test_flags_are_annotations(coverage,dominant,sparse,constant):
    observed = int(coverage*10000)
    flags = field_flags(observed,10000,2,int(observed*dominant))
    assert flags['sparse_flag'] is sparse
    assert flags['near_constant_flag'] is constant
    assert flags['statistically_usable'] is (observed>0)


@pytest.mark.parametrize('evidence,basis,set_decision,sequence', [
    (TemporalEvidence(),True,'CONDITIONAL','NO-GO'),
    (TemporalEvidence(),False,'NO-GO','NO-GO'),
    (TemporalEvidence(dataset_as_of_verified=True,value_as_of_verified=True),True,'GO','NO-GO'),
    (TemporalEvidence(dataset_as_of_verified=True,value_as_of_verified=True,
                      order_verified=True,anchor_verified=True),True,'GO','GO'),
    (TemporalEvidence(dataset_as_of_verified=True,order_verified=True,anchor_verified=True),True,'CONDITIONAL','NO-GO'),
])
def test_sequence_needs_verified_chronology_anchor_and_availability(evidence,basis,set_decision,sequence):
    result = source_decision(keys_valid=True,multi_cases=1000,usable_fields=1,
        evidence=evidence,provisional_basis=basis)
    assert result['structural_status']=='STRUCTURAL_GO'
    assert result['set_based_decision']==set_decision
    assert result['sequence_decision']==sequence


@pytest.mark.parametrize('keys,multi,usable', [(False,2000,3),(True,999,3),(True,2000,0)])
def test_structural_blockers_are_separate(keys,multi,usable):
    result = source_decision(keys_valid=keys,multi_cases=multi,usable_fields=usable,
        evidence=TemporalEvidence(),provisional_basis=True)
    assert result['structural_status']=='STRUCTURAL_NO_GO'
    assert result['temporal_set_status']=='TEMPORAL_CONDITIONAL'
    assert result['set_based_decision']=='NO-GO'


@pytest.mark.parametrize('kwargs', [dict(min_multi_record_train_cases=0),dict(sparse_coverage=-1),
    dict(near_constant_share=2),dict(depth_quantiles=(1,))])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        AuditConfig(**kwargs)


def test_train_bins_keep_ties_and_open_upper_boundary():
    bins = fit_depth_bins([0,1,1,1,2,3,4,4])
    with duckdb.connect() as con:
        con.execute('CREATE TABLE cases(record_count INTEGER)')
        con.executemany('INSERT INTO cases VALUES (?)',[(0,),(1,),(4,),(100,)])
        labels = con.execute('SELECT '+_depth_case(bins)+' FROM cases').fetchall()
    assert labels[0][0]=='NO_HISTORY'
    assert labels[-1]==labels[-2]


def test_single_count_labels_match_saved_bin_definitions():
    bins = fit_depth_bins([1,1,2,2,3,3,4,4])
    with duckdb.connect() as con:
        con.execute('CREATE TABLE cases AS SELECT range record_count FROM range(1,5)')
        labels = [r[0] for r in con.execute('SELECT '+_depth_case(bins)+' FROM cases').fetchall()]
    assert set(labels)=={b['label'] for b in bins['bins']}


def test_date_detection_does_not_claim_availability_or_person_chronology():
    assert date_candidates([('creationdate_885D','VARCHAR'),('amountA','DOUBLE')])==['creationdate_885D']
    assert 'NOT_AVAILABILITY_PROOF' in date_role('lastupdate_260D')
    assert date_role('birthdate_87D')=='DEMOGRAPHIC_DATE_NOT_RECORD_EVENT'
    assert date_role('birth_259D')=='DEMOGRAPHIC_DATE_NOT_RECORD_EVENT'
    assert date_role('empl_employedfrom_271D')=='EMPLOYMENT_ATTRIBUTE_NOT_RECORD_EVENT'


@pytest.mark.parametrize('supported,timed',[(False,1000),(True,999)])
def test_sequence_requires_suitable_event_candidate_and_enough_timed_cases(supported,timed):
    evidence=TemporalEvidence(dataset_as_of_verified=True,value_as_of_verified=True,
                              order_verified=True,anchor_verified=True)
    result=source_decision(keys_valid=True,multi_cases=1000,usable_fields=3,evidence=evidence,
        provisional_basis=True,sequence_candidate_supported=supported,multi_time_train_cases=timed)
    assert result['structural_status']=='STRUCTURAL_GO'
    assert result['set_based_decision']=='GO'
    assert result['sequence_decision']=='NO-GO'


def test_sparse_constant_and_unusable_fields_remain_candidates():
    with duckdb.connect() as con:
        con.execute('CREATE TABLE raw(case_id INTEGER,num_group1 INTEGER,constant DOUBLE,sparse DOUBLE,empty VARCHAR)')
        con.execute("INSERT INTO raw SELECT i,0,7,CASE WHEN i=1 THEN 1 WHEN i=2 THEN 2 END,NULL FROM range(1,1001) t(i)")
        con.execute("CREATE TABLE case_depth AS SELECT case_id,'train' split,'1+' depth_bin FROM raw")
        rows = field_profiles(con,'person', [('case_id','INTEGER'),('num_group1','INTEGER'),
            ('constant','DOUBLE'),('sparse','DOUBLE'),('empty','VARCHAR')],{},AuditConfig())
    overall = {r['column']:r for r in rows if r['depth_bin']=='ALL_HISTORY'}
    assert set(overall)=={'constant','sparse','empty'}
    assert all(r['candidate_retained'] for r in rows)
    assert overall['sparse']['sparse_flag'] and overall['sparse']['statistically_usable']
    assert overall['constant']['near_constant_flag'] and not overall['constant']['statistically_usable']
    assert not overall['empty']['statistically_usable']


def test_future_stored_date_is_diagnostic_and_records_are_not_removed():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE raw AS SELECT * FROM (VALUES (1,0,'2019-01-01'),(1,1,'2021-01-01')) t(case_id,num_group1,creationdate_885D)")
        con.execute("CREATE TABLE case_depth AS SELECT 1 case_id,'test' split,'2020-01-01' date_decision")
        rows,ordering = temporal_profiles(con,'previous_application',
            [('creationdate_885D','VARCHAR')],{'creationdate_885D':'Creation date'})
        assert con.execute('SELECT COUNT(*) FROM raw').fetchone()[0]==2
    assert rows[0]['after_decision']==1 and rows[0]['records_dropped']==0
    assert rows[0]['post_decision_event_confirmed'] is False
    assert rows[0]['timestamp_semantics']=='SEMANTICS_UNCONFIRMED'
    assert ordering[0]['chronology_status']=='SEMANTICS_UNCONFIRMED'


def test_dominant_share_uses_all_train_values_not_sum_of_bin_modes():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE raw AS SELECT * FROM (VALUES (1,0,1),(2,0,1),(3,0,2),(4,0,2)) t(case_id,num_group1,value)")
        con.execute("CREATE TABLE case_depth AS SELECT case_id,'train' split,CASE WHEN case_id<=2 THEN '1' ELSE '2' END depth_bin FROM raw")
        rows = field_profiles(con,'person',[('value','INTEGER')],{},AuditConfig())
    overall = next(r for r in rows if r['depth_bin']=='ALL_HISTORY')
    assert overall['dominant_share']==0.5
    assert all(r['dominant_share']==1 for r in rows if r['depth_bin']!='ALL_HISTORY')
