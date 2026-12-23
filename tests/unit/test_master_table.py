import re
from collections import defaultdict

import pandas as pd
import pytest

from credit_risk.contracts import schema
from credit_risk.master_table.audit import build_lineage, grain, profile_master
from credit_risk.master_table.build import assemble_master, prepare_base
from credit_risk.quality.results import QualityError


def source(con, relation, name):
    return dict(source_name=name, relation=relation, schema=schema(con, relation),
                features=[n for n, _ in schema(con, relation) if n != 'case_id'],
                grain=grain(con, relation), matched_cases=1, history_cases=1)


def test_assembly_keeps_base_population_nulls_and_source_column_order(con):
    con.execute('CREATE TABLE train_base AS SELECT * FROM (VALUES (2),(1),(3)) t(case_id)')
    con.execute("CREATE TABLE a AS SELECT * FROM (VALUES (1,NULL::DOUBLE),(9,99.0)) t(case_id,a_value)")
    con.execute("CREATE TABLE b AS SELECT * FROM (VALUES (2,7,8)) t(case_id,b_second,b_first)")
    audit = assemble_master(con, [source(con, 'a', 'a'), source(con, 'b', 'b')], (3,3,0,0), 3)
    assert [n for n, _ in schema(con, 'master_features')] == ['case_id','a_value','b_second','b_first']
    assert con.execute('SELECT * FROM master_features ORDER BY case_id').fetchall() == [
        (1,None,None,None), (2,None,7,8), (3,None,None,None)]
    assert audit.row_delta.tolist() == [0,0]
    assert audit.features_added.tolist() == [1,2]


@pytest.mark.parametrize('duplicate_side', ['left', 'right'])
def test_assembly_rejects_duplicate_case_keys_before_join(con, duplicate_side):
    con.execute('CREATE TABLE train_base(case_id INTEGER)')
    con.execute('INSERT INTO train_base VALUES (1)')
    con.execute('CREATE TABLE features(case_id INTEGER, a_value INTEGER)')
    con.execute('INSERT INTO features VALUES (1,10)')
    con.execute('INSERT INTO ' + ('train_base VALUES (1)' if duplicate_side == 'left' else 'features VALUES (1,20)'))
    with pytest.raises(QualityError):
        assemble_master(con, [source(con, 'features', 'a')], (1,1,0,0), 1)
    assert con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name='master_stage_1'").fetchone()[0] == 0


def test_quality_aggregation_preserves_nan_null_and_review_thresholds(con):
    con.execute("CREATE TABLE master_features AS SELECT i AS case_id, "
        "CASE WHEN i<=5 THEN 2.0 WHEN i=6 THEN 'NaN'::DOUBLE ELSE NULL END AS sparse, "
        "CASE WHEN i<=99 THEN 1 ELSE 2 END AS skewed, NULL::DOUBLE AS empty "
        "FROM range(1,101) t(i)")
    features = ['sparse', 'skewed', 'empty']
    owners = defaultdict(list, {f: [('test',f)] for f in features})
    source_quality = pd.DataFrame({'feature_name':features, 'source_name':['test']*3})
    _, missing, quality, _ = profile_master(con, 100, features, owners, source_quality)
    assert missing.feature_name.tolist() == features
    assert missing.non_null_count.tolist() == [5,100,0]
    assert missing.missing_count.tolist() == [95,0,100]
    assert quality.global_quality_status.tolist() == [
        'REVIEW_CONSTANT','REVIEW_NEAR_ZERO_VARIANCE','REVIEW_CONSTANT']
    assert quality.low_coverage_flag.tolist() == [True,False,True]
    assert quality.dominant_value_ratio.iloc[1] == 0.99
    assert pd.isna(quality.dominant_value_ratio.iloc[2])
    assert con.execute('SELECT COUNT(*) FROM master_features WHERE isnan(sparse)').fetchone()[0] == 1


def test_lineage_retains_missing_pit_metadata_and_deferred_manifest_rows(tmp_path):
    path = tmp_path / 'manifest.csv'
    pd.DataFrame([
        dict(feature_name='a_value', selected=True, stage='BASE', source_column='amount'),
        dict(feature_name='a_deferred', selected=False, stage='DEFERRED', source_column='amount'),
    ]).to_csv(path, index=False)
    sources = [dict(source_name='a', source_notebook='03_a.ipynb', features=['a_value'],
        file_path=tmp_path/'a.parquet', manifest_path=path, quality_path=None)]
    manifest, records, _, _, _, _ = build_lineage(sources, tmp_path, ['a_value'],
                                                re.compile(r'(^|_)(target|label|response)(_|$)', re.I))
    assert manifest.feature_stage.tolist() == ['BASE']
    assert manifest.dataset_pit_status.isna().all()
    assert manifest.production_pit_status.isna().all()
    assert records.feature_name.tolist() == ['a_value','a_deferred']
    assert records.in_master.tolist() == [True,False]


@pytest.mark.parametrize('dates', ["(1,'bad',0)", "(1,NULL,0)"])
def test_base_invalid_decision_date_fails_without_filtering(con, tmp_path, dates):
    path = tmp_path / 'base.parquet'
    con.execute('CREATE TABLE input AS SELECT * FROM (VALUES '+dates+') t(case_id,date_decision,target)')
    con.execute('COPY input TO ? (FORMAT PARQUET)', [str(path)])
    with pytest.raises(QualityError):
        prepare_base(con, path)
    assert con.execute('SELECT COUNT(*) FROM input').fetchone()[0] == 1
