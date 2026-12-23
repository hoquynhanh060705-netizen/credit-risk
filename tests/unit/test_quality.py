import pytest

from credit_risk.contracts import FeatureContract, TableContract
from credit_risk.quality.keys import check_keys, check_orphans, check_population, check_required_columns
from credit_risk.quality.joins import check_join_output, guarded_left_join
from credit_risk.quality.profiles import (aggregate_history, check_aggregation_counts,
    check_no_history_values, profile_missingness, safe_ratio_sql)
from credit_risk.quality.results import QualityError, require


@pytest.mark.parametrize('rows', ['(1),(1)', '(1),(NULL)'])
def test_invalid_case_key_fails(con, rows):
    con.execute('CREATE TABLE cases AS SELECT * FROM (VALUES ' + rows + ') t(case_id)')
    check = check_keys(con, 'cases')
    assert check.status == 'FAIL'
    with pytest.raises(QualityError):
        require(check)


def test_history_composite_key_allows_many_rows_per_case(con):
    con.execute('CREATE TABLE history AS SELECT * FROM (VALUES (1,0),(1,1),(2,0)) t(case_id,num_group1)')
    assert check_keys(con, 'history', TableContract(('case_id', 'num_group1'))).status == 'PASS'
    assert check_keys(con, 'history').status == 'FAIL'
    con.execute('INSERT INTO history VALUES (1,0)')
    assert check_keys(con, 'history', TableContract(('case_id', 'num_group1'))).status == 'FAIL'


def test_row_explosion_rejected_before_join(con):
    con.execute('CREATE TABLE base AS SELECT 1 AS case_id')
    con.execute('CREATE TABLE features AS SELECT * FROM (VALUES (1,2),(1,3)) t(case_id,value)')
    with pytest.raises(QualityError):
        guarded_left_join(con, 'base', 'features', 'joined')


def test_many_history_to_one_base_join(con):
    con.execute('CREATE TABLE history AS SELECT * FROM (VALUES (1,0),(1,1)) t(case_id,num_group1)')
    con.execute('CREATE TABLE base AS SELECT * FROM (VALUES (1,5),(2,6)) t(case_id,label_metadata)')
    checks = guarded_left_join(con, 'history', 'base', 'joined',
                               left_contract=TableContract(('case_id','num_group1')))
    assert all(check.status == 'PASS' for check in checks)
    assert con.execute('SELECT COUNT(*) FROM joined').fetchone()[0] == 2


def test_history_without_matching_base_is_rejected(con):
    con.execute('CREATE TABLE history AS SELECT * FROM (VALUES (1,0),(3,0)) t(case_id,num_group1)')
    con.execute('CREATE TABLE base AS SELECT * FROM (VALUES (1),(2)) t(case_id)')
    with pytest.raises(QualityError):
        guarded_left_join(con, 'history', 'base', 'joined', left_contract=TableContract(('case_id','num_group1')))


def test_population_detects_lost_and_replaced_case_even_with_same_count(con):
    con.execute('CREATE TABLE base AS SELECT * FROM (VALUES (1),(2)) t(case_id)')
    con.execute('CREATE TABLE changed AS SELECT * FROM (VALUES (1),(3)) t(case_id)')
    check = check_population(con, 'base', 'changed')
    assert check.observed == {'missing_rows': 1, 'extra_rows': 1}
    assert check.status == 'FAIL'
    checks = check_join_output(con, 'base', 'changed')
    assert next(c for c in checks if c.check_id == 'join_rows').status == 'PASS'
    assert next(c for c in checks if c.check_id == 'population').status == 'FAIL'


def test_orphans_fail_by_default_and_can_be_explicit_warning(con):
    con.execute('CREATE TABLE base AS SELECT * FROM (VALUES (1),(2)) t(case_id)')
    con.execute('CREATE TABLE features AS SELECT * FROM (VALUES (1,5),(3,6)) t(case_id,value)')
    assert check_orphans(con, 'features', 'base').status == 'FAIL'
    with pytest.raises(QualityError):
        guarded_left_join(con, 'base', 'features', 'bad_join')
    checks = guarded_left_join(con, 'base', 'features', 'joined', allow_orphans=True)
    assert any(c.status == 'WARNING' for c in checks)
    assert con.execute('SELECT value FROM joined WHERE case_id=2').fetchone()[0] is None


def test_missingness_preserves_no_history_all_null_nan_and_infinity(con):
    con.execute("CREATE TABLE features AS SELECT * FROM (VALUES "
                "(1,NULL::DOUBLE,NULL::INTEGER),(2,NULL,2),(3,'NaN'::DOUBLE,1),"
                "(4,'Infinity'::DOUBLE,1),(5,'-Infinity'::DOUBLE,1)) t(case_id,value,history_count)")
    profile = profile_missingness(con, 'features', 'value', 'history_count')
    assert profile.observed == {'rows': 5, 'sql_null': 2, 'nan': 1, 'positive_inf': 1,
                               'negative_inf': 1, 'no_history': 1, 'history_exists_value_null': 1}
    assert profile.status == 'FAIL'
    assert check_no_history_values(con, 'features', FeatureContract('value'), 'history_count').status == 'PASS'
    assert check_no_history_values(con, 'features', FeatureContract('value', True), 'history_count').status == 'FAIL'


def test_zero_denominator_is_null(con):
    assert con.execute('SELECT ' + safe_ratio_sql('2', '0')).fetchone()[0] is None
    assert con.execute('SELECT ' + safe_ratio_sql('1', '2')).fetchone()[0] == 0.5


def test_combined_shards_have_weighted_mean_and_global_distinct(con):
    con.execute("CREATE TABLE shard_a AS SELECT * FROM (VALUES (1,2.0,'a'),(2,NULL,'c')) t(case_id,value,category)")
    con.execute("CREATE TABLE shard_b AS SELECT * FROM (VALUES (1,8.0,'a'),(1,8.0,'b')) t(case_id,value,category)")
    con.execute('CREATE VIEW raw AS SELECT * FROM shard_a UNION ALL SELECT * FROM shard_b')
    aggregate_history(con, 'raw', 'features', value_column='value', category_column='category')
    count, mean, observed, distinct = con.execute('SELECT record_count,value_mean,observed_count,category_distinct_count FROM features WHERE case_id=1').fetchone()
    assert (count, observed, distinct) == (3,3,2)
    assert mean == pytest.approx(6.0)  # Mean-of-shard-means would be 5, incorrectly.
    assert con.execute('SELECT value_mean FROM features WHERE case_id=2').fetchone()[0] is None
    assert check_aggregation_counts(con, 'raw', 'features', 'record_count').status == 'PASS'
    # Preserve total but corrupt per-case counts: the check must still fail.
    con.execute('UPDATE features SET record_count=CASE WHEN case_id=1 THEN 2 ELSE 2 END')
    assert check_aggregation_counts(con, 'raw', 'features', 'record_count').status == 'FAIL'


def test_missing_required_key_and_empty_input(con):
    con.execute('CREATE TABLE empty(case_id INTEGER)')
    assert check_keys(con, 'empty').status == 'FAIL'
    assert check_keys(con, 'empty', TableContract(nonempty=False)).status == 'PASS'
    assert check_keys(con, 'empty', TableContract(('unknown_key',))).status == 'FAIL'


def test_aggregate_nan_is_missing_and_infinity_is_rejected(con):
    con.execute("CREATE TABLE raw AS SELECT * FROM (VALUES (1,2.0,'a'),(1,'NaN'::DOUBLE,'b')) t(case_id,value,category)")
    aggregate_history(con, 'raw', 'aggregated', value_column='value', category_column='category')
    assert con.execute('SELECT value_mean, observed_count FROM aggregated').fetchone() == (2.0,1)
    con.execute("INSERT INTO raw VALUES (1,'Infinity'::DOUBLE,'c')")
    with pytest.raises(QualityError):
        aggregate_history(con, 'raw', 'invalid', value_column='value', category_column='category')


def test_required_columns_reports_all_missing_and_allows_extra_columns(con):
    con.execute('CREATE TABLE cases(case_id INTEGER, extra VARCHAR)')
    check = check_required_columns(con, 'cases', ['case_id','target','date_decision'])
    assert check.status == 'FAIL'
    assert check.observed == {'missing_columns':['date_decision','target']}
    assert check_required_columns(con, 'cases', ['case_id']).status == 'PASS'
    with pytest.raises(QualityError):
        require(check)


def test_join_row_count_detects_explosion_even_if_population_is_unchanged(con):
    con.execute('CREATE TABLE base AS SELECT * FROM (VALUES (1),(2)) t(case_id)')
    con.execute('CREATE TABLE exploded AS SELECT * FROM (VALUES (1),(1),(2)) t(case_id)')
    checks = check_join_output(con, 'base', 'exploded')
    assert next(c for c in checks if c.check_id=='population').status == 'PASS'
    rows = next(c for c in checks if c.check_id=='join_rows')
    assert rows.status == 'FAIL'
    assert rows.observed == {'before':2,'after':3}
