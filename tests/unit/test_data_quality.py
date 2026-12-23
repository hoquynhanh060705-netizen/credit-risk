"""Controlled injections use only in-memory tables and temporary report roots."""
import duckdb
import pytest

from credit_risk.monitoring.data_quality import profile,compare,metric,persist


def findings(con,relation='base',source='base',expected=None,base=None,columns=None):
    return profile(con,relation,source,columns or [],expected,base,week=10)


@pytest.mark.parametrize('scenario,expected_metric', [('missing_column','schema'),('duplicate_base','key_contract')])
def test_critical_injections(scenario,expected_metric):
    with duckdb.connect() as con:
        con.execute("CREATE TABLE base AS SELECT 1::BIGINT case_id,10::BIGINT WEEK_NUM,DATE '2020-01-01' date_decision")
        expected=[['case_id','BIGINT'],['WEEK_NUM','BIGINT'],['date_decision','DATE']]
        if scenario=='missing_column': con.execute('ALTER TABLE base DROP COLUMN case_id')
        else: con.execute('INSERT INTO base SELECT * FROM base')
        metrics=findings(con,expected=expected)
        assert any(m['metric_name']==expected_metric and m['severity']=='CRITICAL' for m in metrics)


def test_missingness_increase_warning():
    with duckdb.connect() as con:
        con.execute('CREATE TABLE features AS SELECT i case_id, NULL::DOUBLE income FROM range(10) t(i)')
        metrics=profile(con,'features','features',['income'])
        compare(metrics,{'features|missing_rate|income':{'median':.05,'lower':0,'upper':.2}})
        m=next(m for m in metrics if m['metric_name']=='missing_rate')
        assert m['current_value']==1 and m['severity']=='WARNING' and m['delta']==.95


def test_orphan_and_many_to_one_grain():
    with duckdb.connect() as con:
        con.execute('CREATE TABLE base(case_id BIGINT);INSERT INTO base VALUES (1),(2)')
        con.execute('CREATE TABLE history(case_id BIGINT,num_group1 BIGINT);INSERT INTO history VALUES (1,0),(1,1),(999,0)')
        metrics=profile(con,'history','raw_person',[],base='base')
        assert next(m for m in metrics if m['metric_name']=='key_contract')['severity']=='OK'
        assert next(m for m in metrics if m['metric_name']=='orphan_record_count')['current_value']==1
        assert next(m for m in metrics if m['metric_name']=='orphan_record_count')['severity']=='CRITICAL'
        assert next(m for m in metrics if m['metric_name']=='coverage_rate')['current_value']==.5


def test_volume_drop_and_previous_week():
    m=metric('base','row_count',10)
    compare([m],{'base|row_count|':{'median':100,'lower':80,'upper':120}}, {'base|row_count|':100})
    assert m['severity']=='WARNING' and m['evidence']['previous_week_change_pct']==-90


def test_extra_columns_optional_dtype_change_critical():
    with duckdb.connect() as con:
        con.execute('CREATE TABLE base(case_id BIGINT, extra VARCHAR)')
        assert findings(con,expected=[['case_id','BIGINT']])[0]['severity']=='OK'
        assert profile(con,'base','base',[],[['case_id','BIGINT']],strict=True)[0]['severity']=='CRITICAL'
        assert findings(con,expected=[['case_id','VARCHAR']])[0]['severity']=='CRITICAL'


def test_report_idempotency(tmp_path):
    settings={'output_root':str(tmp_path)};reference={'version':'test','metrics':{}}
    record={'batch_id':'week_010','run_id':'test','week_num':10}
    first=persist({},record,'post',[metric('base','row_count',10)],settings,reference)
    again=persist({},record,'post',[metric('base','row_count',10)],settings,reference)
    assert first==again and len(list(tmp_path.rglob('metrics.json')))==1
    changed=persist({},record,'post',[metric('base','row_count',999)],settings,reference)
    assert changed['monitoring_run_id']!=first['monitoring_run_id'] and len(list(tmp_path.rglob('metrics.json')))==2


def test_no_history_is_not_failure_and_null_nan_distinct():
    with duckdb.connect() as con:
        con.execute('CREATE TABLE base(case_id BIGINT);INSERT INTO base VALUES (1)')
        con.execute('CREATE TABLE history(case_id BIGINT,num_group1 BIGINT,value DOUBLE)')
        metrics=profile(con,'history','raw_person',['value'],base='base')
        assert not any(m['severity']=='CRITICAL' for m in metrics)
        assert next(m for m in metrics if m['metric_name']=='no_record_case_count')['current_value']==1
        con.execute("INSERT INTO history VALUES (1,0,NULL),(1,1,'NaN')")
        metrics=profile(con,'history','raw_person',['value'],base='base')
        missing=next(m for m in metrics if m['metric_name']=='missing_count')
        assert missing['current_value']==2 and missing['evidence']['sql_null']==missing['evidence']['nan']==1
