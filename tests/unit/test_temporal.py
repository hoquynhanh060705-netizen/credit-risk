import pytest
from credit_risk.temporal.policy import TemporalEvidence, capability_matrix, evidence_from_nb12, check_event_boundary
from credit_risk.temporal.split import temporal_split, check_decision_dates
from credit_risk.quality.results import QualityError


def test_current_unverified_temporal_defaults_blocked():
    matrix = capability_matrix(TemporalEvidence(dataset_contract_inherited=True))
    assert matrix['DATASET_AS_OF_DECISION']['status'] == 'CONDITIONAL'
    assert all(gate['status'] == 'BLOCKED' for name, gate in matrix.items() if name != 'DATASET_AS_OF_DECISION')
    assert 'nb13_allowed' not in matrix


def test_ordering_does_not_authorize_anchor_or_calendar():
    matrix = capability_matrix(TemporalEvidence(order_verified=True))
    assert matrix['WITHIN_HISTORY_ORDERING']['status'] == 'PASS'
    assert matrix['ANCHOR_RELATIVE_FILTERING']['status'] == 'BLOCKED'
    assert matrix['CALENDAR_RECENCY_WINDOWS']['status'] == 'BLOCKED'


def test_calendar_requires_interval_even_with_order_and_anchor():
    matrix = capability_matrix(TemporalEvidence(order_verified=True, anchor_verified=True))
    assert matrix['WITHIN_HISTORY_ORDERING']['status'] == 'PASS'
    assert matrix['ANCHOR_RELATIVE_FILTERING']['status'] == 'PASS'
    assert matrix['CALENDAR_RECENCY_WINDOWS']['status'] == 'BLOCKED'


def test_calendar_permission_does_not_imply_value_or_production_pit():
    matrix = capability_matrix(TemporalEvidence(dataset_as_of_verified=True, order_verified=True,
                                               anchor_verified=True, interval_verified=True))
    assert matrix['CALENDAR_RECENCY_WINDOWS']['status'] == 'PASS'
    assert matrix['TEMPORAL_SNAPSHOT_VALUE_FEATURES']['status'] == 'BLOCKED'
    assert matrix['PRODUCTION_PIT']['status'] == 'BLOCKED'


def test_value_evidence_and_production_evidence_are_independent():
    matrix = capability_matrix(TemporalEvidence(value_as_of_verified=True))
    assert matrix['TEMPORAL_SNAPSHOT_VALUE_FEATURES']['status'] == 'PASS'
    assert matrix['PRODUCTION_PIT']['status'] == 'BLOCKED'
    assert matrix['WITHIN_HISTORY_ORDERING']['status'] == 'BLOCKED'


def test_legacy_boolean_cannot_upgrade_policy():
    e = evidence_from_nb12({'nb13_allowed': True, 'PIT_VALIDATION': 'FAILED'})
    assert capability_matrix(e)['CALENDAR_RECENCY_WINDOWS']['status'] == 'BLOCKED'


def test_string_false_is_not_accepted_as_verified_evidence():
    with pytest.raises(ValueError):
        TemporalEvidence(order_verified='false')


def test_split_keeps_same_day_cases_together_at_boundaries(con):
    con.execute("CREATE TABLE master AS SELECT * FROM (VALUES (1,'2020-01-01'),(2,'2020-01-01'),"
                "(3,'2020-01-02'),(4,'2020-01-03')) t(case_id,date_decision)")
    splits, checks = temporal_split(con, 'master', '2020-01-01', '2020-01-02')
    assert con.execute('SELECT COUNT(*) FROM '+splits['train']).fetchone()[0] == 2
    assert all(c.status == 'PASS' for c in checks)


@pytest.mark.parametrize('dates', ["(1,'bad'),(2,'2020-01-02'),(3,'2020-01-03')",
                                 "(1,'2020-01-01'),(2,'2020-01-01')"])
def test_invalid_dates_or_empty_split_fail(con, dates):
    con.execute('CREATE TABLE master AS SELECT * FROM (VALUES '+dates+') t(case_id,date_decision)')
    with pytest.raises(QualityError):
        temporal_split(con, 'master', '2020-01-01', '2020-01-02')


@pytest.mark.parametrize('value', [None, 'bad'])
def test_decision_date_check_rejects_null_and_parse_error(con, value):
    con.execute('CREATE TABLE cases(case_id INTEGER, date_decision VARCHAR)')
    con.execute('INSERT INTO cases VALUES (1,?)', [value])
    assert check_decision_dates(con, 'cases').status == 'FAIL'
    assert con.execute('SELECT COUNT(*) FROM cases').fetchone()[0] == 1


def test_unverified_event_boundary_remains_warning_and_does_not_filter(con):
    con.execute("CREATE TABLE history AS SELECT * FROM (VALUES "
                "('2020-01-03','2020-01-01'),('bad','2020-01-01')) t(event,date_decision)")
    check = check_event_boundary(con, 'history', 'event')
    assert check.status == 'WARNING'
    assert check.observed == 'UNVERIFIED'
    assert con.execute('SELECT COUNT(*) FROM history').fetchone()[0] == 2


@pytest.mark.parametrize('event,strict,passed', [
    ('2019-12-31',True,True), ('2020-01-01',True,False),
    ('2020-01-01',False,True), ('2020-01-02',False,False),
    (None,True,False), ('bad',True,False),
])
def test_verified_event_boundary_handles_same_day_future_and_invalid(con, event, strict, passed):
    con.execute('CREATE TABLE history(event VARCHAR,date_decision VARCHAR)')
    con.execute("INSERT INTO history VALUES (?, '2020-01-01')", [event])
    evidence = TemporalEvidence(order_verified=True, anchor_verified=True)
    check = check_event_boundary(con, 'history', 'event', evidence=evidence, strict=strict)
    assert (check.status == 'PASS') is passed
    assert con.execute('SELECT COUNT(*) FROM history').fetchone()[0] == 1
    assert capability_matrix(evidence)['PRODUCTION_PIT']['status'] == 'BLOCKED'
