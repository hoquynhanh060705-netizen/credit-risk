import pytest
import credit_risk.selection as module
from credit_risk.selection import apply_selection, compare_selection, fit_structural_selection


def training(con):
    con.execute('CREATE TABLE train AS SELECT * FROM (VALUES '
        '(1,0,1,9,NULL::INTEGER,1),(2,1,2,9,NULL,2),(3,1,3,9,NULL,3)) '
        't(case_id,target,value,constant,missing,copy)')


def test_fit_drops_all_missing_constant_and_exact_duplicate(con):
    training(con)
    fitted = fit_structural_selection(con, 'train', ['value','constant','missing','copy'])
    assert fitted.selected == ('value',)
    assert [d.reason for d in fitted.decisions] == ['KEEP','TRAIN_CONSTANT','TRAIN_ALL_MISSING','TRAIN_EXACT_DUPLICATE']
    assert fitted.decisions[-1].duplicate_of == 'value'


@pytest.mark.parametrize('feature', ['case_id','target','date_decision','WEEK_NUM','MONTH','num_group1','future_target_value'])
def test_metadata_and_outcome_predictors_rejected(con, feature):
    training(con)
    with pytest.raises(ValueError, match='Metadata/outcome'):
        fit_structural_selection(con, 'train', [feature])


def test_validation_and_test_changes_do_not_change_fitted_result(con):
    training(con)
    predictors = ['value','constant','missing','copy']
    con.execute('CREATE TABLE validation AS SELECT * FROM train')
    con.execute('CREATE TABLE test AS SELECT * FROM train')
    original = fit_structural_selection(con, 'train', predictors)
    apply_selection(con, 'validation', 'selected_validation', original, ['case_id','target'])
    apply_selection(con, 'test', 'selected_test', original, ['case_id','target'])
    con.execute('UPDATE validation SET value=100-case_id, constant=case_id, missing=42, copy=0, target=0')
    con.execute('UPDATE test SET value=NULL, constant=case_id*99, missing=case_id, copy=55, target=1')
    assert fit_structural_selection(con, 'train', predictors) == original
    assert [r[0] for r in con.execute('DESCRIBE selected_validation').fetchall()] == ['case_id','target','value']
    assert [r[0] for r in con.execute('DESCRIBE selected_test').fetchall()] == ['case_id','target','value']


def test_train_outcome_changes_do_not_affect_selection(con):
    training(con)
    predictors = ['value','constant','missing','copy']
    original = fit_structural_selection(con, 'train', predictors)
    con.execute('UPDATE train SET target=1-target')
    assert fit_structural_selection(con, 'train', predictors) == original


def test_fingerprint_collision_does_not_drop_unequal_columns(con, monkeypatch):
    con.execute('CREATE TABLE train AS SELECT * FROM (VALUES (1,1,2),(2,2,1)) t(case_id,a,b)')
    monkeypatch.setattr(module, 'fingerprint', lambda *args, **kwargs: (123,456))
    assert fit_structural_selection(con, 'train', ['a','b']).selected == ('a','b')


def test_duplicate_confirmation_distinguishes_null_and_nan(con, monkeypatch):
    con.execute("CREATE TABLE train AS SELECT * FROM (VALUES (1,1.0,1.0),(2,2.0,2.0),"
                "(3,NULL,'NaN'::DOUBLE)) t(case_id,a,b)")
    monkeypatch.setattr(module, 'fingerprint', lambda *args, **kwargs: (0,0))
    assert fit_structural_selection(con, 'train', ['a','b']).selected == ('a','b')


def test_preference_selects_documented_representative(con):
    training(con)
    fitted = fit_structural_selection(con, 'train', ['value','copy'], preference={'copy': (0,), 'value': (1,)})
    assert fitted.selected == ('copy',)
    assert fitted.decisions[0].duplicate_of == 'copy'


def test_train_constant_global_variable_difference_is_explained(con):
    training(con)
    fitted = fit_structural_selection(con, 'train', ['value','constant'])
    comparison = compare_selection(['value','constant'], fitted)
    assert comparison['removed_only_by_new'] == ['constant']
    assert comparison['differences'][0]['train_reason'] == 'TRAIN_CONSTANT'


def test_large_cross_dtype_values_are_not_lossily_deduplicated(con):
    con.execute('CREATE TABLE train AS SELECT * FROM (VALUES '
        '(1,9007199254740993::BIGINT,9007199254740992::DOUBLE),'
        '(2,9007199254740995::BIGINT,9007199254740996::DOUBLE)) t(case_id,a,b)')
    assert fit_structural_selection(con, 'train', ['a','b']).selected == ('a','b')
