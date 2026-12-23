from datetime import date
from itertools import combinations

from credit_risk.contracts import qi, qs
from credit_risk.quality.keys import check_keys, check_population, check_required_columns
from credit_risk.quality.results import require, result


def check_decision_dates(con, relation, time_column='date_decision', *, check_id='decision_dates'):
    """A valid prediction anchor is required, without certifying event-time PIT."""
    require(check_required_columns(con, relation, [time_column]))
    t = f'TRY_CAST({qi(time_column)} AS DATE)'
    invalid = con.execute(f'SELECT COUNT(*) FROM {qi(relation)} WHERE {t} IS NULL').fetchone()[0]
    return result(check_id, relation, invalid, 0, invalid, 'All decision dates must parse')


def temporal_split(con, master, train_end, validation_end, prefix='v2_raw', time_column='date_decision'):
    train_end, validation_end = date.fromisoformat(str(train_end)), date.fromisoformat(str(validation_end))
    if train_end >= validation_end:
        raise ValueError('Temporal boundaries must be strictly increasing')
    require(check_keys(con, master))
    t = f'TRY_CAST({qi(time_column)} AS DATE)'
    require(check_decision_dates(con, master, time_column, check_id='split_dates'))
    first, second = 'DATE ' + qs(train_end.isoformat()), 'DATE ' + qs(validation_end.isoformat())
    predicates = {'train': f'{t}<={first}', 'validation': f'{t}>{first} AND {t}<={second}', 'test': f'{t}>{second}'}
    relations, checks = {}, []
    for name, predicate in predicates.items():
        rel = prefix + '_' + name
        con.execute(f'CREATE VIEW {qi(rel)} AS SELECT * FROM {qi(master)} WHERE {predicate}')
        checks.append(require(check_keys(con, rel)))
        relations[name] = rel
    for left, right in combinations(relations.values(), 2):
        overlap = con.execute(f'SELECT COUNT(*) FROM {qi(left)} JOIN {qi(right)} USING (case_id)').fetchone()[0]
        checks.append(require(result('split_overlap', left + '/' + right, overlap, 0, overlap, 'Disjoint split keys')))
    union = prefix + '_population'
    con.execute(f'CREATE VIEW {qi(union)} AS ' + ' UNION ALL '.join(f'SELECT case_id FROM {qi(r)}' for r in relations.values()))
    checks += [require(check_keys(con, union)), require(check_population(con, master, union))]
    return relations, checks
