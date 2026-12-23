from credit_risk.contracts import TableContract, qi, schema
from credit_risk.quality.results import result


def check_required_columns(con, relation, columns):
    """Check column presence before binding SQL; extra columns remain legal."""
    columns = list(columns)
    names = {name for name, _ in schema(con, relation)}
    missing = sorted(set(columns) - names)
    return result('required_columns', relation, {'missing_columns': missing},
                  list(columns), len(missing), 'Required columns must be present')


def check_keys(con, relation, contract=TableContract()):
    if not contract.keys:
        raise ValueError('A key contract must declare at least one key')
    missing = check_required_columns(con, relation, contract.keys).observed['missing_columns']
    if missing:
        return result('keys', relation, {'missing_columns': sorted(missing)}, list(contract.keys),
                      len(missing), 'Required keys missing')
    keys = ', '.join(map(qi, contract.keys))
    null_predicate = ' OR '.join(f'{qi(k)} IS NULL' for k in contract.keys)
    rows, nulls = con.execute(f'SELECT COUNT(*), COUNT(*) FILTER (WHERE {null_predicate}) FROM {qi(relation)}').fetchone()
    groups, extra = con.execute(f'SELECT COUNT(*), COALESCE(SUM(n-1),0) FROM '
        f'(SELECT COUNT(*) n FROM {qi(relation)} GROUP BY {keys} HAVING COUNT(*)>1)').fetchone()
    samples = con.execute(f'SELECT {keys}, COUNT(*) n FROM {qi(relation)} '
                          f'GROUP BY {keys} HAVING COUNT(*)>1 LIMIT 5').fetchall()
    violations = nulls + (extra if contract.unique else 0) + int(contract.nonempty and rows == 0)
    return result('keys', relation, {'rows': rows, 'null_key_rows': nulls, 'duplicate_groups': groups,
                  'duplicate_extra_rows': extra, 'duplicate_samples': samples},
                  {'keys': list(contract.keys), 'unique': contract.unique, 'nonempty': contract.nonempty},
                  violations, 'Key/grain contract')


def check_population(con, reference, candidate, key='case_id'):
    q = qi(key)
    missing = con.execute(f'SELECT COUNT(*) FROM {qi(reference)} ANTI JOIN {qi(candidate)} USING ({q})').fetchone()[0]
    extra = con.execute(f'SELECT COUNT(*) FROM {qi(candidate)} ANTI JOIN {qi(reference)} USING ({q})').fetchone()[0]
    return result('population', candidate, {'missing_rows': missing, 'extra_rows': extra},
                  {'missing_rows': 0, 'extra_rows': 0}, missing + extra, 'Population comparison in both directions')


def check_orphans(con, source, base, key='case_id', warning=False):
    count = con.execute(f'SELECT COUNT(*) FROM {qi(source)} ANTI JOIN {qi(base)} USING ({qi(key)})').fetchone()[0]
    return result('orphans', source, count, 0, count, 'Source keys outside base', warning)
