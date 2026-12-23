from credit_risk.contracts import TableContract, qi, schema
from credit_risk.quality.keys import check_keys, check_orphans, check_population
from credit_risk.quality.results import require, result


def check_join_output(con, left, output, key='case_id', left_contract=TableContract()):
    checks = [check_keys(con, output, left_contract), check_population(con, left, output, key)]
    before = con.execute(f'SELECT COUNT(*) FROM {qi(left)}').fetchone()[0]
    after = con.execute(f'SELECT COUNT(*) FROM {qi(output)}').fetchone()[0]
    checks.append(result('join_rows', output, {'before': before, 'after': after},
                         'same row count', abs(after-before), 'LEFT JOIN row conservation'))
    return checks


def guarded_left_join(con, left, right, output, *, key='case_id',
                      left_contract=TableContract(), allow_orphans=False):
    """Supports case 1:0..1 and history many:1, never a many:many join."""
    checks = [check_keys(con, left, left_contract), check_keys(con, right, TableContract((key,), True, False))]
    # For history -> base, missing base cases are legal; history outside base is not.
    many_to_one = left_contract.keys != (key,) or not left_contract.unique
    checks.append(check_orphans(con, left if many_to_one else right,
                                 right if many_to_one else left, key, warning=allow_orphans))
    for check in checks:
        require(check)
    left_schema, right_schema = schema(con, left), schema(con, right)
    if dict(left_schema)[key] != dict(right_schema)[key]:
        raise ValueError('Join key types differ')
    new_columns = [n for n, _ in right_schema if n != key]
    collisions = {n.lower() for n, _ in left_schema} & {n.lower() for n in new_columns}
    if collisions:
        raise ValueError('Join column collisions: ' + str(sorted(collisions)))
    added = ''.join(', r.' + qi(n) for n in new_columns)
    con.execute(f'CREATE TABLE {qi(output)} AS SELECT l.*{added} FROM {qi(left)} l '
                f'LEFT JOIN {qi(right)} r USING ({qi(key)})')
    after_checks = check_join_output(con, left, output, key, left_contract)
    for check in after_checks:
        require(check)
    return checks + after_checks
