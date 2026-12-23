"""Validation and publication of isolated runs. SUCCESS is always written last."""
import hashlib
import json
from pathlib import Path
import uuid

from credit_risk.contracts import qi, qs, schema
from credit_risk.quality.keys import check_keys, check_population
from credit_risk.quality.results import require, result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def check_schema(con, relation, expected):
    actual = schema(con, relation)
    return result('schema', relation, actual, expected, int(actual != expected), 'Column order and types match')


def check_physical_schema(con, path):
    """Inspect actual Parquet names before DuckDB can rename duplicate columns."""
    physical = con.execute('SELECT name,num_children FROM parquet_schema(?) ORDER BY column_id',
                           [Path(path).as_posix()]).fetchall()[1:]
    names = [n for n, _ in physical]
    bad = len(names) != len({n.lower() for n in names}) or any(children not in (None, 0) for _, children in physical)
    return result('physical_schema', str(path), names, 'flat unique column names', int(bad), 'Physical Parquet schema')


def validate_parquet(con, original, path, loaded, *, key='case_id'):
    checks = [require(check_physical_schema(con, path))]
    con.read_parquet(str(path)).create_view(loaded)
    checks += [require(check_schema(con, loaded, schema(con, original))), require(check_keys(con, original)),
               require(check_keys(con, loaded)), require(check_population(con, original, loaded, key))]
    columns = [n for n, _ in schema(con, original) if n != key]
    for start in range(0, len(columns), 12):
        batch = columns[start:start+12]
        predicate = ' OR '.join(f'a.{qi(n)} IS DISTINCT FROM b.{qi(n)}' for n in batch)
        mismatches = con.execute(f'SELECT COUNT(*) FROM {qi(original)} a JOIN {qi(loaded)} b '
                                f'USING ({qi(key)}) WHERE {predicate}').fetchone()[0]
        checks.append(require(result('round_trip_values', loaded + ':' + str(start), mismatches, 0,
                                    mismatches, 'All rows and columns compared, NULL-safe equality')))
    return checks


def export_parquet(con, relation, path, loaded):
    if Path(path).exists():
        raise FileExistsError('Refusing to overwrite: ' + str(path))
    con.execute(f'COPY (SELECT * FROM {qi(relation)} ORDER BY TRY_CAST(date_decision AS DATE), case_id) '
                f'TO {qs(Path(path).as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)')
    return validate_parquet(con, relation, path, loaded)
