from credit_risk.contracts import FeatureContract, TableContract, observed_sql, qi, schema
from credit_risk.quality.keys import check_keys
from credit_risk.quality.results import require, result


def profile_missingness(con, relation, column, history_count=None):
    dtype = dict(schema(con, relation))[column]
    q = qi(column)
    float_column = dtype in {'DOUBLE', 'FLOAT', 'REAL'}
    expressions = ['COUNT(*)', f'COUNT(*) FILTER (WHERE {q} IS NULL)']
    expressions += [f'COUNT(*) FILTER (WHERE {p})' if float_column else '0' for p in
                    (f'isnan({q})', f'isinf({q}) AND {q}>0', f'isinf({q}) AND {q}<0')]
    names = ['rows', 'sql_null', 'nan', 'positive_inf', 'negative_inf']
    if history_count:
        h = qi(history_count)
        expressions += [f'COUNT(*) FILTER (WHERE {h} IS NULL OR {h}=0)',
                        f'COUNT(*) FILTER (WHERE {h}>0 AND {q} IS NULL)']
        names += ['no_history', 'history_exists_value_null']
    metrics = dict(zip(names, con.execute(f'SELECT {", ".join(expressions)} FROM {qi(relation)}').fetchone()))
    inf = metrics['positive_inf'] + metrics['negative_inf']
    missing = metrics['sql_null'] + metrics['nan']
    return result('missingness', relation + '.' + column, metrics, 'no infinity; missing retained and reported',
                  inf or missing, 'Infinity is invalid; NULL/NaN are reported without imputation', warning=not inf)


def check_no_history_values(con, relation, feature: FeatureContract, history_count):
    h, q = qi(history_count), qi(feature.name)
    bad = f'{q} IS NULL OR {q}<>0' if feature.zero_when_no_history else f'{q} IS NOT NULL'
    count = con.execute(f'SELECT COUNT(*) FROM {qi(relation)} WHERE ({h} IS NULL OR {h}=0) AND ({bad})').fetchone()[0]
    return result('no_history_values', relation + '.' + feature.name, count,
                  'zero' if feature.zero_when_no_history else 'NULL', count, 'Explicit no-history value policy')


def safe_ratio_sql(numerator, denominator):
    """Inputs are trusted SQL expressions; zero denominator produces NULL."""
    return f'({numerator}) * 1.0 / NULLIF(({denominator}), 0)'


def check_aggregation_counts(con, raw, aggregated, count_column, key='case_id'):
    require(check_keys(con, raw, TableContract((key,), unique=False)))
    require(check_keys(con, aggregated, TableContract((key,))))
    q, c = qi(key), qi(count_column)
    raw_rows = con.execute(f'SELECT COUNT(*) FROM {qi(raw)}').fetchone()[0]
    total = con.execute(f'SELECT COALESCE(SUM({c}),0) FROM {qi(aggregated)}').fetchone()[0]
    differences = con.execute(f'SELECT COUNT(*) FROM '
        f'(SELECT {q}, COUNT(*) n FROM {qi(raw)} GROUP BY {q}) r '
        f'FULL JOIN {qi(aggregated)} a USING ({q}) '
        f'WHERE r.{q} IS NULL OR a.{q} IS NULL OR r.n IS DISTINCT FROM a.{c}').fetchone()[0]
    return result('aggregation_counts', aggregated, {'raw_rows': raw_rows, 'sum_counts': total,
                  'per_case_mismatches': differences}, 'total AND per-case counts conserved',
                  differences + int(total != raw_rows), 'Checks per-case counts, not just total')


def aggregate_history(con, raw, output, *, value_column, category_column, key='case_id'):
    """Aggregate the combined source once: no mean-of-means or shard DISTINCT."""
    q, v, c = qi(key), qi(value_column), qi(category_column)
    require(check_keys(con, raw, TableContract((key,), unique=False)))
    require(profile_missingness(con, raw, value_column))
    observed = observed_sql(value_column, dict(schema(con, raw))[value_column])
    value = f'CASE WHEN {observed} THEN {v} END'
    con.execute(f'CREATE TABLE {qi(output)} AS SELECT {q}, COUNT(*) AS record_count, '
                f'AVG({value}) AS value_mean, COUNT({value}) AS observed_count, '
                f'COUNT(DISTINCT {c}) AS category_distinct_count '
                f'FROM {qi(raw)} GROUP BY {q}')
