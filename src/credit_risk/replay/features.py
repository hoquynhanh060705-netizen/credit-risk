"""Adapters for existing NB03–07 feature contracts, usable on any case subset."""
import ast
import csv
import json
from pathlib import Path

from credit_risk.contracts import qi


def selected_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return [r for r in csv.DictReader(stream) if r.get('selected', '').lower() == 'true']


def recipes(root):
    """Read existing locked formulas; no notebook execution, data selection or fit."""
    root = Path(root)
    notebook = json.loads(next((root/'notebooks').glob('03_*.ipynb')).read_text(encoding='utf-8'))
    candidates = []
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'candidate_specs' for t in node.targets):
                for row in node.value.elts:
                    # Constants and status names are declarative, never executable.
                    candidates.append([ast.literal_eval(v) if not isinstance(v, ast.Name) else v.id for v in row.elts])
    if not candidates:
        raise ValueError('NB03 candidate_specs not found')
    result = {'credit_bureau_a': [(s[0], s[2], s[6]) for s in candidates if s[5]]}
    def _manifest(rel_path):
        from credit_risk.common.storage import external_path
        return external_path(f'data/processed/{rel_path}', must_exist=True)

    result['credit_bureau_b'] = [(r['feature_name'], r['aggregation'], r['is_count'].lower() == 'true')
        for r in selected_rows(_manifest('credit_bureau_b_audit/feature_manifest.csv'))
        if r['feature_name'] != 'has_credit_bureau_b']
    result['static'] = [(r['feature_name'], qi(r['source_column']) if r['transformation'] == 'IDENTITY / RENAME'
        else r['transformation'], False) for r in selected_rows(_manifest('static_audit/feature_manifest.csv'))]
    result['person'] = [(r['feature_name'], r['formula'], False)
        for r in selected_rows(_manifest('person_audit/person_feature_manifest.csv'))]
    previous = []
    for r in selected_rows(_manifest('previous_application_audit/previous_application_feature_manifest.csv')) :
        q, aggregation = qi(r['source_column']), r['aggregation']
        if aggregation in {'AVG', 'MIN', 'MAX'}:
            expression = f'{aggregation}({q})'
        elif aggregation == 'COUNT_RECORDS':
            expression = 'COUNT(*)'
        elif aggregation == 'COUNT_NON_NULL':
            expression = f'COUNT({q})'
        elif aggregation == 'NUNIQUE_NON_NULL':
            expression = f'CASE WHEN COUNT({q}) > 0 THEN COUNT(DISTINCT {q}) ELSE NULL END'
        elif aggregation == 'TRUE_SHARE_NON_NULL':
            expression = f'AVG(CAST({q} AS DOUBLE))'
        elif aggregation == 'MISSING_RATIO':
            expression = f'COUNT(*) FILTER (WHERE {q} IS NULL) * 1.0 / COUNT(*)'
        else:
            raise ValueError('Unsupported existing aggregation: '+aggregation)
        previous.append((r['feature_name'], expression, False))
    result['previous_application'] = previous
    return result


def build_features(con, feature_recipes):
    """Input views: base plus batch-filtered raw_<source>; no target allowed."""
    con.execute('CREATE TEMP TABLE features AS SELECT case_id, WEEK_NUM, date_decision FROM base')
    for source, specs in feature_recipes.items():
        raw = 'raw_'+source
        schema = con.execute('DESCRIBE '+qi(raw)).fetchall()
        if 'target' in {r[0] for r in schema}:
            raise ValueError('target forbidden in feature inputs')
        columns = [f'CASE WHEN isnan({qi(n)}) THEN NULL ELSE {qi(n)} END AS {qi(n)}'
                   if t in {'FLOAT', 'DOUBLE', 'REAL'} else qi(n) for n, t, *_ in schema]
        clean = 'clean_'+source
        con.execute(f'CREATE TEMP VIEW {qi(clean)} AS SELECT '+', '.join(columns)+f' FROM {qi(raw)}')
        projection = ', '.join(f'{expr} AS {qi(name)}' for name, expr, _ in specs)
        aggregate = 'aggregate_'+source
        con.execute(f'CREATE TEMP TABLE {qi(aggregate)} AS SELECT case_id, {projection} FROM {qi(clean)}'
                    + ('' if source == 'static' else ' GROUP BY case_id'))
        values = [f'COALESCE(s.{qi(name)}, 0) AS {qi(name)}' if zero else f's.{qi(name)}' for name, _, zero in specs]
        if source in {'credit_bureau_a', 'credit_bureau_b'}:
            values.insert(0, f'CAST(s.case_id IS NOT NULL AS INTEGER) AS {qi("has_"+source)}')
        con.execute('CREATE TEMP TABLE features_next AS SELECT f.*, '+', '.join(values)
                    +f' FROM features f LEFT JOIN {qi(aggregate)} s USING(case_id)')
        con.execute('DROP TABLE features')
        con.execute('ALTER TABLE features_next RENAME TO features')
    return 'features'
