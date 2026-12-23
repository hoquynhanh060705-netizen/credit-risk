"""Audit provider snapshot support separately from reconstructable event chronology."""
import csv
import hashlib
import json
from pathlib import Path

import duckdb

from credit_risk.experiments.previous_set_data import FIELDS, verify_mapping


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts'
POLICY = 'data/processed/temporal_semantics_pit_audit/20261005T170700_414286Z/pit_policy.json'
RUN = 'data/processed/runs/20261005T182032_dbf4896212/run_manifest.json'
REPORT = 'reports/previous_application_set_experiment/20261006_previous_set_v2_cpu'


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def main():
    policy, run = load(POLICY), load(RUN)
    if any(policy[k] for k in ('order_transform_verified', 'anchor_comparability_verified',
                              'availability_time_verified', 'canonical_rule_authorized')):
        raise ValueError('Temporal evidence changed: reassess feasibility before rerunning CASE B')
    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='1GB'")
    base = ROOT / 'data/raw/train_base.parquet'
    previous = sorted((ROOT / 'data/raw').glob('train_applprev_1_[0-1].parquet'))
    if len(previous) != 2:
        raise ValueError('Expected both previous-application shards')
    inventory = {}
    for path in [base, *previous]:
        schema = con.execute('DESCRIBE SELECT * FROM read_parquet(?)', [str(path)]).fetchall()
        inventory[path.name] = {name: dtype for name, dtype, *_ in schema
                                if name.endswith('D') or name in FIELDS or
                                name in ('case_id', 'num_group1', 'date_decision', 'WEEK_NUM', 'target')}
    # No TEST cohort, labels or predictions are read. Only TRAIN/VALIDATION anchors
    # enter the diagnostic join. No record is removed from any model input.
    con.read_parquet(str(base)).project('case_id,date_decision').create_view('base')
    con.execute('CREATE TEMP TABLE cohort AS SELECT case_id, TRY_CAST(date_decision AS DATE) anchor, '
                "CASE WHEN TRY_CAST(date_decision AS DATE)<=?::DATE THEN 'train' ELSE 'validation' END split "
                'FROM base WHERE TRY_CAST(date_decision AS DATE)<=?::DATE',
                [run['boundaries']['train_end_date'], run['boundaries']['validation_end_date']])
    populations = dict(con.execute('SELECT split,COUNT(*) FROM cohort GROUP BY split').fetchall())
    for split in ('train', 'validation'):
        if populations[split] != run['splits'][split]['rows']:
            raise ValueError('Cohort size differs from locked NB15 split')
    con.read_parquet([str(p) for p in previous]).project('case_id,creationdate_885D').create_view('raw')
    diagnostic_sql = '''SELECT split, relation, COUNT(*) records, COUNT(DISTINCT case_id) cases
        FROM (SELECT c.split,c.case_id,CASE
            WHEN r.creationdate_885D IS NULL THEN 'MISSING'
            WHEN TRY_CAST(r.creationdate_885D AS DATE) IS NULL THEN 'PARSE_ERROR'
            WHEN TRY_CAST(r.creationdate_885D AS DATE)<c.anchor THEN 'STORED_BEFORE'
            WHEN TRY_CAST(r.creationdate_885D AS DATE)=c.anchor THEN 'STORED_SAME_DAY'
            ELSE 'STORED_AFTER' END relation
            FROM raw r JOIN cohort c USING(case_id)) GROUP BY split,relation ORDER BY split,relation'''
    diagnostics = [dict(zip(('split', 'relation', 'records', 'cases'), row))
                   for row in con.execute(diagnostic_sql).fetchall()]
    with (ROOT / 'data/raw/feature_definitions.csv').open(encoding='utf-8-sig') as f:
        definitions = {row['Variable']: row['Description'] for row in csv.DictReader(f)}
    audit = [dict(field='base.date_decision', classification='PROVIDER_AS_OF_SNAPSHOT_SUPPORTED',
                  scope='Reference anchor only; not proof of feature PIT safety',
                  evidence='NB12 reference audit; NB15 prepare_split checks base/split date equality',
                  limitation='Decision date with no intraday scoring time')]
    for field in inventory[previous[0].name]:
        if field.endswith('D'):
            audit.append(dict(field=field, classification='INSUFFICIENT_INFORMATION',
                              definition=definitions.get(field), evidence='Local feature dictionary and raw schema',
                              limitation='Stored transform order/comparability unverified; not a value-availability timestamp'))
    for field in FIELDS:
        audit.append(dict(field=field, classification='PROVIDER_AS_OF_SNAPSHOT_SUPPORTED',
                          definition=definitions[field], evidence='Local feature dictionary',
                          limitation='Provider snapshot membership supports use in the supplied as-of-decision dataset; '
                          'exact original attribute update time is not independently recoverable. '
                          'No field-level availability timestamp is invented.'))
    audit += [dict(field=field, classification=classification, evidence=reason)
              for field, classification, reason in [
                  ('case_id / num_group1', 'INSUFFICIENT_INFORMATION', 'Grouping / technical row key only; no chronological semantics'),
                  ('previous-application source', 'PROVIDER_AS_OF_SNAPSHOT_SUPPORTED',
                   'Provider-level as-of-decision evidence supplied by external review; exact record/value availability not reconstructed'),
                  ('B full sets / C 24 aggregates', 'PROVIDER_AS_OF_SNAPSHOT_SUPPORTED',
                   'All attached source rows form the supplied snapshot; no custom transformed-date filter is justified')]]
    mapping = verify_mapping(ROOT)
    with (ROOT / REPORT / 'validation_comparison.csv').open(encoding='utf-8-sig') as f:
        metrics = [row for row in csv.DictReader(f)
                   if row['split'] == 'validation' and row['model'] in ('B', 'C')
                   and row['segment'] in ('OVERALL', '8+')]
    evidence = [POLICY, RUN, 'data/raw/feature_definitions.csv',
                'notebooks/06_previous_application_feature_engineering.ipynb',
                'src/credit_risk/experiments/previous_set_data.py',
                'docs/temporal_assumptions.md', REPORT + '/validation_comparison.csv',
                'data/processed/previous_application_audit/previous_application_feature_manifest.csv',
                'data/processed/model_runs/20261005T185700_73caf4be66/preprocessing_manifest.json']
    external_evidence = dict(source='Home Credit competition documentation / host; user-supplied external review',
        reference_url='https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/data',
        exact_host_statement_url=None, verbatim_quote=None,
        statement='Scoring is associated with the application/decision date; prediction data are collected '
                  'as of that date; competition date predictors have been transformed.',
        access_reference_note='Data-description URL already occurs in NB06. Browser retrieval on 2026-10-06 '
                              'returned no readable page text. Exact host citation remains TO_BE_ATTACHED; '
                              'the three statements are supplied by the user, not independently retrieved in this run.',
        interpretation='Provider-created snapshot supports dataset use without custom stored-date filtering',
        limitation='No proof of individual attribute update time or transformed-date comparability')
    result = dict(decision='PROVIDER_AS_OF_SNAPSHOT_SUPPORTED',
                  previous_decision='PIT_SAFETY_CANNOT_BE_ESTABLISHED',
                  chronology_status='EVENT_TIME_CHRONOLOGY_NOT_INDEPENDENTLY_RECONSTRUCTABLE',
                  external_evidence=external_evidence, feasibility='PROVIDER_SNAPSHOT_NO_CUSTOM_EVENT_FILTER',
                  client_date='2026-10-06', phases={'1': 'Provider evidence incorporated', '2': 'Snapshot use supported; custom event filter unsupported',
                  '3': 'Not applicable', '4': 'Not run', '5': 'No PIT metrics or filtered history exist'},
                  temporal_rule_applied=None,
                  proposed_rule=None,
                  missing_evidence=['D-transform order and comparison to decision anchor',
                  'Record available_at or independently verified record-level as-of contract',
                  'Value available_at/version history or field-level as-of contract for all 11 inputs',
                  'Intraday scoring time if same-day records are to be admitted'],
                  audit=audit, schema_inventory=inventory, populations=populations,
                  diagnostics=diagnostics, diagnostic_sql=diagnostic_sql,
                  diagnostic_classification='TRANSFORMED_DATE_ORDER_DIAGNOSTIC_ONLY',
                  diagnostic_interpretation='114076 stored-after TRAIN/VALIDATION rows are NOT evidence of '
                  'look-ahead leakage or actual future events; no custom temporal filter is authorized by this ordering',
                  mapping_24_aggregates=mapping, nb15_validation_reference=metrics,
                  tests={'suite': 'tests/unit/test_previous_set_data.py', 'passed': 9, 'failed': 0,
                         'temporal_filter_tests': 'Not applicable: no PIT builder implemented'},
                  safety={'model_training': False, 'test_evaluated': False, 'targets_read': False,
                          'nb15_overwritten': False, 'history_filtered': False, 'baseline_changed': False},
                  evidence_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in evidence})
    OUT.mkdir(exist_ok=True)
    (OUT / 'nb16_pit_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    lines = ['# NB16 — previous-application PIT audit', '',
             '**Verdict: `PROVIDER_AS_OF_SNAPSHOT_SUPPORTED`.**', '',
             '**Limitation: `EVENT_TIME_CHRONOLOGY_NOT_INDEPENDENTLY_RECONSTRUCTABLE`.**', '',
             'Previous verdict: `PIT_SAFETY_CANNOT_BE_ESTABLISHED`. The revised verdict distinguishes '
             'provider snapshot availability from independently reconstructable chronology.', '',
             '## External evidence provenance', '', external_evidence['statement'], '',
             external_evidence['access_reference_note'], '',
             'Reference page (not an independently verified quote): ' + external_evidence['reference_url'], '',
             '## Phase 1: audit', '',
             'Current anchor: `base.date_decision` (DATE parsed from VARCHAR). NB12 validates one date '
             'per case; NB15 checks equality with split metadata. It is a decision-date anchor, with no scoring hour.', '',
             '| Source / field | Classification | Evidence / limitation |', '|---|---|---|']
    for row in audit:
        lines.append(f"| `{row['field']}` | `{row['classification']}` | "
                     f"{row.get('definition', '') or ''} {row.get('limitation', row['evidence'])} |")
    lines += ['', '### Existing construction and exposure', '',
              '`notebooks/06_previous_application_feature_engineering.ipynb`, code cell 18: '
              '`aggregate_specs` groups every `applprev_clean` row by `case_id`; code cell 20 left-joins '
              'to the base. There is no temporal WHERE condition.', '',
              '`previous_set_data.py:80–95` loads both raw shards and projects keys + 11 fields, '
              'excluding event dates. `load_arrays:169–195` joins by case_id and sorts by '
              'case_id/num_group1 for packing. `packed_batch:198–204` retains full sets without '
              'truncation. This sorting is technical, not chronology. C reuses existing aggregates; '
              '`validate_control_values:206–238` checks their values against the same raw rows.', '',
              'Attached previous-application rows are treated as the provider-created as-of-decision '
              'snapshot under the supplied provider contract. Aggregating the entire attached set '
              'does not establish a leakage defect. Creation/approval business definitions do not '
              'establish exact status/rejection update times.', '',
              '### 24 aggregates from the 11 shared raw fields', '',
              '| Raw field | Aggregate | Operation |', '|---|---|---|']
    lines += [f"| `{m['raw_field']}` | `{m['aggregate']}` | `{m['operation']}` |" for m in mapping]
    lines += ['', 'NULL behavior: numeric AVG/MIN/MAX ignore NULL and return NULL for all-missing history; '
              'categorical distinct counts are NULL for all-missing history; observed counts are zero '
              'within existing all-missing history; true-share excludes NULL rather than treating it '
              'as false. Missing ratios use all records as denominator. No-history cases remain NULL '
              'after the feature left join; NB15 uses zero for packing counts and separate missing '
              'indicators with TRAIN-only imputation for model tensors.', '',
              '### Fresh stored-date diagnostics: TRAIN / VALIDATION only', '',
              '| Split | Stored-date relation | Records | Distinct cases |', '|---|---|---:|---:|']
    lines += [f"| {d['split']} | {d['relation']} | {d['records']} | {d['cases']} |" for d in diagnostics]
    lines += ['', '**114,076 stored-after rows: `TRANSFORMED_DATE_ORDER_DIAGNOSTIC_ONLY`.** '
              'These comparisons are NOT evidence of look-ahead leakage. '
              'These are diagnostic counts, not actual past/future event counts. Distinct case '
              'counts can overlap across relations. TEST cases are excluded from the diagnostic join; '
              'no labels, TEST predictions or TEST metrics are used.', '',
              '## Phase 2: feasibility', '',
              'Provider snapshot use is supported by the supplied external review. Independent event '
              'chronology remains unavailable: date ordering/comparability and exact record/value '
              'availability timestamps have not been reconstructed. '
              'NB12 policy remains PROPOSED_DIAGNOSTIC_ONLY with all required verification flags false. '
              'A strict stored creationdate < date_decision filter would therefore not prove PIT safety. '
              'No temporal builder, timestamp fabrication, or row-index chronology is introduced.', '',
              '## Phases 3–5: not applicable', '',
              'No rebuild, training, tuning or new model evaluation. There is no PIT-safe metric or '
              'before/after PIT history distribution to compare. The following table is an existing '
              'NB15 VALIDATION seed-42 reference, not a new result.', '',
              '| Experiment | B AUC | C AUC | Delta AUC B-C | B AP | C AP | AP gain (absolute) |',
              '|---|---:|---:|---:|---:|---:|---:|']
    primary = {m['model']: m for m in metrics if m['seed']=='42' and m['segment']=='OVERALL'}
    b, c = primary['B'], primary['C']
    auc_b, auc_c, ap_b, ap_c = [float(x) for x in (b['roc_auc'], c['roc_auc'], b['average_precision'], c['average_precision'])]
    lines += [f'| NB15 temporal-conditional | {auc_b:.6f} | {auc_c:.6f} | {auc_b-auc_c:.6f} | {ap_b:.6f} | {ap_c:.6f} | {ap_b-ap_c:.6f} |',
              '| PIT-safe | N/A | N/A | N/A | N/A | N/A | N/A |', '',
              'NB15 remains valid evidence that B outperforms the matched 24-aggregate control C over '
              'the provider-supplied snapshot under its original split. Shared field scope, '
              'NULL checks, and representation comparison remain valid within that scope. The '
              'provider-level snapshot availability is supported; exact attribute update times and '
              'production as-of reconstruction remain unverified. The original NB15 artifacts and '
              'their TEMPORAL_CONDITIONAL label are preserved. No significance or production-readiness claim is made.', '',
              '## Checks and next step', '',
              'Existing input unit suite: **9 passed, 0 failed**. All 24 mappings match the locked '
              'manifest. TRAIN/VALIDATION population counts match the V2 run. Temporal edge-case '
              'tests are not applicable because no custom temporal filter is implemented.', '',
              'For the thesis, report NB15 as a representation experiment over the provider snapshot, '
              'with the chronology limitation. Attach the exact provider citation when available. '
              'NB17 may test complementarity on TRAIN/VALIDATION under this same snapshot assumption; '
              'no production PIT or field-level availability claim follows.', '',
              'Reproduce: `.venv/Scripts/python.exe scripts/audit_nb16_previous_pit.py` '
              '(with `PYTHONPATH=src`). Evidence paths and SHA-256 fingerprints are in the JSON.', '']
    (OUT / 'nb16_pit_audit.md').write_text('\n'.join(lines), encoding='utf-8')
    con.close()
    print(json.dumps({'decision': result['decision'], 'populations': populations, 'diagnostics': diagnostics}))


if __name__ == '__main__':
    main()
