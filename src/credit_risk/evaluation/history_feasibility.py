"""Target-free raw-history feasibility audit; diagnostics never filter records.

Run: python -m credit_risk.evaluation.history_feasibility --root .
No model, prediction, target, feature-engineering or dependency changes.
"""
from dataclasses import asdict, dataclass
import argparse
import csv
import json
from pathlib import Path
import tempfile

import duckdb
import pandas as pd

from credit_risk.artifacts import check_physical_schema, sha256, write_json
from credit_risk.contracts import TableContract, qi, qs, schema
from credit_risk.evaluation.segment_analysis import fit_depth_bins
from credit_risk.quality.keys import check_keys, check_orphans, check_population, check_required_columns
from credit_risk.quality.profiles import check_aggregation_counts, profile_missingness
from credit_risk.quality.results import require
from credit_risk.temporal.policy import TemporalEvidence, capability_matrix
from credit_risk.temporal.split import check_decision_dates, temporal_split


BASELINE_RUN = '20261005T185700_73caf4be66'
SOURCES = {
    'credit_bureau_a': ('train_credit_bureau_a_1_[0-3].parquet', 'cba_record_count', '03'),
    'credit_bureau_b': ('train_credit_bureau_b_1.parquet', 'cbb_record_count', '04'),
    'previous_application': ('train_applprev_1_[0-1].parquet', 'prev_application_count', '06'),
    'person': ('train_person_1.parquet', 'person_record_count', '07'),
}
IDENTIFIERS = {'case_id', 'num_group1', 'num_group2', 'personindex_1023L'}


@dataclass(frozen=True)
class AuditConfig:
    min_multi_record_train_cases: int = 1000
    sparse_coverage: float = 0.01
    near_constant_share: float = 0.99
    depth_quantiles: tuple[float, ...] = (0.25, 0.5, 0.75)

    def __post_init__(self):
        if self.min_multi_record_train_cases < 1:
            raise ValueError('Minimum multi-record cases must be positive')
        if not 0 <= self.sparse_coverage <= 1 or not 0 <= self.near_constant_share <= 1:
            raise ValueError('Flag thresholds must be proportions')
        if not self.depth_quantiles or any(not 0 < q < 1 for q in self.depth_quantiles):
            raise ValueError('Quantiles must be between zero and one')


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _frame(con, sql):
    return con.execute(sql).df()


def field_flags(observed, total, distinct, dominant, config=AuditConfig()):
    """Flags annotate candidates, never remove sparse or near-constant fields."""
    coverage = observed / total if total else None
    share = dominant / observed if observed else None
    return dict(coverage=coverage, missingness=1-coverage if coverage is not None else None,
                dominant_share=share, sparse_flag=coverage is not None and coverage < config.sparse_coverage,
                near_constant_flag=share is not None and share >= config.near_constant_share,
                statistically_usable=observed > 0 and distinct > 1)


def source_decision(*, keys_valid, multi_cases, usable_fields, evidence,
                    provisional_basis, config=AuditConfig(), supplementary=False,
                    sequence_candidate_supported=True, multi_time_train_cases=None):
    """Separate structural suitability from temporal authorization.

    A provisional basis permits conditional offline investigation, not certified
    PIT or unrestricted use of newly discovered raw fields.
    """
    structural = ('STRUCTURAL_GO' if keys_valid and multi_cases >= config.min_multi_record_train_cases
                  and usable_fields > 0 else 'STRUCTURAL_NO_GO')
    dataset = evidence.dataset_as_of_verified
    availability = evidence.value_as_of_verified
    temporal_set = ('TEMPORAL_GO' if dataset and availability else
                    'TEMPORAL_CONDITIONAL' if provisional_basis else 'TEMPORAL_NO_GO')
    time_cases = multi_cases if multi_time_train_cases is None else multi_time_train_cases
    ordered = (evidence.order_verified and evidence.anchor_verified and availability
               and sequence_candidate_supported and time_cases >= config.min_multi_record_train_cases)
    temporal_sequence = 'TEMPORAL_GO' if dataset and ordered else 'TEMPORAL_NO_GO'
    set_based = ('NO-GO' if structural != 'STRUCTURAL_GO' or temporal_set == 'TEMPORAL_NO_GO'
                 else 'GO' if temporal_set == 'TEMPORAL_GO' else 'CONDITIONAL')
    sequence = 'GO' if structural == 'STRUCTURAL_GO' and temporal_sequence == 'TEMPORAL_GO' else 'NO-GO'
    return dict(structural_status=structural, temporal_set_status=temporal_set,
                temporal_sequence_status=temporal_sequence, set_based_decision=set_based,
                sequence_decision=sequence, multi_record_train_cases=multi_cases,
                usable_train_fields=usable_fields, supplementary=supplementary)


def protected_hashes(root):
    """Read-only input snapshot, including pre-existing reports and notebooks."""
    paths = []
    for directory in ('data', 'notebooks', 'src', 'docs', 'reports/baseline_segment_analysis'):
        paths += [p for p in (root/directory).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix != '.pyc']
    if (root/'pyproject.toml').exists():
        paths.append(root/'pyproject.toml')
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(paths)}


def load_population(con, root, baseline_run=BASELINE_RUN):
    """Resolve exact V2 membership through baseline provenance, project no target."""
    model_path = root/'data/processed/model_runs'/baseline_run/'model_run_manifest.json'
    manifest = _json(model_path)
    if manifest['status'] != 'SUCCESS' or manifest['preferred_baseline'] != 'lightgbm':
        raise ValueError('Expected successful locked LightGBM baseline')
    run_id = manifest['input_v2_run_id']
    v2 = root/'data/processed/runs'/run_id
    for relative, expected in manifest['source_sha256'].items():
        path = root/Path(relative.replace('\\', '/'))
        if sha256(path) != expected:
            raise ValueError('Baseline-linked input changed: ' + relative)
    run = _json(v2/'run_manifest.json')
    if run['status'] != 'SUCCESS' or run['quality_status'] != 'PASS' or run['run_id'] != run_id:
        raise ValueError('V2 run is not validated')
    projections = []
    for split in ('train', 'validation', 'test'):
        path = v2/(split+'.parquet')
        require(check_physical_schema(con, path))
        con.read_parquet(str(path)).project('case_id, date_decision, ' +
            ', '.join(qi(v[1]) for v in SOURCES.values())).create_view(split+'_input')
        require(check_required_columns(con, split+'_input', ['case_id', 'date_decision']))
        require(check_keys(con, split+'_input'))
        rows = con.execute(f'SELECT COUNT(*) FROM {split}_input').fetchone()[0]
        if rows != run['splits'][split]['rows']:
            raise ValueError('Split row count mismatch: ' + split)
        projections.append(f'SELECT *, {qs(split)} AS split FROM {split}_input')
    con.execute('CREATE TABLE population AS ' + ' UNION ALL '.join(projections))
    require(check_keys(con, 'population'))
    con.read_parquet(str(root/'data/raw/train_base.parquet')).project('case_id, date_decision').create_view('base')
    require(check_keys(con, 'base'))
    require(check_population(con, 'base', 'population'))
    require(check_decision_dates(con, 'population'))
    bad = con.execute('SELECT COUNT(*) FROM population p JOIN base b USING(case_id) '
        'WHERE p.date_decision IS DISTINCT FROM b.date_decision').fetchone()[0]
    if bad:
        raise ValueError('Decision date consistency/parse failure')
    train_end = run['boundaries']['train_end_date']
    val_end = run['boundaries']['validation_end_date']
    expected, _ = temporal_split(con, 'population', train_end, val_end, prefix='audit_expected')
    for split, relation in expected.items():
        require(check_population(con, relation, split+'_input'))
    return dict(baseline_run_id=baseline_run, v2_run_id=run_id, boundaries=run['boundaries'],
                baseline_manifest_sha256=sha256(model_path))


def _depth_case(bins):
    parts = ["WHEN record_count=0 THEN 'NO_HISTORY'"]
    lower = 1
    for cut in bins['distinct_cut_points']:
        label = str(lower) if lower == cut else str(lower)+'-'+str(cut)
        parts.append(f'WHEN record_count<={cut} THEN {qs(label)}')
        lower = cut + 1
    return 'CASE ' + ' '.join(parts) + f' ELSE {qs(str(lower)+"+")} END'


def count_profiles(con, source, config):
    con.execute('CREATE OR REPLACE TABLE counts AS SELECT case_id, COUNT(*) record_count, '
                'MIN(num_group1) min_index, MAX(num_group1) max_index, '
                'COUNT(DISTINCT num_group1) unique_index FROM raw GROUP BY case_id')
    require(check_aggregation_counts(con, 'raw', 'counts', 'record_count'))
    count_column = SOURCES[source][1]
    mismatches = con.execute('SELECT COUNT(*) FROM population p LEFT JOIN counts c USING(case_id) '
        f'WHERE COALESCE(c.record_count,0) IS DISTINCT FROM COALESCE(p.{qi(count_column)},0)').fetchone()[0]
    if mismatches:
        raise ValueError('Raw counts disagree with existing feature counts: ' + source)
    con.execute('CREATE OR REPLACE TABLE case_depth AS SELECT p.case_id, p.split, p.date_decision, '
                'COALESCE(c.record_count,0) record_count FROM population p LEFT JOIN counts c USING(case_id)')
    require(check_keys(con, 'case_depth'))
    require(check_population(con, 'population', 'case_depth'))
    train_counts = con.execute("SELECT record_count FROM case_depth WHERE split='train'").fetchnumpy()['record_count']
    bins = fit_depth_bins(train_counts, config.depth_quantiles)
    bins['fit_population'] = 'TRAIN_CASES_WITH_HISTORY'
    con.execute('ALTER TABLE case_depth ADD COLUMN depth_bin VARCHAR')
    con.execute('UPDATE case_depth SET depth_bin=' + _depth_case(bins))
    summaries = []
    for split in ('train', 'validation', 'test'):
        for subset, predicate in [('ALL_CASES', 'TRUE'), ('HISTORY_PRESENT', 'record_count>0')]:
            row = con.execute('SELECT COUNT(*), MIN(record_count), quantile_cont(record_count,.25), '
                'median(record_count), quantile_cont(record_count,.75), MAX(record_count), '
                'COUNT(*) FILTER(WHERE record_count=0), COUNT(*) FILTER(WHERE record_count=1), '
                'COUNT(*) FILTER(WHERE record_count>1) FROM case_depth '
                f'WHERE split={qs(split)} AND {predicate}').fetchone()
            item = dict(zip(['n_cases','min','q25','median','q75','max','zero_cases','one_case','multi_cases'],row))
            item.update(source=source, split=split, population=subset)
            for label in ('zero','one','multi'):
                field = 'one_case' if label == 'one' else label+'_cases'
                item[label+'_share'] = item[field]/item['n_cases'] if item['n_cases'] else None
            summaries.append(item)
    distribution = _frame(con, 'SELECT split, record_count, depth_bin, COUNT(*) n_cases '
        'FROM case_depth GROUP BY ALL ORDER BY split,record_count')
    distribution['source'] = source
    # Distinguish raw records from unique usable temporal events.
    index = _frame(con, 'SELECT COUNT(*) history_cases, '
        'COUNT(*) FILTER(WHERE min_index<>0 OR max_index+1<>record_count OR unique_index<>record_count) '
        'noncontiguous_cases, MIN(min_index) min_index, MAX(max_index) max_index FROM counts')
    index['source'] = source
    return summaries, distribution, index, bins


def date_candidates(columns):
    return [name for name,dtype in columns if name.endswith('D') or dtype.startswith(('DATE','TIMESTAMP'))]


def date_role(column):
    """Screening labels from field names; never evidence of timestamp semantics."""
    if column.startswith('birth'):
        return 'DEMOGRAPHIC_DATE_NOT_RECORD_EVENT'
    if column.startswith(('employedfrom','empl_employedfrom')):
        return 'EMPLOYMENT_ATTRIBUTE_NOT_RECORD_EVENT'
    if column.startswith(('lastupdate','refreshdate')):
        return 'UPDATE_OR_REFRESH_CANDIDATE_NOT_AVAILABILITY_PROOF'
    if column.startswith(('contractmaturity','dateofcredend','firstnonzeroinstldate')):
        return 'SCHEDULED_OR_END_DATE_CANDIDATE'
    return 'EVENT_DATE_CANDIDATE_REQUIRES_SEMANTIC_REVIEW'


def temporal_profiles(con, source, columns, definitions):
    rows, ordering = [], []
    for column in date_candidates(columns):
        q = qi(column)
        # Comparing stored values is a diagnostic, never an eligibility rule.
        frame = _frame(con, f'SELECT d.split, COUNT(*) n_records, COUNT(*) FILTER(WHERE r.{q} IS NULL) missing, '
            f'COUNT(*) FILTER(WHERE r.{q} IS NOT NULL AND TRY_CAST(r.{q} AS DATE) IS NULL) parse_errors, '
            f'COUNT(*) FILTER(WHERE TRY_CAST(r.{q} AS DATE)<CAST(d.date_decision AS DATE)) before_decision, '
            f'COUNT(*) FILTER(WHERE TRY_CAST(r.{q} AS DATE)=CAST(d.date_decision AS DATE)) same_day, '
            f'COUNT(*) FILTER(WHERE TRY_CAST(r.{q} AS DATE)>CAST(d.date_decision AS DATE)) after_decision, '
            f'COUNT(DISTINCT r.case_id) FILTER(WHERE TRY_CAST(r.{q} AS DATE)>CAST(d.date_decision AS DATE)) after_cases, '
            f'MIN(TRY_CAST(r.{q} AS DATE))::VARCHAR min_stored_date, '
            f'MAX(TRY_CAST(r.{q} AS DATE))::VARCHAR max_stored_date '
            'FROM raw r JOIN case_depth d USING(case_id) GROUP BY d.split ORDER BY d.split')
        for item in frame.to_dict('records'):
            item.update(source=source,column=column,definition=definitions.get(column,''),
                        definition_status='CONFIRMED' if column in definitions else 'SEMANTICS_UNCONFIRMED',
                        definition_source='data/raw/feature_definitions.csv', role=date_role(column),
                        role_basis='NAME_BASED_SCREENING_ONLY_NOT_VERIFIED',
                        timestamp_semantics='SEMANTICS_UNCONFIRMED',
                        after_decision_interpretation='POTENTIAL_LEAKAGE_OR_UNRESOLVED_TEMPORAL_EVIDENCE',
                        post_decision_event_confirmed=False,records_dropped=0)
            rows.append(item)
        diagnostic = _frame(con, f'WITH adjacent AS (SELECT r.case_id,d.split,num_group1, '
            f'TRY_CAST(r.{q} AS DATE) event_date, LAG(TRY_CAST(r.{q} AS DATE)) '
            'OVER(PARTITION BY r.case_id ORDER BY num_group1) previous_date '
            'FROM raw r JOIN case_depth d USING(case_id)), '
            'pairs AS (SELECT split,COUNT(*) FILTER(WHERE event_date IS NOT NULL AND previous_date IS NOT NULL) comparable_pairs, '
            'COUNT(*) FILTER(WHERE event_date>previous_date) increasing_pairs, '
            'COUNT(*) FILTER(WHERE event_date<previous_date) decreasing_pairs, '
            'COUNT(*) FILTER(WHERE event_date=previous_date) equal_pairs FROM adjacent GROUP BY split), '
            f'events AS (SELECT r.case_id,d.split,COUNT(*) n,COUNT(TRY_CAST(r.{q} AS DATE)) timed_records, '
            f'COUNT(DISTINCT TRY_CAST(r.{q} AS DATE)) distinct_times FROM raw r JOIN case_depth d USING(case_id) GROUP BY ALL), '
            'quality AS (SELECT split,COUNT(*) FILTER(WHERE n>1) multi_record_cases, '
            'COUNT(*) FILTER(WHERE distinct_times>=2) two_distinct_stored_dates_cases, '
            'COUNT(*) FILTER(WHERE timed_records>distinct_times) cases_with_date_ties, '
            'COUNT(*) FILTER(WHERE timed_records<n) cases_with_missing_or_invalid_dates FROM events GROUP BY split) '
            'SELECT * FROM pairs JOIN quality USING(split) ORDER BY split')
        diagnostic['source'], diagnostic['column'] = source, column
        diagnostic['chronology_status'] = 'SEMANTICS_UNCONFIRMED'
        ordering.extend(diagnostic.to_dict('records'))
    return rows, ordering


def field_profiles(con, source, columns, definitions, config):
    """Exact value frequencies by split/depth; finite numeric values only.

    Every non-key column stays in the audit and candidate inventory, including
    all-missing, sparse, constant and unresolved dates. Usable denotes observed
    variation, not model readiness, semantic correctness or PIT authorization.
    """
    rows = []
    for position,(column,dtype) in enumerate(columns):
        if column in IDENTIFIERS:
            continue
        if column in date_candidates(columns):
            kind = 'DATE_CANDIDATE'
        elif dtype.startswith(('BIGINT','INTEGER','SMALLINT','TINYINT','DOUBLE','FLOAT','DECIMAL','UBIGINT')):
            kind = 'NUMERIC'
        else:
            kind = 'CATEGORICAL'
        q = qi(column)
        finite = f'{q} IS NOT NULL'
        if dtype in {'DOUBLE','FLOAT','REAL'}:
            finite += f' AND isfinite({q})'
        if kind == 'CATEGORICAL':
            finite += f" AND TRIM(CAST({q} AS VARCHAR))<>''"
        # Reuse the existing missingness framework for source-level diagnostics.
        missing = profile_missingness(con, 'raw', column).observed
        nonfinite = missing['nan'] + missing['positive_inf'] + missing['negative_inf']
        frame = _frame(con, f'WITH values_by_group AS (SELECT d.split,d.depth_bin, '
            f'CASE WHEN {finite} THEN {q} END AS observed_value, COUNT(*) frequency '
            'FROM raw r JOIN case_depth d USING(case_id) GROUP BY ALL) '
            'SELECT split,depth_bin,SUM(frequency)::BIGINT n_records, '
            'COALESCE(SUM(frequency) FILTER(WHERE observed_value IS NOT NULL),0)::BIGINT observed_records, '
            'COUNT(*) FILTER(WHERE observed_value IS NOT NULL) distinct_values, '
            'COALESCE(MAX(frequency) FILTER(WHERE observed_value IS NOT NULL),0)::BIGINT dominant_count '
            'FROM values_by_group GROUP BY split,depth_bin ORDER BY split,depth_bin')
        # TRAIN overall frequencies are computed independently: bin modes cannot be summed.
        overall = con.execute(f'WITH frequencies AS (SELECT CASE WHEN {finite} THEN {q} END AS observed_value, '
            "COUNT(*) frequency FROM raw r JOIN case_depth d USING(case_id) WHERE d.split='train' GROUP BY 1) "
            'SELECT COALESCE(SUM(frequency),0),COALESCE(SUM(frequency) FILTER(WHERE observed_value IS NOT NULL),0), '
            'COUNT(*) FILTER(WHERE observed_value IS NOT NULL),COALESCE(MAX(frequency) FILTER(WHERE observed_value IS NOT NULL),0) '
            'FROM frequencies').fetchone()
        items = frame.to_dict('records') + [dict(zip(
            ['n_records','observed_records','distinct_values','dominant_count'], overall),split='train',depth_bin='ALL_HISTORY')]
        for item in items:
            item.update(field_flags(item['observed_records'],item['n_records'],
                                    item['distinct_values'],item['dominant_count'],config))
            item.update(source=source,column=column,dtype=dtype,kind=kind,definition=definitions.get(column,''),
                        candidate_retained=True, source_nonfinite_records=nonfinite,
                        temporal_component_flag='datemonth' in column or 'dateyear' in column,
                        availability_status='SEMANTICS_UNCONFIRMED')
            rows.append(item)
        if position % 12 == 0:
            print(f'  {source}: profiled field {position+1}/{len(columns)}', flush=True)
    return rows


def source_evidence(root, source):
    """Only local evidence is inherited; no statistical promotion of semantics."""
    notebook = next((root/'notebooks').glob(SOURCES[source][2]+'*.ipynb'))
    inherited = source in ('previous_application','person')
    # NB03/NB04 explicitly document provisional snapshot conditions, not proof.
    basis = ('INHERITED_DATASET_CONTRACT_NOT_INDEPENDENTLY_VERIFIED' if inherited
             else 'DOCUMENTED_SNAPSHOT_CONDITION_NOT_VERIFIED')
    evidence = TemporalEvidence(dataset_contract_inherited=inherited,
        sources=(notebook.relative_to(root).as_posix(),'docs/temporal_assumptions.md'))
    policy_path = root/'data/processed/temporal_semantics_pit_audit/20261005T170700_414286Z/pit_policy.json'
    if source == 'previous_application':
        policy = _json(policy_path)
        evidence = TemporalEvidence(dataset_contract_inherited=True,
            order_verified=policy.get('order_transform_verified',False),
            anchor_verified=policy.get('anchor_comparability_verified',False),
            interval_verified=policy.get('interval_scale_verified',False),
            value_as_of_verified=policy.get('availability_time_verified',False),
            sources=evidence.sources+(policy_path.relative_to(root).as_posix(),))
    return evidence, dict(source=source,dataset_basis=basis,dataset_status='CONDITIONAL',
        chronology_status='CONFIRMED' if evidence.order_verified else 'SEMANTICS_UNCONFIRMED',
        anchor_status='CONFIRMED' if evidence.anchor_verified else 'SEMANTICS_UNCONFIRMED',
        availability_status='CONFIRMED' if evidence.value_as_of_verified else 'SEMANTICS_UNCONFIRMED',
        scope='CONDITIONAL_OFFLINE_RESEARCH_ONLY_NO_PRODUCTION_PIT_CERTIFICATION',
        flags=asdict(evidence),capabilities=capability_matrix(evidence),
        limitations=['num_group1 is an index, not verified chronology',
                    'Stored-date ordering and anchor comparisons are diagnostic only',
                    'Update/refresh timestamps do not establish value availability',
                    'Current balances/status/DPD must not be backdated to event dates',
                    'All raw fields remain candidates for review, not automatically authorized for modeling'])


def _csv(stage, name, rows):
    frame = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    path = stage/(name+'.csv')
    frame.to_csv(path,index=False,float_format='%.17g',lineterminator='\n')
    # Compare exact serialized cells, including order and all values.
    with path.open(encoding='utf-8',newline='') as stream:
        actual = list(csv.reader(stream))
    import io
    expected = list(csv.reader(io.StringIO(frame.to_csv(index=False,float_format='%.17g',lineterminator='\n'))))
    if actual != expected:
        raise ValueError('CSV round-trip mismatch: '+name)
    return dict(path=path.name,rows=len(frame),sha256=sha256(path))


def _summary(decisions, summaries, coverage, temporal, definitions):
    lines = ['# NB14 History Feasibility Audit', '',
        'Target-free descriptive audit. No predictions, model fitting, feature changes or record filtering.', '',
        'Structural suitability is separate from temporal authorization. Sparse (<1%) and near-constant (>=99%) are flags only.', '',
        '## Source decisions', '',
        '| Source | Structural | Temporal set | Temporal sequence | Set-based | Sequence | Multi-record TRAIN cases | Usable TRAIN fields |',
        '|---|---|---|---|---|---|---:|---:|']
    for r in decisions:
        lines.append('| '+' | '.join(str(r[k]) for k in ['source','structural_status','temporal_set_status',
            'temporal_sequence_status','set_based_decision','sequence_decision','multi_record_train_cases','usable_train_fields'])+' |')
    lines += ['', '## Structural measurements', '',
        '| Source | Split | Cases | Min | Q25 | Median | Q75 | Max | Zero share | One share | Multi share |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        if r['population']=='ALL_CASES':
            lines.append('| '+' | '.join(str(r[k]) for k in ['source','split','n_cases','min','q25','median','q75','max',
                'zero_share','one_share','multi_share'])+' |')
    lines += ['', '## Field candidates', '',
        'All non-key fields are retained. Statistically usable means finite/nonblank observed variation; it does not imply verified meaning or PIT safety.', '',
        'Categorical coverage is literal non-NULL/nonblank coverage. Masked codes (including a55475b1) are preserved without inferring missing semantics; high literal coverage is not proof of business completeness.', '',
        '| Source | Field | Kind | TRAIN coverage | Dominant share | Sparse | Near constant |',
        '|---|---|---|---:|---:|---|---|']
    for source in SOURCES:
        selected = [r for r in coverage if r['source']==source and r['split']=='train' and r['depth_bin']=='ALL_HISTORY'
                    and r['kind'] in ('NUMERIC','CATEGORICAL') and r['statistically_usable']]
        selected.sort(key=lambda r: (r['near_constant_flag'],r['sparse_flag'],-r['coverage'],r['column']))
        for r in selected[:8]:
            lines.append('| '+' | '.join(str(r[k]) for k in ['source','column','kind','coverage','dominant_share',
                'sparse_flag','near_constant_flag'])+' |')
    lines += ['', '## Temporal blockers', '',
        '- No verified chronology from num_group1, physical row order, or stored-date monotonicity.',
        '- Event/anchor comparability and transformed calendar scale are unresolved.',
        '- Availability of records and values at decision is not verified; update dates are not availability proof.',
        '- After-decision stored dates are potential leakage / unresolved evidence, not confirmed post-decision events. Zero records dropped.',
        '- A local dictionary describes dateofcredstart_181D as closure; NB03 records an inherited start-date clarification. Both need traceable review; no new independent verification.',
        '- Person birth/birthdate and employment-start attributes do not establish person-record chronology.', '',
        '## NB15 recommendation', '',
        'No unconditional history-modeling GO and no chronological sequence GO. Conditional offline set-based feasibility work only, after a field-level information-set review and explicit acceptance of inherited dataset/snapshot limitations.',
        'Prioritize Previous Application: inherited dataset basis, broad history coverage, varied fields and multi-record structure. Consider A next after snapshot/definition review. B has much smaller coverage, so a targeted later experiment is more appropriate. Person is supplementary and must not be represented as verified chronology.',
        'Depth/coverage flags and exact distributions are screening evidence, not target-based selection or performance estimates. TRAIN-only depth boundaries are applied unchanged to VALIDATION/TEST. No NB15 implemented.', '',
        '## Reproduction', '',
        '`python -m credit_risk.evaluation.history_feasibility --root .`', '',
        'See audit_definitions.json for thresholds and bins, temporal_evidence.json for claim provenance, and analysis_manifest.json for input/output hashes and integrity checks.']
    return '\n'.join(lines)+'\n'


def run_history_audit(root, *, baseline_run=BASELINE_RUN, config=AuditConfig(), output_dir=None):
    root = Path(root).resolve()
    output = Path(output_dir).resolve() if output_dir else root/'reports/history_feasibility_audit'
    if output != root/'reports/history_feasibility_audit':
        raise ValueError('Audit output must be reports/history_feasibility_audit under root')
    before = protected_hashes(root)
    print('Validate exact baseline-linked V2 membership (target/prediction not projected)',flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.history-audit-',dir=output.parent) as work:
        stage = Path(work)
        con = duckdb.connect()
        con.execute("SET memory_limit='1GB'")
        con.execute('SET threads=2')
        con.execute('SET temp_directory='+qs(str(stage/'spill')))
        try:
            provenance = load_population(con,root,baseline_run)
            with (root/'data/raw/feature_definitions.csv').open(encoding='utf-8-sig') as f:
                definitions = {r['Variable']:r['Description'] for r in csv.DictReader(f)}
            inventory, summaries, distributions, key_audits = [],[],[],[]
            temporal, ordering, fields, decisions, evidence_rows = [],[],[],[],[]
            audit_definitions = dict(config=asdict(config),baseline=provenance,target_used=False,prediction_used=False,
                depth_bin_fit_population='TRAIN_ONLY_NONZERO_COUNTS',bins={},
                flags_only=['sparse_coverage','near_constant_share'],
                statistically_usable='At least one observed value and at least two distinct values; not semantic or PIT certification',
                field_candidates='All non-key fields retained regardless of flags or statistical usability',
                excluded_identifiers=sorted(IDENTIFIERS),
                coverage_basis='Finite numeric or non-NULL/nonblank categorical raw values, record-weighted within split/depth',
                masked_category_policy='Retain original masked codes; no undocumented missing-token inference',
                population_denominators='ALL_CASES includes zero history; HISTORY_PRESENT is separate',
                record_count_meaning='Supplied rows, not automatically distinct contracts or chronological events',
                sequence_go_requirements=['structural_go','verified dataset information set','verified chronology',
                    'verified anchor comparability','verified value availability'],records_dropped=0)
            for source,(pattern,_,_) in SOURCES.items():
                print('Audit source: '+source,flush=True)
                paths = sorted((root/'data/raw').glob(pattern))
                expected_shards = {'credit_bureau_a':4,'credit_bureau_b':1,'previous_application':2,'person':1}[source]
                if len(paths)!=expected_shards:
                    raise ValueError('Missing/unexpected source shards: '+source)
                for path in paths:
                    require(check_physical_schema(con,path))
                con.read_parquet([str(p) for p in paths],union_by_name=False).create_view('raw',replace=True)
                columns = schema(con,'raw')
                require(check_required_columns(con,'raw',['case_id','num_group1']))
                keys = check_keys(con,'raw',TableContract(('case_id','num_group1')))
                orphans = check_orphans(con,'raw','population')
                key_audits.append(dict(source=source,keys_status=keys.status,orphans_status=orphans.status,
                    **keys.observed,orphan_records=orphans.observed))
                require(keys); require(orphans)
                negative = con.execute('SELECT COUNT(*) FROM raw WHERE num_group1<0').fetchone()[0]
                if negative:
                    raise ValueError('Negative group index: '+source)
                raw_rows = con.execute('SELECT COUNT(*) FROM raw').fetchone()[0]
                for path in paths:
                    count = con.execute('SELECT sum(num_rows) FROM parquet_file_metadata(?)',[str(path)]).fetchone()[0]
                    inventory.append(dict(source=source,path=path.relative_to(root).as_posix(),n_records=count,
                        n_columns=len(columns),sha256=sha256(path),supplementary=source=='person',
                        group_columns=';'.join(n for n,_ in columns if n.startswith('num_group')),
                        date_candidates=';'.join(date_candidates(columns))))
                source_summaries, distribution, indices, bins = count_profiles(con,source,config)
                summaries.extend(source_summaries); distributions.append(distribution)
                key_audits[-1].update(indices.to_dict('records')[0])
                key_audits[-1]['negative_index_records'] = negative
                audit_definitions['bins'][source] = bins
                temp,order = temporal_profiles(con,source,columns,definitions)
                temporal.extend(temp); ordering.extend(order)
                source_fields = field_profiles(con,source,columns,definitions,config)
                fields.extend(source_fields)
                evidence,evidence_row = source_evidence(root,source)
                evidence_rows.append(evidence_row)
                usable = sum(r['statistically_usable'] and r['kind'] in ('NUMERIC','CATEGORICAL')
                    for r in source_fields if r['split']=='train' and r['depth_bin']=='ALL_HISTORY')
                multi = next(r['multi_cases'] for r in source_summaries if r['split']=='train' and r['population']=='ALL_CASES')
                event_columns = [name for name in date_candidates(columns)
                                 if date_role(name)=='EVENT_DATE_CANDIDATE_REQUIRES_SEMANTIC_REVIEW']
                time_cases = max((r['two_distinct_stored_dates_cases'] for r in order
                    if r['split']=='train' and r['column'] in event_columns),default=0)
                decision = source_decision(keys_valid=True,multi_cases=multi,usable_fields=usable,evidence=evidence,
                    provisional_basis=True,config=config,supplementary=source=='person',
                    sequence_candidate_supported=bool(event_columns),multi_time_train_cases=time_cases)
                decision.update(source=source,chronology_status=evidence_row['chronology_status'],
                    anchor_status=evidence_row['anchor_status'],availability_status=evidence_row['availability_status'],
                    dataset_basis=evidence_row['dataset_basis'],structural_keys_population='PASS',
                    max_train_cases_with_two_distinct_stored_event_candidate_dates=time_cases,
                    date_count_status='DIAGNOSTIC_NOT_VERIFIED_TEMPORAL_EVENTS',
                    statistically_usable_numeric_fields=sum(r['statistically_usable'] and r['kind']=='NUMERIC' for r in source_fields
                        if r['split']=='train' and r['depth_bin']=='ALL_HISTORY'),
                    statistically_usable_categorical_fields=sum(r['statistically_usable'] and r['kind']=='CATEGORICAL' for r in source_fields
                        if r['split']=='train' and r['depth_bin']=='ALL_HISTORY'))
                decisions.append(decision)
                conserved = con.execute('SELECT SUM(record_count) FROM case_depth').fetchone()[0]
                if raw_rows!=conserved:
                    raise ValueError('Raw population not conserved')
            artifacts = {}
            for name,rows in [('source_inventory',inventory),('record_count_summary',summaries),
                ('depth_distribution',pd.concat(distributions,ignore_index=True)),('record_key_audit',key_audits),
                ('ordering_diagnostics',ordering),('temporal_diagnostics',temporal),
                ('field_coverage_by_depth',fields),('source_decisions',decisions)]:
                artifacts[name] = _csv(stage,name,rows)
            temporal_evidence = dict(sources=evidence_rows,
                definition_conflicts=[dict(column='dateofcredstart_181D',local_dictionary=definitions.get('dateofcredstart_181D'),
                    inherited_notebook_clarification='NB03 records start-date clarification from source Edits',
                    independently_verified=False,status='CONDITIONAL_REQUIRES_TRACEABLE_REVIEW')])
            for name,value in [('audit_definitions',audit_definitions),('temporal_evidence',temporal_evidence)]:
                write_json(stage/(name+'.json'),value)
                if _json(stage/(name+'.json')) != json.loads(json.dumps(value)):
                    raise ValueError('JSON read-back mismatch')
                artifacts[name] = dict(path=name+'.json',sha256=sha256(stage/(name+'.json')))
            (stage/'summary.md').write_text(_summary(decisions,summaries,fields,temporal,audit_definitions),encoding='utf-8')
            artifacts['summary'] = dict(path='summary.md',sha256=sha256(stage/'summary.md'))
            after = protected_hashes(root)
            if before != after:
                raise ValueError('Protected project input changed; refuse publication')
            manifest = dict(status='SUCCESS',audit='NB14_HISTORY_FEASIBILITY',provenance=provenance,
                source_code_sha256=sha256(Path(__file__)),protected_input_sha256=before,
                protected_files_unchanged=len(before),artifacts=artifacts,
                target_used=False,prediction_used=False,models_trained=0,records_dropped=0,
                checks=dict(physical_schemas='PASS',record_keys='PASS',orphans='PASS',split_population='PASS',
                    date_consistency='PASS',split_boundaries='PASS',raw_vs_existing_counts='PASS',
                    row_conservation='PASS',output_round_trip='PASS',protected_input_integrity='PASS'))
            write_json(stage/'analysis_manifest.json',manifest)
            output.mkdir(exist_ok=True)
            for artifact in artifacts.values():
                (stage/artifact['path']).replace(output/artifact['path'])
            (stage/'analysis_manifest.json').replace(output/'analysis_manifest.json')
            print('PASS: validated audit published; protected files unchanged',flush=True)
            return manifest
        finally:
            con.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    parser.add_argument('--baseline-run',default=BASELINE_RUN)
    args = parser.parse_args()
    run_history_audit(args.root,baseline_run=args.baseline_run)


if __name__=='__main__':
    main()
