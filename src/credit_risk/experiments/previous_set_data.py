"""TRAIN-only preprocessing and unordered Previous sets with matched scope."""
import csv
import json
from pathlib import Path

import numpy as np

from credit_risk.artifacts import check_physical_schema, sha256
from credit_risk.contracts import TableContract, qi, qs
from credit_risk.quality.keys import check_keys, check_orphans, check_population
from credit_risk.quality.profiles import check_aggregation_counts
from credit_risk.quality.results import require
from credit_risk.temporal.split import check_decision_dates


NUMERIC = ('credamount_590A','annuity_853A','mainoccupationinc_437A','downpmt_134A','tenor_203L')
CATEGORICAL = ('credtype_587L','status_219L','rejectreason_755M','education_1138M')
BOOLEAN = ('isbidproduct_390L','isdebitcard_527L')
FIELDS = NUMERIC+CATEGORICAL+BOOLEAN
MAPPING = {
    'case_id': ('prev_application_count',),
    'credamount_590A': ('prev_credit_amount_mean','prev_credit_amount_min','prev_credit_amount_max',
                      'prev_credit_amount_non_null_count','prev_credit_amount_missing_ratio'),
    'annuity_853A': ('prev_annuity_mean','prev_annuity_max'),
    'mainoccupationinc_437A': ('prev_main_income_mean','prev_main_income_max',
                             'prev_main_income_non_null_count','prev_main_income_missing_ratio'),
    'downpmt_134A': ('prev_downpayment_mean','prev_downpayment_max'),
    'tenor_203L': ('prev_tenor_mean','prev_tenor_max'),
    'credtype_587L': ('prev_credit_type_nunique',),
    'status_219L': ('prev_application_status_nunique',),
    'rejectreason_755M': ('prev_rejection_reason_nunique',),
    'education_1138M': ('prev_education_nunique',),
    'isbidproduct_390L': ('prev_cross_sell_observed_count','prev_cross_sell_true_share'),
    'isdebitcard_527L': ('prev_debit_card_observed_count','prev_debit_card_true_share'),
}
AGGREGATES = tuple(name for values in MAPPING.values() for name in values)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_mapping(root):
    """Fail closed if the existing aggregates use different raw information."""
    path = root/'data/processed/previous_application_audit/previous_application_feature_manifest.csv'
    with path.open(encoding='utf-8-sig') as f:
        manifest = {r['feature_name']:r for r in csv.DictReader(f)}
    baseline = read_json(root/'data/processed/model_runs/20261005T185700_73caf4be66/preprocessing_manifest.json')
    selected = [p for p in baseline['predictors'] if p.startswith('prev_')]
    if set(selected)!=set(AGGREGATES) or len(selected)!=24:
        raise ValueError('Expected exactly the 24 locked Previous predictors')
    rows = []
    for raw, features in MAPPING.items():
        for feature in features:
            row = manifest[feature]
            if row['source_column']!=raw:
                raise ValueError('Unexpected field scope: '+feature)
            rows.append(dict(raw_field=raw,aggregate=feature,operation=row['aggregation'],
                             case_id_role='GROUPING_AND_COUNT_ONLY' if raw=='case_id' else 'INPUT_FIELD'))
    return rows


def initialize_inputs(con,root,baseline_run='20261005T185700_73caf4be66'):
    model = root/'data/processed/model_runs'/baseline_run
    baseline = read_json(model/'model_run_manifest.json')
    if baseline['status']!='SUCCESS' or baseline['preferred_baseline']!='lightgbm':
        raise ValueError('Locked successful LightGBM baseline required')
    v2 = root/'data/processed/runs'/baseline['input_v2_run_id']
    # Hash verification is limited to non-TEST inputs before lock. TEST hashes
    # are verified by the dedicated evaluator after the lock has been persisted.
    for relative,expected in baseline['source_sha256'].items():
        path = root/Path(relative.replace('\\','/'))
        if path.name=='test.parquet':
            continue
        if sha256(path)!=expected:
            raise ValueError('Baseline-linked input changed: '+relative)
    run = read_json(v2/'run_manifest.json')
    if run['status']!='SUCCESS' or run['quality_status']!='PASS':
        raise ValueError('Invalid V2 run')
    con.read_parquet(str(root/'data/raw/train_base.parquet')).project('case_id,date_decision').create_view('base')
    require(check_keys(con,'base')); require(check_decision_dates(con,'base'))
    paths = sorted((root/'data/raw').glob('train_applprev_1_[0-1].parquet'))
    if len(paths)!=2:
        raise ValueError('Expected both Previous shards')
    for path in paths:
        require(check_physical_schema(con,path))
    # No event dates are projected and num_group1 is only a technical row key.
    con.read_parquet([str(p) for p in paths]).project('case_id,num_group1,'+
        ','.join(qi(p) for p in FIELDS)).create_view('previous_raw')
    require(check_keys(con,'previous_raw',TableContract(('case_id','num_group1'))))
    require(check_orphans(con,'previous_raw','base'))
    con.execute('CREATE TABLE previous_counts AS SELECT case_id,COUNT(*) record_count FROM previous_raw GROUP BY case_id')
    require(check_aggregation_counts(con,'previous_raw','previous_counts','record_count'))
    return model,v2,baseline,run


def prepare_split(con,path,split,run):
    """Only call for TEST after the experiment lock/receipt checks."""
    require(check_physical_schema(con,path))
    con.read_parquet(str(path)).project('case_id,date_decision,target,'+
        ','.join(qi(p) for p in AGGREGATES)).create_view('input_'+split)
    require(check_keys(con,'input_'+split)); require(check_decision_dates(con,'input_'+split))
    start=run['boundaries']['train_end_date']; end=run['boundaries']['validation_end_date']
    predicates={'train':f'CAST(date_decision AS DATE)<={qs(start)}::DATE',
        'validation':f'CAST(date_decision AS DATE)>{qs(start)}::DATE AND CAST(date_decision AS DATE)<={qs(end)}::DATE',
        'test':f'CAST(date_decision AS DATE)>{qs(end)}::DATE'}
    con.execute(f'CREATE OR REPLACE VIEW expected_{split} AS SELECT case_id FROM base WHERE {predicates[split]}')
    require(check_population(con,'expected_'+split,'input_'+split))
    con.execute(f'CREATE TABLE cohort_{split} AS SELECT s.case_id,s.date_decision,s.target, '
        f'COALESCE(c.record_count,0) record_count FROM input_{split} s LEFT JOIN previous_counts c USING(case_id)')
    require(check_keys(con,'cohort_'+split)); require(check_population(con,'input_'+split,'cohort_'+split))
    bad=con.execute(f'SELECT COUNT(*) FROM cohort_{split} s JOIN base b USING(case_id) '
        f'JOIN input_{split} i USING(case_id) WHERE s.date_decision IS DISTINCT FROM b.date_decision '
        'OR s.target IS NULL OR s.target NOT IN (0,1) '
        'OR s.record_count IS DISTINCT FROM COALESCE(i.prev_application_count,0)').fetchone()[0]
    if bad:
        raise ValueError('Target/date/raw history count inconsistency: '+split)
    n=con.execute(f'SELECT COUNT(*) FROM cohort_{split}').fetchone()[0]
    if n!=run['splits'][split]['rows']:
        raise ValueError('Split population size mismatch')
    return con.execute(f'SELECT * FROM cohort_{split} ORDER BY case_id').df()


def fit_numeric(con,relation,fields):
    """Fit finite-value median/mean/std from TRAIN only; retain missing flags."""
    stats={}
    for field in fields:
        q=qi(field)
        median,mean,std=con.execute(f'SELECT median({q}),avg({q}),stddev_pop({q}) '
            f'FROM {relation} WHERE {q} IS NOT NULL AND isfinite({q})').fetchone()
        # Imputed mean and standard deviation must include missing observations.
        median=0.0 if median is None else float(median)
        imputed=f'CASE WHEN {q} IS NOT NULL AND isfinite({q}) THEN {q} ELSE {median!r} END'
        mean,std=con.execute(f'SELECT avg({imputed}),stddev_pop({imputed}) FROM {relation}').fetchone()
        stats[field]=dict(median=median,mean=float(mean or 0),scale=float(std) if std and std>0 else 1.0)
    return stats


def fit_preprocessing(con):
    con.execute('CREATE VIEW train_records AS SELECT r.* EXCLUDE(case_id,num_group1) '
                'FROM previous_raw r JOIN cohort_train c USING(case_id)')
    vocabulary={}
    for field in CATEGORICAL+BOOLEAN:
        q=qi(field)
        vocabulary[field]=[r[0] for r in con.execute(f'SELECT DISTINCT CAST({q} AS VARCHAR) AS category_value '
            f'FROM train_records WHERE {q} IS NOT NULL ORDER BY category_value').fetchall()]
    return dict(fit_scope='TRAIN_ONLY',raw_numeric=fit_numeric(con,'train_records',NUMERIC),
        aggregate_numeric=fit_numeric(con,'input_train',AGGREGATES),vocabulary=vocabulary,
        category_missing_code=0,category_unseen_code=1,category_value_offset=2,
        numeric_policy='Finite values; TRAIN median imputation, TRAIN standardization, missing indicator',
        categories='Literal TRAIN vocabulary, original masked codes retained; explicit missing/unseen',
        record_dates_used=False,record_filtering=False)


def _numeric_columns(arrays,fields,statistics):
    columns=[]
    for field in fields:
        original=arrays.pop(field)
        values=np.asarray(original.astype(np.float64).filled(np.nan) if np.ma.isMaskedArray(original) else original,dtype=np.float64)
        missing=~np.isfinite(values)
        stat=statistics[field]
        values[missing]=stat['median']
        scaled=((values-stat['mean'])/stat['scale']).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError('Float32 overflow in experiment preprocessing')
        columns.extend([scaled,missing.astype(np.float32)])
    return np.stack(columns,axis=1)


def load_arrays(con,split,meta,preprocessing):
    expressions=[qi(p) for p in NUMERIC]
    for field in CATEGORICAL+BOOLEAN:
        q=qi(field)
        cases=' '.join(f'WHEN CAST(r.{q} AS VARCHAR)={qs(value)} THEN {i+2}'
            for i,value in enumerate(preprocessing['vocabulary'][field]))
        expressions.append(f'CAST(CASE WHEN r.{q} IS NULL THEN 0 {cases} ELSE 1 END AS INTEGER) AS {q}')
    # Technical storage sorting is not fed to the model; pooling is unordered.
    arrays=con.execute(f'SELECT {",".join(expressions)} FROM previous_raw r '
        f'JOIN cohort_{split} c USING(case_id) ORDER BY r.case_id,r.num_group1').fetchnumpy()
    numeric=_numeric_columns(arrays,NUMERIC,preprocessing['raw_numeric'])
    categorical=np.stack([arrays.pop(p) for p in CATEGORICAL+BOOLEAN],axis=1).astype(np.int32)
    counts=meta.record_count.to_numpy(dtype=np.int64)
    offsets=np.r_[0,np.cumsum(counts)]
    if offsets[-1]!=len(numeric):
        raise ValueError('Packed sets do not conserve all raw records')
    agg=con.execute(f'SELECT {",".join(map(qi,AGGREGATES))} FROM input_{split} ORDER BY case_id').fetchnumpy()
    aggregate=_numeric_columns(agg,AGGREGATES,preprocessing['aggregate_numeric'])
    return dict(numeric=numeric,categorical=categorical,counts=counts,offsets=offsets,
                aggregate=aggregate,y=meta.target.to_numpy(dtype=np.float32),meta=meta)


def packed_batch(data,indices):
    """Pad full sets to batch maximum, never select/truncate historical records."""
    count=data['counts'][indices]
    length=max(1,int(count.max(initial=0)))
    mask=np.arange(length)[None,:]<count[:,None]
    numeric=np.zeros((len(indices),length,len(NUMERIC)*2),dtype=np.float32)
    categorical=np.zeros((len(indices),length,len(CATEGORICAL+BOOLEAN)),dtype=np.int64)
    if mask.any():
        positions=data['offsets'][indices,None]+np.arange(length)[None,:]
        numeric[mask]=data['numeric'][positions[mask]]
        categorical[mask]=data['categorical'][positions[mask]]
    return numeric,categorical,mask,count.astype(np.float32)


def validate_control_values(con,split):
    """Verify existing C values against exactly the shared raw field scope."""
    expr=['COUNT(*) AS prev_application_count']
    for raw,features in MAPPING.items():
        if raw=='case_id':
            continue
        q=qi(raw)
        for name in features:
            if name.endswith('_mean'): value=f'AVG({q})'
            elif name.endswith('_min'): value=f'MIN({q})'
            elif name.endswith('_max'): value=f'MAX({q})'
            elif name.endswith('_nunique'):
                # NB06 joins category counts only for non-NULL categories;
                # all-missing history yields NULL, not zero distinct values.
                value=f'CASE WHEN COUNT({q})>0 THEN COUNT(DISTINCT {q}) END'
            elif name.endswith(('_non_null_count','_observed_count')): value=f'COUNT({q})'
            elif name.endswith('_missing_ratio'): value=f'1.0-COUNT({q})*1.0/COUNT(*)'
            elif name.endswith('_true_share'): value=f'AVG(CAST({q} AS INTEGER))'
            else: raise ValueError('Unknown aggregate mapping: '+name)
            expr.append(value+' AS '+qi(name))
    con.execute(f'CREATE OR REPLACE TABLE recomputed AS SELECT r.case_id,{",".join(expr)} '
        f'FROM previous_raw r JOIN cohort_{split} c USING(case_id) GROUP BY r.case_id')
    conditions=[]
    for name in AGGREGATES:
        q=qi(name)
        conditions.append(f'((i.{q} IS NULL)<>(r.{q} IS NULL) OR '
            f'ABS(i.{q}-r.{q})>1e-10+1e-10*ABS(r.{q}))')
    bad=con.execute(f'SELECT COUNT(*) FROM input_{split} i LEFT JOIN recomputed r USING(case_id) WHERE '+
                    ' OR '.join(conditions)).fetchone()[0]
    if bad:
        raise ValueError('Existing aggregate values do not match shared raw fields: '+str(bad))
    return dict(split=split,features=24,per_case_all_feature_values='PASS',
                float_comparison='abs_error<=1e-10+1e-10*abs(reference); NULL pattern exact',records_filtered=0)
