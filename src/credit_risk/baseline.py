"""Offline V2 baseline helpers. No history features, resampling, or model search."""
from datetime import datetime, timezone
import gc
from importlib.metadata import version
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import sys
import uuid
import warnings

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.artifacts import check_schema, sha256, write_json
from credit_risk.contracts import METADATA, qi, qs, schema
from credit_risk.quality.keys import check_keys, check_population
from credit_risk.quality.profiles import profile_missingness
from credit_risk.quality.results import require, result
from credit_risk.common.storage import get_resolver, external_path

SEED = 42
MODEL_NAMES = ('naive', 'logistic_regression', 'lightgbm')
NUMERIC_TYPES = {'TINYINT','SMALLINT','INTEGER','BIGINT','HUGEINT','UTINYINT','USMALLINT',
                 'UINTEGER','UBIGINT','UHUGEINT','FLOAT','REAL','DOUBLE'}
RULES = {
    'threshold': 'Max F1 on VALIDATION; ties choose highest threshold. Diagnostic, not a lending policy.',
    'model_selection': 'VALIDATION only: AP shortlist within 0.002; AUC within 0.002; monthly AUC worst-gap within 0.01; ECE within 0.005; prefer simpler LR on remaining ties.',
    'shift': {'stable_max_auc_drop': 0.01, 'stable_max_relative_ap_drop': 0.10, 'stable_max_brier_increase': 0.002,
              'moderate_max_auc_drop': 0.03, 'moderate_max_relative_ap_drop': 0.25, 'moderate_max_brier_increase': 0.005},
    'calibration': 'GOOD: ECE and absolute mean bias <=0.005; MODERATE: both <=0.015; otherwise POOR; 20 fixed equal-width bins.',
    'interpretation': 'Heuristic reporting thresholds fixed before TEST; not significance tests or regulatory calibration criteria. AP changes with prevalence.',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def discover_v2(root, *, run_id=None, runs_root=None):
    """Read an explicitly pinned run; runs_root is an explicit fixture override."""
    resolver = get_resolver()
    run_id = run_id or resolver._config['champion']['run_id']
    if Path(run_id).name != run_id or run_id in ('.', '..'):
        raise ValueError('Invalid pinned run ID')
    if runs_root is None and run_id != resolver._config['champion']['run_id']:
        from credit_risk.common.publication import read_publication
        read_publication('v2', run_id, resolver)
    directory = (Path(runs_root) / run_id if runs_root is not None else
                 external_path('data/processed/runs/' + run_id, must_exist=True))
    manifest = read_json(directory/'run_manifest.json')
    if manifest.get('run_id') != run_id:
        raise ValueError('Pinned V2 run identity mismatch')
    if manifest.get('status') != 'SUCCESS':
        raise ValueError('Pinned V2 run is not successful')
    if manifest.get('quality_status') != 'PASS':
        raise ValueError('Latest SUCCESS has no PASS quality status')
    for entry in manifest['artifacts'].values():
        relative = Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('V2 artifact path escapes run')
        path = (directory/relative).resolve() if runs_root is not None or relative.suffix != '.parquet' else external_path('data/processed/runs/' + run_id + '/' + relative.as_posix(), must_exist=True)
        boundary = Path(runs_root).resolve() if runs_root is not None else resolver.data_root
        if not path.is_relative_to(boundary):
            raise ValueError('V2 artifact escaped storage boundary')
        if sha256(path) != entry['sha256']:
            raise ValueError('V2 artifact path/fingerprint invalid: '+str(path))
    quality = read_json(directory/'quality_report.json')
    if quality['status'] != 'PASS' or any(c['status']=='FAIL' for c in quality['checks']):
        raise ValueError('V2 quality report failed')
    return directory, manifest


def start_run(root):
    root = Path(root).resolve()
    input_dir, input_manifest = discover_v2(root)
    selection = read_json(input_dir/'selection_manifest.json')
    predictors = selection['selected_predictors']
    if not predictors or len(predictors) != len(set(predictors)) or set(predictors)&METADATA:
        raise ValueError('Invalid locked predictor list')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:10]
    output = external_path('data/processed/model_runs/' + run_id)
    output.mkdir(parents=True, exist_ok=False)
    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'")
    con.execute('SET threads=2')
    paths = {n: get_resolver().get_champion_v2_split(n) for n in ('train','validation','test')}
    for name, path in paths.items():
        con.read_parquet(str(path)).create_view('input_'+name)
    source_hashes = {str(p):sha256(p) for p in
                     [*paths.values(), *input_dir.glob('*.json')]}
    protected = {str(external_path(p, must_exist=True) if p.replace('\\', '/').startswith('data/') else root/p): h
                 for p,h in read_json(root/'docs/baseline_v2_before.json')['protected_sha256'].items()}
    try:
        commit = subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True,check=True).stdout.strip()
        git_dirty = bool(subprocess.run(['git','status','--porcelain'],cwd=root,capture_output=True,text=True,check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, git_dirty = None, None
    manifest = {'run_id':run_id,'status':'IN_PROGRESS','input_v2_run_id':input_manifest['run_id'],
        'random_seed':SEED,'predictor_count':len(predictors),'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'git_commit':commit,'git_dirty':git_dirty,'python':sys.version,
        'packages':{name:version(name) for name in ('duckdb','numpy','pandas','scikit-learn','lightgbm','scipy')},
        'source_sha256':source_hashes,'source_code_sha256':sha256(root/'src/credit_risk/baseline.py'),
        'rules':RULES,'temporal_capabilities':'UNCHANGED','temporal_features_created':False,
        'raw_history_used':False,'test_evaluation_calls':0}
    write_json(output/'model_run_manifest.json',manifest)
    return {'root':root,'input_dir':input_dir,'input_manifest':input_manifest,'selection':selection,
        'predictors':predictors,'run_dir':output,'con':con,'manifest':manifest,'protected':protected,
        'capabilities':read_json(input_dir/'temporal_capability_matrix.json'),
        'checks':[],'scores':{},'models':{},'thresholds':{},'training_warnings':[],'locked':False,'test_evaluated':False}


def pre_model_quality(ctx):
    con, predictors, checks = ctx['con'], ctx['predictors'], ctx['checks']
    expected = [tuple(item) for item in ctx['input_manifest']['splits']['train']['schema']]
    metadata = [n for n,_ in expected if n not in predictors]
    if set(n for n,_ in expected) != set(metadata)|set(predictors) or set(predictors)&METADATA:
        raise ValueError('Schema role mismatch')
    profiles, split_stats = [], []
    for name in ('train','validation','test'):
        rel = 'input_'+name
        checks += [require(check_keys(con,rel)), require(check_schema(con,rel,expected))]
        fields = con.execute('SELECT name,num_children FROM parquet_schema(?) ORDER BY column_id',
                             [str(ctx['input_dir']/ctx['input_manifest']['artifacts'][name]['path'])]).fetchall()[1:]
        physical_ok = len(fields)==len({n.lower() for n,_ in fields}) and all(c in (None,0) for _,c in fields)
        checks.append(require(result('physical_schema',rel,fields,'flat unique columns',int(not physical_ok),'No auto-renamed physical columns')))
        rows, invalid, classes, low, high = con.execute(f'SELECT COUNT(*), '
            'COUNT(*) FILTER (WHERE target IS NULL OR target NOT IN (0,1)), COUNT(DISTINCT target), '
            f'MIN(TRY_CAST(date_decision AS DATE)),MAX(TRY_CAST(date_decision AS DATE)) FROM {qi(rel)}').fetchone()
        expected_rows = ctx['input_manifest']['splits'][name]['rows']
        checks += [require(result('row_count',rel,rows,expected_rows,abs(rows-expected_rows),'V2 manifest row count')),
                   require(result('target',rel,{'invalid':invalid,'classes':classes},'binary target with both classes',
                                  invalid+int(classes!=2),'No null/invalid outcomes'))]
        invalid_dates = con.execute(f'SELECT COUNT(*) FROM {qi(rel)} WHERE TRY_CAST(date_decision AS DATE) IS NULL').fetchone()[0]
        checks.append(require(result('decision_dates',rel,invalid_dates,0,invalid_dates,'Parseable decision dates')))
        split_stats.append({'split':name,'rows':rows,'positive_rate':con.execute(f'SELECT AVG(target) FROM {qi(rel)}').fetchone()[0],
                            'start':str(low),'end':str(high)})
        for feature in predictors:
            profile = require(profile_missingness(con,rel,feature))
            checks.append(profile)
            profiles.append({'split':name,'feature':feature,'dtype':dict(expected)[feature],
                             **profile.observed,'missing_rate':(profile.observed['sql_null']+profile.observed['nan'])/rows})
    for left,right in combinations(('train','validation','test'),2):
        overlap = con.execute(f'SELECT COUNT(*) FROM input_{left} JOIN input_{right} USING(case_id)').fetchone()[0]
        checks.append(require(result('split_overlap',left+'/'+right,overlap,0,overlap,'No case overlap')))
    ordered = split_stats[0]['end']<split_stats[1]['start'] and split_stats[1]['end']<split_stats[2]['start']
    checks.append(require(result('temporal_ordering','splits',split_stats,'TRAIN < VALIDATION < TEST',int(not ordered),'Time ordering')))
    types = dict(expected)
    categorical = [p for p in predictors if types[p]=='VARCHAR']
    boolean = [p for p in predictors if types[p]=='BOOLEAN']
    numeric = [p for p in predictors if types[p] in NUMERIC_TYPES or types[p].startswith('DECIMAL')]
    unknown = set(predictors)-set(categorical)-set(boolean)-set(numeric)
    if unknown:
        raise ValueError('Unexpected predictor dtype: '+str(unknown))
    ctx.update(types=types,metadata=metadata,categorical=categorical,boolean=boolean,numeric=numeric,
               profiles=pd.DataFrame(profiles),split_stats=pd.DataFrame(split_stats))
    write_json(ctx['run_dir']/'pre_model_quality_report.json',{'status':'PASS','checks':[c.to_dict() for c in checks]})
    return ctx['split_stats']


def train_vocabularies(con, train, categorical):
    return {p:[r[0] for r in con.execute(f'SELECT DISTINCT {qi(p)} FROM {qi(train)} '
        f'WHERE {qi(p)} IS NOT NULL ORDER BY {qi(p)}').fetchall()] for p in categorical}


def load_matrix(con, split, predictors, vocabulary):
    """Explicit TRAIN vocabulary: missing=-1, unseen=-2; never fit on holdouts."""
    expressions = []
    for p in predictors:
        q = qi(p)
        if p in vocabulary:
            when = ' '.join(f'WHEN {q}={qs(v)} THEN {i}' for i,v in enumerate(vocabulary[p]))
            expressions.append(f'CAST(CASE WHEN {q} IS NULL THEN -1 {when} ELSE -2 END AS FLOAT) AS {q}')
        else:
            expressions.append(f'CAST({q} AS FLOAT) AS {q}')
    arrays = con.execute(f'SELECT {", ".join(expressions)} FROM input_{split} ORDER BY case_id').fetchnumpy()
    matrix = np.empty((len(next(iter(arrays.values()))),len(predictors)),dtype=np.float32)
    for index,p in enumerate(predictors):
        values = arrays.pop(p)
        matrix[:,index] = values.filled(np.nan) if np.ma.isMaskedArray(values) else values
    if np.isinf(matrix).any():
        raise ValueError('Float32 conversion overflow/infinity: cannot continue')
    meta = con.execute(f'SELECT case_id,date_decision,target FROM input_{split} ORDER BY case_id').df()
    return matrix, meta


def build_preprocessor(predictors,categorical):
    numeric_indices = [i for i,p in enumerate(predictors) if p not in categorical]
    cat_indices = [i for i,p in enumerate(predictors) if p in categorical]
    return ColumnTransformer([
        ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
                             ('scaler',StandardScaler())]),numeric_indices),
        ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=True,dtype=np.float32),cat_indices)],
        sparse_threshold=1.0),numeric_indices,cat_indices


def fit_preprocessing(ctx):
    ctx['vocabulary'] = train_vocabularies(ctx['con'],'input_train',ctx['categorical'])
    x,meta = load_matrix(ctx['con'],'train',ctx['predictors'],ctx['vocabulary'])
    prep,num_idx,cat_idx = build_preprocessor(ctx['predictors'],ctx['categorical'])
    transformed = prep.fit_transform(x)
    if not np.isfinite(transformed.data if hasattr(transformed,'tocsr') else transformed).all():
        raise ValueError('Preprocessing produced nonfinite values')
    ctx.update(x_train=x,meta_train=meta,y_train=meta.target.to_numpy(dtype=np.int8),preprocessor=prep,
               lr_train=transformed,num_indices=num_idx,cat_indices=cat_idx)
    imputer = prep.named_transformers_['numeric'].named_steps['imputer']
    scaler = prep.named_transformers_['numeric'].named_steps['scaler']
    numeric = [ctx['predictors'][i] for i in num_idx]
    ctx['preprocessing_manifest'] = {'fit_scope':'TRAIN_ONLY','predictors':ctx['predictors'],
        'numeric_features':ctx['numeric'],'boolean_features':ctx['boolean'],'categorical_features':ctx['categorical'],
        'numeric_imputation':'TRAIN median for LR only; LightGBM native NaN handling',
        'numeric_cast':'float32 for bounded memory; infinity/overflow gate before use',
        'medians':dict(zip(numeric,imputer.statistics_.tolist())),
        'scaler_mean':dict(zip(numeric,scaler.mean_.tolist())), 'scaler_scale':dict(zip(numeric,scaler.scale_.tolist())),
        'categorical_vocabulary':ctx['vocabulary'],'missing_code':-1,'unseen_code':-2,
        'lr_encoding':'TRAIN-fitted OneHotEncoder(handle_unknown=ignore); missing code is an explicit category when present on TRAIN',
        'lightgbm_encoding':'TRAIN vocabulary codes as native categorical features; negative codes treated as missing',
        'scaling':'LR numeric/boolean only; no tree scaling','resampling':False,'class_weight':None,
        'imbalance_rationale':'Unweighted likelihood preserves a probability baseline; evaluate AP/top-k and choose diagnostic threshold on VALIDATION.',
        'lr_transformed_columns':transformed.shape[1]}
    write_json(ctx['run_dir']/'preprocessing_manifest.json',ctx['preprocessing_manifest'])
    ctx['x_validation'],ctx['meta_validation'] = load_matrix(ctx['con'],'validation',ctx['predictors'],ctx['vocabulary'])
    ctx['y_validation'] = ctx['meta_validation'].target.to_numpy(dtype=np.int8)
    return pd.DataFrame({'feature':numeric,'train_median':imputer.statistics_,'train_scale':scaler.scale_})


def probability_metrics(y,score):
    y,score = np.asarray(y),np.asarray(score)
    if len(y)!=len(score) or not len(y) or not np.isfinite(score).all() or ((score<0)|(score>1)).any():
        raise ValueError('Invalid prediction array')
    positives = int(y.sum())
    return {'rows':len(y),'positive_rate':float(y.mean()),
        'ROC_AUC':float(roc_auc_score(y,score)) if len(np.unique(y))==2 else None,
        'PR_AUC':float(average_precision_score(y,score)) if positives else None,
        'LOG_LOSS':float(log_loss(y,score,labels=[0,1])),
        'BRIER':float(brier_score_loss(y,score)), 'mean_prediction':float(score.mean())}


def train_naive(ctx):
    ctx['naive_probability'] = float(ctx['y_train'].mean())
    ctx['scores']['naive'] = {n:np.full(len(ctx['y_'+n]),ctx['naive_probability']) for n in ('train','validation')}
    return probability_metrics(ctx['y_validation'],ctx['scores']['naive']['validation'])


def train_logistic(ctx):
    model = LogisticRegression(C=1.0,solver='lbfgs',max_iter=300,tol=1e-4,class_weight=None,random_state=SEED)
    # Thread counts are set before kernel imports; avoid Windows Unicode DLL enumeration.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(ctx['lr_train'],ctx['y_train'])
        train_scores = model.predict_proba(ctx['lr_train'])[:,1]
        validation_scores = model.predict_proba(ctx['preprocessor'].transform(ctx['x_validation']))[:,1]
    ctx['training_warnings'] += [str(w.message) for w in caught]
    ctx['models']['logistic_regression'] = model
    ctx['scores']['logistic_regression'] = {'train':train_scores,'validation':validation_scores}
    names = [ctx['predictors'][i] for i in ctx['num_indices']]
    encoder = ctx['preprocessor'].named_transformers_['categorical']
    for p,categories in zip(ctx['categorical'],encoder.categories_):
        for code in categories:
            code = int(code)
            value = '<MISSING>' if code==-1 else '<UNSEEN>' if code==-2 else ctx['vocabulary'][p][code]
            names.append(p+'='+value)
    if len(names)!=len(model.coef_[0]):
        raise ValueError('Unreliable logistic coefficient feature mapping')
    ctx['coefficients'] = pd.DataFrame({'transformed_feature':names,'coefficient':model.coef_[0]})
    del ctx['lr_train']
    gc.collect()
    return probability_metrics(ctx['y_validation'],validation_scores)


def train_strong(ctx):
    params = dict(n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=200,
                  random_state=SEED,n_jobs=2,deterministic=True,force_col_wise=True,verbosity=-1,class_weight=None)
    model = lgb.LGBMClassifier(**params)
    model.fit(ctx['x_train'],ctx['y_train'],feature_name=ctx['predictors'],categorical_feature=ctx['cat_indices'],
              eval_set=[(ctx['x_validation'],ctx['y_validation'])],eval_metric='average_precision',
              callbacks=[lgb.early_stopping(30,first_metric_only=True,verbose=False)])
    ctx['models']['lightgbm'] = model
    ctx['scores']['lightgbm'] = {n:model.predict_proba(ctx['x_'+n])[:,1] for n in ('train','validation')}
    ctx['model_config'] = {'seed':SEED,'naive':'constant TRAIN prevalence',
        'logistic':ctx['models']['logistic_regression'].get_params(), 'lightgbm':params,
        'best_iteration':int(model.best_iteration_),'early_stopping':'VALIDATION average_precision only; patience=30',
        'evaluation_metric_order':list(model.evals_result_['valid_0']),
        'early_stopping_note':'binary_logloss also reported; no search or TEST monitoring','rules':RULES}
    write_json(ctx['run_dir']/'model_config.json',ctx['model_config'])
    del ctx['x_train']
    gc.collect()
    return probability_metrics(ctx['y_validation'],ctx['scores']['lightgbm']['validation'])


def choose_threshold(y,score):
    precision,recall,thresholds = precision_recall_curve(y,score)
    f1 = np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],
                   out=np.zeros_like(thresholds),where=(precision[:-1]+recall[:-1])!=0)
    maximum = f1.max()
    index = np.flatnonzero(np.isclose(f1,maximum,rtol=0,atol=1e-12))[-1]
    return float(thresholds[index])


def calibration_table(y,score,bins=20):
    bucket = np.minimum((np.asarray(score)*bins).astype(int),bins-1)
    frame = pd.DataFrame({'bin':bucket,'y':y,'score':score})
    table = frame.groupby('bin',sort=True).agg(rows=('y','size'),actual_positive_rate=('y','mean'),mean_prediction=('score','mean')).reset_index()
    table['lower'],table['upper'] = table['bin']/bins,(table['bin']+1)/bins
    table['absolute_gap'] = (table.actual_positive_rate-table.mean_prediction).abs()
    return table


def calibration_audit(y,score):
    table = calibration_table(y,score)
    ece = float((table.rows*table.absolute_gap).sum()/len(y))
    bias = float(np.mean(score)-np.mean(y))
    worst = max(ece,abs(bias))
    label = 'GOOD' if worst<=0.005 else 'MODERATE' if worst<=0.015 else 'POOR'
    return {'ECE':ece,'mean_bias':bias,'label':label,'mean_prediction':float(np.mean(score)),
            'positive_rate':float(np.mean(y)),'BRIER':float(brier_score_loss(y,score))}


def temporal_table(model,split,meta,score):
    periods = pd.to_datetime(meta.date_decision).dt.to_period('M').astype(str)
    rows = []
    for month in sorted(periods.unique()):
        mask = (periods==month).to_numpy()
        metrics = probability_metrics(meta.target.to_numpy()[mask],np.asarray(score)[mask])
        metrics.update(model=model,split=split,month=month,
                       sufficient_bucket=metrics['rows']>=1000 and int(meta.target.to_numpy()[mask].sum())>=50)
        rows.append(metrics)
    return pd.DataFrame(rows)


def select_preferred(validation,monthly,calibration):
    candidates = validation[validation.model!='naive'].copy()
    candidates = candidates[candidates.PR_AUC>=candidates.PR_AUC.max()-0.002]
    candidates = candidates[candidates.ROC_AUC>=candidates.ROC_AUC.max()-0.002]
    gaps = {}
    for row in candidates.itertuples():
        buckets = monthly[(monthly.model==row.model)&monthly.sufficient_bucket]
        gaps[row.model] = max(0,float(row.ROC_AUC-buckets.ROC_AUC.min())) if len(buckets) else float('inf')
    best_gap = min(gaps.values())
    candidates = candidates[candidates.model.map(gaps)<=best_gap+0.01]
    candidates['ECE'] = candidates.model.map({name:values['ECE'] for name,values in calibration.items()})
    candidates = candidates[candidates.ECE<=candidates.ECE.min()+0.005]
    return sorted(candidates.model,key=lambda n:(n!='logistic_regression',n))[0]


def lock_models(ctx):
    rows,monthly,calibration = [],[],{}
    for model in MODEL_NAMES:
        score = ctx['scores'][model]['validation']
        ctx['thresholds'][model] = choose_threshold(ctx['y_validation'],score)
        rows.append({'model':model,'split':'validation',**probability_metrics(ctx['y_validation'],score)})
        monthly.append(temporal_table(model,'validation',ctx['meta_validation'],score))
        calibration[model] = calibration_audit(ctx['y_validation'],score)
    comparison = pd.DataFrame(rows)
    ctx['preferred'] = select_preferred(comparison,pd.concat(monthly,ignore_index=True),calibration)
    ctx['locked'] = True
    ctx['lock'] = {'preferred_baseline':ctx['preferred'],'thresholds':ctx['thresholds'],
        'selected_using':'VALIDATION_ONLY','locked_at_utc':datetime.now(timezone.utc).isoformat(),
        'test_evaluated':False,'model_parameters':ctx['model_config'],'rules':RULES}
    write_json(ctx['run_dir']/'model_lock.json',ctx['lock'])
    ctx['lock_sha256'] = sha256(ctx['run_dir']/'model_lock.json')
    return comparison


def evaluate_test_once(ctx):
    if not ctx['locked'] or ctx['test_evaluated']:
        raise ValueError('Models must be locked; TEST can only be predicted once per run')
    if sha256(ctx['run_dir']/'model_lock.json')!=ctx['lock_sha256']:
        raise ValueError('Model lock changed before TEST')
    x,meta = load_matrix(ctx['con'],'test',ctx['predictors'],ctx['vocabulary'])
    ctx.update(meta_test=meta,y_test=meta.target.to_numpy(dtype=np.int8))
    ctx['scores']['naive']['test'] = np.full(len(meta),ctx['naive_probability'])
    ctx['scores']['logistic_regression']['test'] = ctx['models']['logistic_regression'].predict_proba(ctx['preprocessor'].transform(x))[:,1]
    ctx['scores']['lightgbm']['test'] = ctx['models']['lightgbm'].predict_proba(x)[:,1]
    ctx['test_evaluated'] = True
    ctx['manifest']['test_evaluation_calls'] = 1
    del x
    gc.collect()
    rows = [{'model':m,'split':s,**probability_metrics(ctx['y_'+s],ctx['scores'][m][s])}
            for m in MODEL_NAMES for s in ('train','validation','test')]
    ctx['metrics'] = pd.DataFrame(rows)
    return ctx['metrics']


def ranking_metrics(y,score,ids,fractions=(0.01,0.05,0.10)):
    order = np.lexsort((np.asarray(ids),-np.asarray(score)))
    positive_count = int(np.sum(y))
    rows = []
    for fraction in fractions:
        k = max(1,math.ceil(len(y)*fraction))
        hits = int(np.asarray(y)[order[:k]].sum())
        rows.append({'top_fraction':fraction,'review_cases':k,'precision_at_top':hits/k,
                     'recall_at_top':hits/positive_count if positive_count else None})
    return rows


def classification_and_ranking(ctx):
    classification,ranking = [],[]
    for model in MODEL_NAMES:
        for split in ('validation','test'):
            y,score = ctx['y_'+split],ctx['scores'][model][split]
            threshold = ctx['thresholds'][model]
            labels = score>=threshold
            tn,fp,fn,tp = confusion_matrix(y,labels,labels=[0,1]).ravel()
            classification.append({'model':model,'split':split,'threshold':threshold,
                'precision':precision_score(y,labels,zero_division=0),'recall':recall_score(y,labels,zero_division=0),
                'F1':f1_score(y,labels,zero_division=0),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)})
            ranking += [{'model':model,'split':split,**r} for r in ranking_metrics(y,score,ctx['meta_'+split].case_id)]
    ctx['classification'],ctx['ranking'] = pd.DataFrame(classification),pd.DataFrame(ranking)
    return ctx['classification'],ctx['ranking']


def evaluate_calibration(ctx):
    tables,audits = [],[]
    for model in MODEL_NAMES:
        for split in ('validation','test'):
            y,score = ctx['y_'+split],ctx['scores'][model][split]
            tables.append(calibration_table(y,score).assign(model=model,split=split))
            audits.append({'model':model,'split':split,**calibration_audit(y,score)})
    ctx['calibration_bins'],ctx['calibration_summary'] = pd.concat(tables,ignore_index=True),pd.DataFrame(audits)
    return ctx['calibration_summary'],ctx['calibration_bins']


def evaluate_temporal(ctx):
    ctx['temporal_performance'] = pd.concat([temporal_table(m,s,ctx['meta_'+s],ctx['scores'][m][s])
        for m in MODEL_NAMES for s in ('validation','test')],ignore_index=True)
    return ctx['temporal_performance']


def feature_importance(ctx):
    booster = ctx['models']['lightgbm'].booster_
    frame = pd.DataFrame({'feature':ctx['predictors'],'gain':booster.feature_importance('gain'),
                          'split_importance':booster.feature_importance('split')})
    lineage = {r['feature_name']:r for r in ctx['selection']['selected_lineage']}
    for field in ('source_name','source_table','source_column','aggregation','description','production_pit_status','source_pit_status'):
        frame[field] = frame.feature.map(lambda p:lineage.get(p,{}).get(field) or 'UNKNOWN')
    ctx['importance'] = frame.sort_values('gain',ascending=False).reset_index(drop=True)
    return ctx['importance'].head(30)


def shift_label(auc_delta,ap_relative_delta,brier_delta):
    r = RULES['shift']
    drops = (max(0,-auc_delta),max(0,-ap_relative_delta),max(0,brier_delta))
    if all(v<=limit for v,limit in zip(drops,(r['stable_max_auc_drop'],r['stable_max_relative_ap_drop'],r['stable_max_brier_increase']))):
        return 'STABLE'
    if all(v<=limit for v,limit in zip(drops,(r['moderate_max_auc_drop'],r['moderate_max_relative_ap_drop'],r['moderate_max_brier_increase']))):
        return 'MODERATE_DEGRADATION'
    return 'STRONG_DEGRADATION'


def generalization(ctx):
    rows = []
    for model in MODEL_NAMES:
        frame = ctx['metrics'][ctx['metrics'].model==model].set_index('split')
        for left,right in (('train','validation'),('validation','test')):
            a,b = frame.loc[left],frame.loc[right]
            auc_delta,ap_delta,brier_delta = b.ROC_AUC-a.ROC_AUC,b.PR_AUC-a.PR_AUC,b.BRIER-a.BRIER
            relative = ap_delta/a.PR_AUC if a.PR_AUC else 0
            rows.append({'model':model,'comparison':left+' -> '+right,'ROC_AUC_delta':auc_delta,
                         'PR_AUC_delta':ap_delta,'PR_AUC_relative_delta':relative,'BRIER_delta':brier_delta,
                         'label':shift_label(auc_delta,relative,brier_delta)})
    ctx['generalization'] = pd.DataFrame(rows)
    return ctx['generalization']


def save_frame(ctx,name,frame):
    con,path = ctx['con'],ctx['run_dir']/(name+'.parquet')
    if path.exists():
        raise FileExistsError(path)
    input_rel,loaded = 'artifact_'+name,'readback_'+name
    con.register(input_rel,frame)
    con.execute(f'COPY {qi(input_rel)} TO {qs(path.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)')
    con.read_parquet(str(path)).create_view(loaded)
    require(check_schema(con,loaded,schema(con,input_rel)))
    mismatches = con.execute(f'SELECT COUNT(*) FROM ((SELECT * FROM {qi(input_rel)} EXCEPT ALL SELECT * FROM {qi(loaded)}) '
        f'UNION ALL (SELECT * FROM {qi(loaded)} EXCEPT ALL SELECT * FROM {qi(input_rel)}))').fetchone()[0]
    require(result('artifact_values',name,mismatches,0,mismatches,'All rows/schema/values preserved'))
    con.unregister(input_rel)
    return {'path':path.name,'rows':len(frame),'sha256':sha256(path)}


def finalize(ctx):
    if not ctx['test_evaluated']:
        raise ValueError('TEST evaluation incomplete')
    if sha256(ctx['run_dir']/'model_lock.json') != ctx['lock_sha256']:
        raise ValueError('Model choice/threshold lock changed after TEST')
    artifacts = {}
    for name,frame in {'metrics_summary':ctx['metrics'],'temporal_performance':ctx['temporal_performance'],
        'feature_importance':ctx['importance'],'logistic_coefficients':ctx['coefficients'],
        'classification_metrics':ctx['classification'],'ranking_metrics':ctx['ranking'],
        'calibration_bins':ctx['calibration_bins'],'calibration_summary':ctx['calibration_summary'],
        'generalization':ctx['generalization'],'predictor_missingness':ctx['profiles']}.items():
        artifacts[name] = save_frame(ctx,name,frame)
    for split in ('validation','test'):
        meta = ctx['meta_'+split]
        frames = [pd.DataFrame({'model':model,'case_id':meta.case_id,'date_decision':meta.date_decision,
            'y_true':ctx['y_'+split],'y_score':ctx['scores'][model][split],
            'y_pred':(ctx['scores'][model][split]>=ctx['thresholds'][model]).astype(np.int8)}) for model in MODEL_NAMES]
        predictions = pd.concat(frames,ignore_index=True)
        for model,frame in zip(MODEL_NAMES,frames):
            rel = 'prediction_keys_'+split+'_'+model
            ctx['con'].register(rel,frame)
            require(check_keys(ctx['con'],rel))
            require(check_population(ctx['con'],'input_'+split,rel))
            ctx['con'].unregister(rel)
        artifacts['predictions_'+split] = save_frame(ctx,'predictions_'+split,predictions)
    changed = [p for p,h in {**ctx['protected'],**ctx['manifest']['source_sha256']}.items()
               if not (ctx['root']/p).is_file() or sha256(ctx['root']/p)!=h]
    require(result('protected_inputs','old notebooks/core code/V2/PIT',changed,[],len(changed),'All protected inputs unchanged'))
    preferred = ctx['preferred']
    metrics = ctx['metrics'].set_index(['model','split'])
    shift = ctx['generalization'][(ctx['generalization'].model==preferred)&
                                  (ctx['generalization'].comparison=='validation -> test')].iloc[0]
    calibration = ctx['calibration_summary'][(ctx['calibration_summary'].model==preferred)&
                                           (ctx['calibration_summary'].split=='test')].iloc[0]
    reference = metrics.loc[(preferred,'validation')]
    monthly = ctx['temporal_performance'][(ctx['temporal_performance'].model==preferred)&
                                          ctx['temporal_performance'].sufficient_bucket]
    monthly_labels = [shift_label(row.ROC_AUC-reference.ROC_AUC,
        (row.PR_AUC-reference.PR_AUC)/reference.PR_AUC, row.BRIER-reference.BRIER) for row in monthly.itertuples()]
    temporal_stability = ('STRONG SHIFT' if 'STRONG_DEGRADATION' in monthly_labels else
        'MODERATE SHIFT' if 'MODERATE_DEGRADATION' in monthly_labels else 'STABLE') if len(monthly) else 'INSUFFICIENT_BUCKETS'
    better = all(metrics.loc[(preferred,s),'PR_AUC']>metrics.loc[('naive',s),'PR_AUC'] and
                 metrics.loc[(preferred,s),'ROC_AUC']>0.5 for s in ('validation','test'))
    baseline_status = 'BASELINE ML READY WITH LIMITATIONS' if better else 'BASELINE ML NOT READY'
    summary = {'result':baseline_status,'preferred_baseline':preferred,'input_v2_run_id':ctx['input_manifest']['run_id'],
        'predictors':len(ctx['predictors']),'split_rows':dict(zip(ctx['split_stats'].split,ctx['split_stats'].rows.astype(int))),
        'naive_train_probability':ctx['naive_probability'],'metrics':ctx['metrics'].to_dict('records'),
        'validation_to_test':shift.to_dict(),'calibration_test':calibration.to_dict(),
        'temporal_stability':temporal_stability,
        'temporal_rule':'Worst sufficient monthly bucket versus aggregate VALIDATION, using fixed shift thresholds; partial months are split-specific.',
        'top_features':ctx['importance'].head(20)[['feature','gain','source_name']].to_dict('records'),
        'temporal_capabilities':{name:value['status'] for name,value in ctx['capabilities'].items()},
        'temporal_capabilities_changed':False,'training_warnings':ctx['training_warnings'],
        'limitations':['Dataset as-of decision is CONDITIONAL; production PIT and chronology remain BLOCKED.',
            'Global/precomputed source features retain existing source contracts; no independent value-level PIT certification.',
            'Calibration and shift labels are heuristic; AP is prevalence-sensitive; no causal drift claim.',
            'Validation used for early stopping/model/threshold selection; no unbiased validation estimate.',
            'Models not serialized: rerun notebook with recorded package versions/seed to reproduce.'],
        'next_recommended_branch':'OPTION A: SET-BASED HISTORY REPRESENTATION (recommendation only; requires source/value PIT review)',
        'models_serialized':False,'protected_inputs':'UNCHANGED'}
    write_json(ctx['run_dir']/'baseline_summary.json',summary)
    for path in ctx['run_dir'].glob('*.json'):
        if path.name!='model_run_manifest.json':
            read_json(path)
            artifacts[path.stem] = {'path':path.name,'sha256':sha256(path)}
    for path in ctx['run_dir'].glob('*.png'):
        artifacts[path.stem] = {'path':path.name,'sha256':sha256(path)}
    ctx['manifest'].update(status='SUCCESS',completed_at_utc=datetime.now(timezone.utc).isoformat(),
        split_rows=summary['split_rows'],preferred_baseline=preferred,thresholds=ctx['thresholds'],
        baseline_status=baseline_status,artifacts=artifacts,protected_inputs='UNCHANGED',
        model_lock_sha256=ctx['lock_sha256'],models_serialized=False,training_warnings=ctx['training_warnings'])
    write_json(ctx['run_dir']/'model_run_manifest.json',ctx['manifest'])
    ctx['summary'] = summary
    return summary


def mark_failed(ctx,error):
    if ctx.get('manifest',{}).get('status') != 'SUCCESS':
        ctx['manifest'].update(status='FAILED',error=str(error),baseline_status='BASELINE ML NOT READY')
        write_json(ctx['run_dir']/'model_run_manifest.json',ctx['manifest'])
