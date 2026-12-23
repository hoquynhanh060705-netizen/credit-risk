"""Frozen distribution specifications and PSI; no labels or model fitting."""
import numpy as np
import pandas as pd


def psi(reference_counts, current_counts, epsilon=1e-6):
    if not 0<epsilon<1: raise ValueError('PSI epsilon must be between zero and one')
    a,b=np.asarray(reference_counts,dtype=float),np.asarray(current_counts,dtype=float)
    if a.shape!=b.shape or a.ndim!=1 or np.any(a<0) or np.any(b<0) or not np.isfinite(a).all() or not np.isfinite(b).all() or a.sum()==0 or b.sum()==0:
        raise ValueError('Invalid/empty distribution counts')
    p=np.maximum(a/a.sum(),epsilon);p/=p.sum()
    q=np.maximum(b/b.sum(),epsilon);q/=q.sum()
    parts=(q-p)*np.log(q/p)
    return float(parts.sum()),parts.tolist()


def severity(value,config):
    if not 0<=config['psi_warning']<config['psi_critical'] or not np.isfinite(value):
        raise ValueError('Invalid PSI thresholds/value')
    return 'CRITICAL' if value>=config['psi_critical'] else 'WARNING' if value>=config['psi_warning'] else 'OK'


def fit(values,kind,config):
    values=np.asarray(values);missing=pd.isna(values);observed=values[~missing]
    rate=float(missing.mean());spec={'kind':kind,'missing_rate':rate,'observed_count':len(observed)}
    if len(observed)==0 or rate>config['exclude_missingness_above'] or len(observed)<config['minimum_observed']:
        spec.update(strategy='NOT_MONITORED',reason='Too few observed values for stable distribution comparison',labels=[])
        return spec
    _,freq=np.unique(observed,return_counts=True)
    spec['dominant_observed_share']=float(freq.max()/len(observed))
    if rate>=config['sparse_missingness_only_at'] or freq.max()/len(observed)>=config['near_constant_share']:
        spec.update(strategy='MISSINGNESS_ONLY',reason='Sparse/near-constant: monitor observed-vs-missing mass only',labels=['observed','missing'])
    elif kind=='categorical':
        cats,category_counts=np.unique(observed.astype(str),return_counts=True)
        known=cats.tolist();kept=cats[category_counts/len(values)>=config['rare_category_min_share']].tolist()
        spec.update(strategy='CATEGORICAL',known=known,kept=kept,labels=['known_'+str(i) for i in range(len(kept))]+['rare','unseen','missing'])
    else:
        observed=observed.astype(float)
        if not np.isfinite(observed).all(): raise ValueError('Nonfinite numeric feature')
        edges=np.unique(np.quantile(observed,np.linspace(0,1,config['quantile_bins']+1))).tolist()
        levels=np.unique(observed)
        if 1<len(levels)<=config['quantile_bins']:
            # Binary/short ordinal domains must not merge every observed value
            # into one interval when repeated quantiles collapse all cutpoints.
            edges=np.r_[levels[0],(levels[:-1]+levels[1:])/2,levels[-1]].tolist()
        if len(edges)<2: raise ValueError('Collapsed constant numeric bins')
        spec.update(strategy='NUMERIC',edges=edges,low_cardinality_midpoints=bool(len(levels)<=config['quantile_bins']),labels=['below_train_min']+['reference_bin_'+str(i) for i in range(1,len(edges))]+['above_train_max','missing'])
    spec['counts']=counts(values,spec)
    return spec


def codes(values,spec):
    values=np.asarray(values);missing=pd.isna(values);valid=values[~missing]
    labels=spec['labels'];result=np.full(len(values),len(labels)-1,dtype=np.int32)
    if spec['strategy']=='MISSINGNESS_ONLY': result[~missing]=0
    elif spec['strategy']=='NUMERIC':
        valid=valid.astype(float)
        if not np.isfinite(valid).all(): raise ValueError('Nonfinite numeric values')
        edges=np.asarray(spec['edges']);code=np.searchsorted(edges[1:-1],valid,side='right')+1
        code[valid<edges[0]]=0;code[valid>edges[-1]]=len(edges)
        result[~missing]=code
    elif spec['strategy']=='CATEGORICAL':
        known=set(spec['known']);mapping={v:i for i,v in enumerate(spec['kept'])};rare=len(mapping);unseen=rare+1
        result[~missing]=[mapping.get(str(v),rare if str(v) in known else unseen) for v in valid]
    else: raise ValueError('Feature not monitored')
    return result


def counts(values,spec):
    return np.bincount(codes(values,spec),minlength=len(spec['labels'])).tolist()


def statistics(values):
    x=np.asarray(values,dtype=float)
    if len(x)==0 or not np.isfinite(x).all() or ((x<0)|(x>1)).any(): raise ValueError('Invalid binary scores')
    result={'case_count':len(x),'mean_score':float(x.mean()),'median_score':float(np.median(x)),'std_score':float(x.std(ddof=0))}
    result.update({f'p{q:02d}':float(np.quantile(x,q/100)) for q in (5,25,50,75,95)})
    return result


def feature_result(name,spec,values,config):
    result={'feature':name,'feature_type':spec['kind'],'feature_group':spec['source'],
            'strategy':spec['strategy'],'metric':'PSI','reference_value':0.0,'severity':'OK'}
    if 'reason' in spec: result['strategy_reason']=spec['reason']
    if spec['strategy']=='NOT_MONITORED':
        return {**result,'status':'NOT_MONITORED','value':None,'reason':spec['reason']}
    current=counts(values,spec);value,parts=psi(spec['counts'],current,config['epsilon'])
    p=np.asarray(spec['counts'])/sum(spec['counts']);q=np.asarray(current)/sum(current)
    result.update(status='MONITORED',value=value,severity=severity(value,config),
        reference_counts=spec['counts'],current_counts=current,bucket_labels=spec['labels'],
        bucket_share_delta=(q-p).tolist(),psi_contributions=parts,missing_rate_delta=float(q[-1]-p[-1]))
    if spec['strategy']=='NUMERIC':
        observed=np.asarray(values,dtype=float);observed=observed[~np.isnan(observed)]
        result['current_median_observed']=float(np.median(observed)) if len(observed) else None
        result['reference_median_observed']=spec.get('median_observed')
    return result
