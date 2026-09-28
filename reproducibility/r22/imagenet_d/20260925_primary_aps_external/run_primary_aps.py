"""Frozen main Safety Transport APS assessment on ImageNet-D; no model fitting."""
from __future__ import annotations
import hashlib, json, math, random, time
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EXT=ROOT/'20260924_imagenet_d_external_gate'
SOURCE=ROOT/'20260923_large_backbone_prior_transport/cache_full/imagenet_val_probabilities.npz'
TARGET=EXT/'output/imagenet_d_probabilities.npz'
PATHS=EXT/'output/ordered_paths.json'
MAPPING=EXT/'external_sources/imgnet_d2imgnet_id.txt'
SEEDS=list(range(20261001,20261101))
COHORTS=('pooled','background','texture','material')
ALPHA=.90
MIN_ADAPT=50
UPSTREAM_POLICY_SHA256='147a7861fc7d1e5de31a40bc46e9cdd787697cf92295b4c0576b75e80f88a1da'
UPSTREAM_SCORE_PROXY_SHA256='6a703bc9ac45c98c5f86e1b8c561e9f68a3e93b40e3762636484d40a6e5d966a'

def aps_scores(probabilities, labels, chunk=512):
    classes=probabilities.shape[1]; result=np.empty(len(labels),dtype=np.float64)
    class_ids=np.arange(classes)[None,:]
    for start in range(0,len(labels),chunk):
        stop=min(start+chunk,len(labels)); block=probabilities[start:stop]; target=labels[start:stop]
        pt=block[np.arange(len(block)),target][:,None]
        mask=(block>pt)|((block==pt)&(class_ids<=target[:,None]))
        result[start:stop]=np.sum(block*mask,axis=1,dtype=np.float64)
    return result

def fused_proxy(probabilities,chunk=512):
    result=np.empty(len(probabilities),dtype=np.float64); denom=math.log(probabilities.shape[1])
    for start in range(0,len(probabilities),chunk):
        stop=min(start+chunk,len(probabilities)); block=probabilities[start:stop].astype(np.float64)
        sums=block.sum(axis=1,keepdims=True)
        if np.any(sums<=0) or np.any(~np.isfinite(block)): raise ValueError('invalid proxy probabilities')
        normalized=block/sums; entropy=-np.sum(normalized*np.log(np.maximum(normalized,1e-12)),axis=1)
        result[start:stop]=.5*(1-normalized.max(axis=1))+.3*entropy/denom
    return result

def bin_ids(proxy,edges):
    return np.clip(np.searchsorted(edges,proxy,side='right')-1,0,len(edges)-2)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def quantile(x, coverage=ALPHA):
    rank=min(len(x), math.ceil((len(x)+1)*coverage))
    return float(np.partition(x,rank-1)[rank-1])

def class_thresholds(scores, labels, global_q, classes=1000):
    q=np.full(classes,global_q,dtype=np.float64)
    for c in range(classes):
        v=scores[labels==c]
        if len(v): q[c]=quantile(v)
    return q

def transport_fit(scores, source_proxy, target_proxy, global_q):
    ordered=np.sort(np.r_[source_proxy,target_proxy]); n_ordered=len(ordered)
    edges=np.array([ordered[0], *(ordered[(i*n_ordered)//4] for i in range(1,4)),
      ordered[-1]],dtype=np.float64)
    while len(edges)>2:
        counts=np.bincount(bin_ids(target_proxy,edges),minlength=len(edges)-1)
        sparse=np.flatnonzero(counts<MIN_ADAPT)
        if not len(sparse): break
        i=min(sparse,key=lambda x:counts[x])
        if i==0: edges=np.delete(edges,1)
        elif i==len(counts)-1: edges=np.delete(edges,-2)
        elif counts[i-1]<=counts[i+1]: edges=np.delete(edges,i)
        else: edges=np.delete(edges,i+1)
    sb=bin_ids(source_proxy,edges); tb=bin_ids(target_proxy,edges)
    gd=float(wasserstein_distance(source_proxy,target_proxy))
    distances=[]; local=[]; sc=[]; tc=[]
    for g in range(len(edges)-1):
        sm=sb==g; tm=tb==g; sp=source_proxy[sm]; tp=target_proxy[tm]
        sc.append(int(sm.sum())); tc.append(int(tm.sum()))
        if not len(sp) or not len(tp):
            distances.append(0.0); local.append(global_q); continue
        d=float(wasserstein_distance(sp,tp)); distances.append(d)
        lo=min(sp.min(),tp.min()); hi=max(sp.max(),tp.max())
        if hi==lo: w=np.ones(len(sp))
        else:
            si=np.minimum(9,np.maximum(0,((sp-lo)/(hi-lo)*10).astype(int)))
            ti=np.minimum(9,np.maximum(0,((tp-lo)/(hi-lo)*10).astype(int)))
            sh=np.bincount(si,minlength=10); th=np.bincount(ti,minlength=10)
            w=(th[si]+1)/(sh[si]+1)
        order=np.argsort(scores[sm],kind='stable'); cw=np.cumsum(w[order])
        ix=min(len(order)-1,int(np.searchsorted(cw,ALPHA*cw[-1],side='left')))
        local.append(max(global_q,float(scores[sm][order[ix]])))
    fallback=(gd>.10 or any(d>.10 for d in distances))
    if fallback:
        thresholds=[1.0 if d>=.075 or n<=.10*len(target_proxy) else global_q
                    for d,n in zip(distances,tc)]
    else: thresholds=local
    return {'proxy_edges':edges.tolist(),'thresholds':thresholds,
            'local_thresholds':local,'distances':distances,'global_distance':gd,
            'fallback_global':fallback,'source_bin_counts':sc,'adapt_bin_counts':tc}

def label_scores(sorted_cum, inverse_rank, labels):
    valid=labels>=0
    rows=np.broadcast_to(np.arange(len(labels))[:,None],labels.shape)
    safe=np.maximum(labels,0)
    values=sorted_cum[rows,inverse_rank[rows,safe]]
    values=np.where(valid,values,np.inf)
    score=values.min(axis=1)
    if np.any(~np.isfinite(score)): raise ValueError('target row has no acceptable label')
    return score

def summarize(name, hits, sizes, bins, groups):
    per=[]
    for g in range(groups):
        m=bins==g
        if not m.any(): raise ValueError(f'{name}: empty evaluation risk bin {g}')
        per.append({'bin':g,'n':int(m.sum()),'coverage':float(hits[m].mean()),
                    'mean_set_size':float(sizes[m].mean())})
    return {'coverage':float(hits.mean()),'worst_bin_coverage':min(x['coverage'] for x in per),
            'mean_set_size':float(sizes.mean()),'full_set_rate':float(np.mean(sizes==1000)),
            'empty_set_rate':float(np.mean(sizes==0)),'per_bin':per}

def fit_cohort(name, global_indices, P, source_scores, source_proxy, target_proxy):
    n=len(global_indices); n_adapt=max(1,min(n-1,int(n*.25)))
    global_q=quantile(source_scores)
    records=[]
    for si,seed in enumerate(SEEDS):
        order=list(range(n)); random.Random(seed).shuffle(order)
        adapt_global=global_indices[np.asarray(order[:n_adapt],dtype=np.int32)]
        eval_global=global_indices[np.asarray(order[n_adapt:],dtype=np.int32)]
        policy=transport_fit(source_scores,source_proxy,target_proxy[adapt_global],global_q)
        edges=np.asarray(policy['proxy_edges'],dtype=np.float64)
        eval_bins=bin_ids(target_proxy[eval_global],edges).astype(np.int8)
        if len(np.unique(eval_bins)) != len(edges)-1:
            raise ValueError(f'{name}/{seed}: empty evaluation risk bin')
        records.append({'seed':seed,'adaptation_indices':adapt_global.tolist(),
            'evaluation_indices':eval_global.tolist(),'evaluation_bins':eval_bins.tolist(),
            'n_total':n,'n_adaptation':n_adapt,'n_evaluation':len(eval_global),
            'policy':policy,'source_global_threshold':global_q})
        if (si+1)%10==0: print(f'{name}: policy fits {si+1}/{len(SEEDS)}',flush=True)
    return {'cohort':name,'indices':global_indices.tolist(),'records':records}

def evaluate_frozen_cohort(plan, P, Y, source_labels, source_scores):
    name=plan['cohort']; global_indices=np.asarray(plan['indices'],dtype=np.int32)
    out=HERE/'output'/name; out.mkdir(parents=True,exist_ok=True)
    n=len(global_indices); global_q=quantile(source_scores)
    class_q=class_thresholds(source_scores,source_labels,global_q)
    prob=P[global_indices]
    orders=np.argsort(-prob,axis=1,kind='stable')
    sorted_p=np.take_along_axis(prob,orders,axis=1)
    cum=np.cumsum(sorted_p,axis=1,dtype=np.float64)
    inv=np.empty_like(orders,dtype=np.int32)
    inv[np.arange(n)[:,None],orders]=np.arange(1000,dtype=np.int32)[None,:]
    n_eval=len(plan['records'][0]['evaluation_indices']); shape=(len(SEEDS),n_eval)
    idx_all=np.empty(shape,dtype=np.int32); bins_all=np.empty(shape,dtype=np.int8)
    arrays={k:np.empty(shape,dtype=dtype) for k,dtype in (
      ('global_hits',np.uint8),('global_sizes',np.uint16),('mondrian_hits',np.uint8),
      ('mondrian_sizes',np.uint16),('safety_hits',np.uint8),('safety_sizes',np.uint16))}
    rows=[]
    for si,fit in enumerate(plan['records']):
        eval_global=np.asarray(fit['evaluation_indices'],dtype=np.int32)
        eval_local=np.searchsorted(global_indices,eval_global)
        # Membership in the official acceptable-label list is the only target-label endpoint.
        labels=Y[eval_global]
        eval_cum=cum[eval_local]; eval_order=orders[eval_local]; eval_inv=inv[eval_local]
        score=label_scores(eval_cum,eval_inv,labels)
        bins=np.asarray(fit['evaluation_bins'],dtype=np.int8)
        qglobal=np.full(len(fit['policy']['thresholds']),global_q,dtype=np.float64)
        qsafety=np.asarray(fit['policy']['thresholds'],dtype=np.float64)
        rows_idx=np.broadcast_to(np.arange(n_eval)[:,None],labels.shape)
        safe_labels=np.maximum(labels,0); valid=labels>=0
        label_ranks=eval_inv[rows_idx,safe_labels]
        class_threshold_by_rank=class_q[eval_order]
        class_selected=(eval_cum<=class_threshold_by_rank)|(class_threshold_by_rank>=1.0)
        mhit=np.any(class_selected[rows_idx,label_ranks]&valid,axis=1).astype(np.uint8)
        msize=class_selected.sum(axis=1).astype(np.uint16)
        target_top1=np.any(labels==prob[eval_local].argmax(axis=1)[:,None],axis=1)
        method_values={}
        for method,q in (('global',qglobal),('safety',qsafety)):
            per=q[bins]
            full=per>=1.0
            hit=((score<=per)|full).astype(np.uint8)
            size=np.where(full,eval_cum.shape[1],(eval_cum<=per[:,None]).sum(axis=1)).astype(np.uint16)
            method_values[method]=(hit,size)
        method_values['mondrian']=(mhit,msize)
        methods={}
        for method,(hits,sizes) in method_values.items():
            methods[method]=summarize(method,hits,sizes,bins,len(qglobal))
            arrays[f'{method}_hits'][si]=hits
            arrays[f'{method}_sizes'][si]=sizes
        bins_all[si]=bins; idx_all[si]=eval_global
        rows.append({'seed':fit['seed'],'cohort':name,'n_total':fit['n_total'],
          'n_adaptation':fit['n_adaptation'],'n_evaluation':fit['n_evaluation'],
          'n_risk_bins':len(qglobal),'adaptation_bin_counts':fit['policy']['adapt_bin_counts'],
          'evaluation_bin_counts':np.bincount(bins,minlength=len(qglobal)).tolist(),
          'source_global_threshold':global_q,'policy':fit['policy'],'methods':methods,
          'target_top1_acceptable':float(target_top1.mean())})
    np.savez_compressed(out/'per_example.npz',evaluation_indices=idx_all,risk_bins=bins_all,**arrays)
    (out/'records.json').write_text(json.dumps(rows,indent=2))
    metrics=('coverage','worst_bin_coverage','mean_set_size','full_set_rate','empty_set_rate')
    summary={'cohort':name,'n_total':n,'n_splits':len(SEEDS),'adaptation_fraction':.25,
      'target_top1_acceptable':float(np.mean([r['target_top1_acceptable'] for r in rows])),'methods':{}}
    for method in ('global','mondrian','safety'):
        summary['methods'][method]={}
        for metric in metrics:
            values=np.array([r['methods'][method][metric] for r in rows],dtype=np.float64)
            summary['methods'][method][metric+'_split_q05_q50_q95']=np.quantile(values,[.05,.5,.95]).tolist()
        summary['methods'][method]['splits_worst_bin_ge_0_90']=int(sum(r['methods'][method]['worst_bin_coverage']>=.9 for r in rows))
    summary['safety_to_global_median_size_ratio']=summary['methods']['safety']['mean_set_size_split_q05_q50_q95'][1]/summary['methods']['global']['mean_set_size_split_q05_q50_q95'][1]
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary

def main():
    start=time.time()
    with np.load(SOURCE) as z:
        source=z['probabilities']; source_labels=z['labels']
    with np.load(TARGET) as z:
        P=z['probabilities']
    paths=json.loads(PATHS.read_text())
    if source.shape!=(50000,1000) or source_labels.shape!=(50000,): raise ValueError('unexpected source cache shapes')
    if P.shape!=(4835,1000) or len(paths)!=len(P): raise ValueError('unexpected probability/path shapes')
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(P)): raise ValueError('nonfinite probabilities')
    if np.max(np.abs(source.sum(1)-1))>1e-4 or np.max(np.abs(P.sum(1)-1))>1e-4: raise ValueError('probabilities not normalized')
    strata=np.array([p.split('/')[0] for p in paths])
    source_proxy=fused_proxy(source); target_proxy=fused_proxy(P)
    source_scores=aps_scores(source,source_labels)
    plans={}
    for name in COHORTS:
        idx=np.arange(len(P),dtype=np.int32) if name=='pooled' else np.flatnonzero(strata==name).astype(np.int32)
        plans[name]=fit_cohort(name,idx,P,source_scores,source_proxy,target_proxy)
    out=HERE/'output'; out.mkdir(exist_ok=True)
    fits_path=out/'frozen_fits.json'
    fits_path.write_text(json.dumps({'protocol_sha256':sha(HERE/'protocol.md'),
       'seeds':SEEDS,'cohorts':plans},separators=(',',':')))
    frozen_fits_sha=sha(fits_path)
    print(f'FROZEN all cohort policy fits before target-label read; sha256={frozen_fits_sha}',flush=True)
    # The target ground-truth labels are opened only after all 400 policies and evaluation bins are frozen.
    with np.load(TARGET) as z:
        Y=z['labels']
    if Y.shape!=(4835,3) or np.any((Y < -1)|(Y>=1000)) or np.any(np.sum(Y>=0,axis=1)==0):
        raise ValueError('invalid mapped target labels')
    results={name:evaluate_frozen_cohort(plans[name],P,Y,source_labels,source_scores) for name in COHORTS}
    (out/'aggregate.json').write_text(json.dumps({'cohorts':results,
       'interpretation':'100 repeated splits per cohort are within-dataset split sensitivity, not independent replications.'},indent=2))
    manifest={'experiment':'primary APS/Wasserstein Safety Transport ImageNet-D external assessment',
      'seeds':SEEDS,'cohorts':{k:int(len(P) if k=='pooled' else np.sum(strata==k)) for k in COHORTS},
      'source_top1':float(np.mean(source.argmax(axis=1)==source_labels)),
      'source_cache_sha256':sha(SOURCE),'target_cache_sha256':sha(TARGET),'ordered_paths_sha256':sha(PATHS),
      'official_mapping_sha256':sha(MAPPING),'protocol_sha256':sha(HERE/'protocol.md'),
      'frozen_fits_sha256':frozen_fits_sha,'script_sha256':sha(Path(__file__)),
      'verifier_sha256':sha(HERE/'verify_primary_aps.py'),
      'upstream_policy_sha256':UPSTREAM_POLICY_SHA256,
      'upstream_score_proxy_sha256':UPSTREAM_SCORE_PROXY_SHA256,
      'elapsed_seconds':time.time()-start,'output_sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json','independent_verification.json')}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'elapsed_seconds':manifest['elapsed_seconds'],'source_top1':manifest['source_top1'],'aggregate':results},indent=2),flush=True)
if __name__=='__main__': main()
