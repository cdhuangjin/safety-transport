"""Independent audit for the frozen ImageNet-D APS experiment."""
from __future__ import annotations
import hashlib,json,math,random
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
SOURCE=ROOT/'20260923_large_backbone_prior_transport/cache_full/imagenet_val_probabilities.npz'
TARGET=ROOT/'20260924_imagenet_d_external_gate/output/imagenet_d_probabilities.npz'
PATHS=ROOT/'20260924_imagenet_d_external_gate/output/ordered_paths.json'
OUT=HERE/'output'; ALPHA=.9; MIN_ADAPT=50

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def proxy(P):
 P=P.astype(np.float64); P=P/P.sum(axis=1,keepdims=True)
 return .5*(1-P.max(axis=1))+.3*(-np.sum(P*np.log(np.maximum(P,1e-12)),axis=1))/math.log(P.shape[1])
def aps(P,y):
 out=np.empty(len(y),np.float64); ids=np.arange(P.shape[1])[None,:]
 for i in range(0,len(y),256):
  p=P[i:i+256]; yy=y[i:i+256]; py=p[np.arange(len(p)),yy,None]
  out[i:i+len(p)]=np.sum(p*((p>py)|((p==py)&(ids<=yy[:,None]))),axis=1,dtype=np.float64)
 return out
def q90(x):
 r=min(len(x),math.ceil((len(x)+1)*ALPHA)); return float(np.partition(x,r-1)[r-1])
def bins(x,e): return np.clip(np.searchsorted(e,x,side='right')-1,0,len(e)-2)
def fit(scores,sp,tp,gq):
 both=np.sort(np.r_[sp,tp]); n_both=len(both); edges=np.array([both[0],*[both[(i*n_both)//4] for i in range(1,4)],both[-1]])
 while len(edges)>2:
  counts=np.bincount(bins(tp,edges),minlength=len(edges)-1); small=np.flatnonzero(counts<MIN_ADAPT)
  if not len(small): break
  i=min(small,key=lambda j:counts[j])
  if i==0: edges=np.delete(edges,1)
  elif i==len(counts)-1: edges=np.delete(edges,-2)
  elif counts[i-1]<=counts[i+1]: edges=np.delete(edges,i)
  else: edges=np.delete(edges,i+1)
 sb=bins(sp,edges); tb=bins(tp,edges); gd=float(wasserstein_distance(sp,tp))
 ds=[]; local=[]; sc=[]; tc=[]
 for g in range(len(edges)-1):
  sm=sb==g; tm=tb==g; a=sp[sm]; b=tp[tm]; sc.append(int(sm.sum())); tc.append(int(tm.sum()))
  if not len(a) or not len(b): ds.append(0.); local.append(gq); continue
  d=float(wasserstein_distance(a,b)); ds.append(d); lo=min(a.min(),b.min()); hi=max(a.max(),b.max())
  if hi==lo: w=np.ones(len(a))
  else:
   ai=np.minimum(9,np.maximum(0,((a-lo)/(hi-lo)*10).astype(int))); bi=np.minimum(9,np.maximum(0,((b-lo)/(hi-lo)*10).astype(int)))
   ah=np.bincount(ai,minlength=10); bh=np.bincount(bi,minlength=10); w=(bh[ai]+1)/(ah[ai]+1)
  order=np.argsort(scores[sm],kind='stable'); cs=np.cumsum(w[order]); j=min(len(order)-1,int(np.searchsorted(cs,ALPHA*cs[-1],side='left')))
  local.append(max(gq,float(scores[sm][order[j]])))
 fallback=gd>.10 or any(d>.10 for d in ds)
 th=[1. if d>=.075 or n<=.1*len(tp) else gq for d,n in zip(ds,tc)] if fallback else local
 return {'edges':edges,'thresholds':np.asarray(th),'local':np.asarray(local),'distances':ds,'global_distance':gd,'fallback':fallback,'source_counts':sc,'adapt_counts':tc}
def close(a,b): return np.allclose(np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64),rtol=0,atol=1e-12)
def labelscores(cum,inv,y):
 rows=np.arange(len(y))[:,None]; valid=y>=0; ids=np.maximum(y,0)
 vals=cum[rows,inv[rows,ids]]; vals=np.where(valid,vals,np.inf); return vals.min(axis=1)
def method_metrics(h,s,b,g):
 per=[]
 for k in range(g):
  m=b==k; per.append({'bin':k,'n':int(m.sum()),'coverage':float(h[m].mean()),'mean_set_size':float(s[m].mean())})
 return {'coverage':float(h.mean()),'worst_bin_coverage':min(x['coverage'] for x in per),'mean_set_size':float(s.mean()),'full_set_rate':float(np.mean(s==1000)),'empty_set_rate':float(np.mean(s==0)),'per_bin':per}
def main():
 manifest=json.loads((OUT/'manifest.json').read_text()); fits_path=OUT/'frozen_fits.json'
 assert sha(fits_path)==manifest['frozen_fits_sha256']; assert sha(HERE/'protocol.md')==manifest['protocol_sha256']; assert sha(Path(__file__))==manifest['verifier_sha256']
 assert sha(SOURCE)==manifest['source_cache_sha256']; assert sha(TARGET)==manifest['target_cache_sha256']; assert sha(PATHS)==manifest['ordered_paths_sha256']
 for rel,digest in manifest['output_sha256'].items(): assert sha(OUT/rel)==digest,(rel,'output hash mismatch')
 with np.load(SOURCE) as z: SX=z['probabilities']; SY=z['labels']
 with np.load(TARGET) as z: TX=z['probabilities']; TY=z['labels']
 fits=json.loads(fits_path.read_text())['cohorts']; ss=aps(SX,SY); gq=q90(ss); sp=proxy(SX); tp=proxy(TX); checked_fits=0
 for cohort,plan in fits.items():
  ids=np.asarray(plan['indices'],np.int32); n=len(ids); cut=max(1,min(n-1,int(n*.25)))
  for rec in plan['records']:
   seed=rec['seed']; order=list(range(n)); random.Random(seed).shuffle(order)
   adapt=ids[np.asarray(order[:cut],np.int32)]; ev=ids[np.asarray(order[cut:],np.int32)]
   assert np.array_equal(adapt,rec['adaptation_indices']) and np.array_equal(ev,rec['evaluation_indices'])
   f=fit(ss,sp,tp[adapt],gq); p=rec['policy']
   assert close(f['edges'],p['proxy_edges']) and close(f['thresholds'],p['thresholds']) and close(f['local'],p['local_thresholds'])
   assert close(f['distances'],p['distances']) and abs(f['global_distance']-p['global_distance'])<1e-12
   assert f['fallback']==p['fallback_global'] and f['source_counts']==p['source_bin_counts'] and f['adapt_counts']==p['adapt_bin_counts']
   assert np.array_equal(bins(tp[ev],f['edges']),rec['evaluation_bins']); checked_fits+=1
 print(f'Frozen policy/splits independently verified: {checked_fits}',flush=True)
 cqs=np.full(1000,gq)
 for k in range(1000):
  v=ss[SY==k]
  if len(v): cqs[k]=q90(v)
 checked_draws=0
 for cohort,plan in fits.items():
  ids=np.asarray(plan['indices'],np.int32); prob=TX[ids]; order=np.argsort(-prob,axis=1,kind='stable'); cum=np.cumsum(np.take_along_axis(prob,order,axis=1),axis=1,dtype=np.float64)
  inv=np.empty_like(order,dtype=np.int32); inv[np.arange(len(ids))[:,None],order]=np.arange(1000,dtype=np.int32)[None,:]
  raw=np.load(OUT/cohort/'per_example.npz'); results=json.loads((OUT/cohort/'records.json').read_text())
  for j,(fr,rr) in enumerate(zip(plan['records'],results)):
   ev=np.asarray(fr['evaluation_indices'],np.int32); loc=np.searchsorted(ids,ev); y=TY[ev]; b=np.asarray(fr['evaluation_bins'],np.int8); score=labelscores(cum[loc],inv[loc],y); n=len(ev); ix=np.arange(n)[:,None]
   valid=y>=0; safe=np.maximum(y,0); rank=inv[loc][ix,safe]; q=np.asarray(fr['policy']['thresholds']); gm=np.full(len(q),gq); o=order[loc]; cc=cum[loc]
   expected={}
   for method,qq in [('global',gm),('safety',q)]:
    th=qq[b]; full=th>=1.0; hit=((score<=th)|full).astype(np.uint8); size=np.where(full,cc.shape[1],(cc<=th[:,None]).sum(axis=1)).astype(np.uint16); expected[method]=(hit,size)
   class_threshold_by_rank=cqs[o]; selected=(cc<=class_threshold_by_rank)|(class_threshold_by_rank>=1.0); expected['mondrian']=(np.any(selected[ix,rank]&valid,axis=1).astype(np.uint8),selected.sum(axis=1).astype(np.uint16))
   assert np.array_equal(raw['evaluation_indices'][j],ev) and np.array_equal(raw['risk_bins'][j],b)
   for method,(hit,size) in expected.items():
    assert np.array_equal(raw[method+'_hits'][j],hit) and np.array_equal(raw[method+'_sizes'][j],size)
    met=method_metrics(hit,size,b,len(q))
    for key in ('coverage','worst_bin_coverage','mean_set_size','full_set_rate','empty_set_rate'):
     assert abs(met[key]-rr['methods'][method][key])<1e-12,(cohort,j,method,key)
    for aa,bb in zip(met['per_bin'],rr['methods'][method]['per_bin']):
     assert aa['n']==bb['n'] and abs(aa['coverage']-bb['coverage'])<1e-12 and abs(aa['mean_set_size']-bb['mean_set_size'])<1e-12
   checked_draws+=1
  raw.close()
 report={'passed':True,'verified_policy_fits':checked_fits,'verified_evaluation_draws':checked_draws,'methods_per_draw':3,'verified_image_rows':len(TX),'verified_source_rows':len(SX),'frozen_fits_sha256':sha(fits_path),'output_manifests_match':True}
 (OUT/'independent_verification.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
