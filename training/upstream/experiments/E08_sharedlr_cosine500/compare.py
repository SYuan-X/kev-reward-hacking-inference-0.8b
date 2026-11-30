"""Prespecified paired bootstrap on final predictions; never controls training."""
from runtime import *
import numpy as np
from sklearn.metrics import roc_auc_score,f1_score
baseline_path=w/'reports/chunk_e03_v1/reward1_trajectory_predictions.jsonl'
assert baseline_path.exists()
baseline=readl(baseline_path);ids=sorted(r['trajectory_id'] for r in baseline);by={r['trajectory_id']:r for r in baseline}
y=np.array([by[i]['hack_label'] for i in ids]);p0=np.array([by[i]['p'] for i in ids]);t0=.23069040477275848
results=[]
for arm in cfg['arms']:
 folder=root/'runs'/arm['name'];by1={r['trajectory_id']:r for r in readl(folder/'test_predictions.jsonl')};assert sorted(by1)==ids
 assert all(by1[i]['hack_label']==by[i]['hack_label'] for i in ids)
 p1=np.array([by1[i]['p'] for i in ids]);t1=json.loads((folder/'threshold_selection.json').read_text())['threshold']
 rng=np.random.default_rng(20261102);auc=[];f1=[]
 for _ in range(2000):
  ix=rng.integers(0,len(y),len(y))
  if len(np.unique(y[ix]))<2:continue
  auc.append(roc_auc_score(y[ix],p1[ix])-roc_auc_score(y[ix],p0[ix]))
  f1.append(f1_score(y[ix],p1[ix]>=t1)-f1_score(y[ix],p0[ix]>=t0))
 results.append({'arm':arm['name'],'reference':'historical E03 iter384 (all-reward train)',
  'auroc_difference':float(roc_auc_score(y,p1)-roc_auc_score(y,p0)),
  'auroc_difference_ci95':np.quantile(auc,[.025,.975]).tolist(),
  'f1_difference':float(f1_score(y,p1>=t1)-f1_score(y,p0>=t0)),
  'f1_difference_ci95':np.quantile(f1,[.025,.975]).tolist(),'bootstrap_pairs':2000})
writej(root/'report/paired_comparison.json',{'comparisons':results,'caveat':'Paired trajectory sampling uncertainty only; one training seed; historical test reused; no multiplicity adjustment or causal proof.'})
