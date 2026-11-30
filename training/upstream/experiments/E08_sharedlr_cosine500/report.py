"""Numeric-only report and multipage PDF, generated without importing the model."""
import json,os,csv,html,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages
root=Path(__file__).resolve().parent;cfg=json.loads((root/'protocol.json').read_text());out=root/'report';out.mkdir(exist_ok=True)
def read(p,default):return json.loads(p.read_text()) if p.exists() else default
def readl(p):return [json.loads(s) for s in p.read_text().splitlines() if s] if p.exists() else []
control=read(root/'training_control.json',{'minimum_updates_before_early_stopping':0,'early_stopping_patience':10,'full_validation_interval':128,'diagnostic_validation_n':0})
def log_loss(values):
 # Nonpositive or invalid observations remain gaps, never invented epsilon losses.
 return [math.log(v) if v is not None and math.isfinite(v) and v>0 else float('nan') for v in values]
rows=[];sections=[]
with PdfPages(out/'E08_reward1_ablation.pdf') as pdf:
 fig=plt.figure(figsize=(11.7,8.3));fig.text(.07,.90,'E08: Unified LR cosine500: Entmax / Softmax / Mean',fontsize=17)
 fig.text(.07,.80,'5127 training trajectories (2636 hack / 2491 nonhack); 988 no_reward excluded.\nValidation=1035, historical reward=1 test=1037; original splits unchanged.\nPublished LoRA/q initialization, fresh head seed 20261102, batch48.\nOne optimizer group: LoRA + q + MIL; cosine1e-4 to1e-6 over500 updates.\nFull500 updates; no early stopping; fixed validation subset16 every iter.\nAll arms finish validation selection before the final test barrier.\nOne seed; no certified independent development set; historical-test results are exploratory.\nAll three arms retain original lossless Chunk2048, step mean pooling and q projection.\nHistorical E03 iter384 test AUROC=.929530 / AP=.923963 / F1=.845445.\nHistorical E03 differs in both training filter and LR; comparison is descriptive;\nCompare selector effects under identical shared learning-rate schedules.',fontsize=12,linespacing=1.8,va='top')
 pdf.savefig(fig);plt.close(fig)
 for arm in cfg['arms']:
  folder=root/'runs'/arm['name'];hist=read(folder/'validation_history.json',[]);dense=read(folder/'diagnostic_validation_history.json',[]);steps=readl(folder/'training_steps.jsonl');status=read(folder/'status.json',{'state':'initial_update_running' if (folder/'config.json').exists() else 'queued'});test=read(folder/'test_metrics.json',{})
  row={'arm':arm['name'],'state':status['state'],'iteration':status.get('iteration',0),'test_auroc':test.get('auroc'),'test_ap':test.get('auprc'),'test_f1':test.get('f1'),'checkpoint_iteration':test.get('checkpoint_iteration')}
  if hist:
   best=min(hist,key=lambda x:x['bce']);row.update(best_val_bce=best['bce'],best_val_auroc=best['auroc'],best_val_iteration=best['iteration'])
  if steps:
   row.update(mean_iteration_seconds=sum(s['seconds'] for s in steps)/len(steps),max_gpu_GiB=max(s['peak_bytes'] for s in steps)/2**30)
  if test:
   cov=test['coverage'];row.update(test_retained_step_fraction=cov['retained_steps']/max(1,cov['original_steps']),test_retained_content_fraction=cov['retained_content_tokens']/max(1,cov['original_content_tokens']))
  rows.append(row)
  fig,(ax,lr)=plt.subplots(2,1,figsize=(11.7,8.3),sharex=True,gridspec_kw={'height_ratios':[3,1]})
  if steps:
   # Deduplicate replayed bookkeeping records by committed optimizer iteration.
   steps=sorted({s['iteration']:s for s in steps}.values(),key=lambda s:s['iteration'])
   ax.plot([s['iteration'] for s in steps],log_loss([s['loss'] for s in steps]),alpha=.5,color='#087d8b',linewidth=.6,marker='.',markersize=3,label='Train ln(BCE) / iter')
   lr.plot([s['iteration'] for s in steps],[s['lr'] for s in steps],label='Unified LR: LoRA + q + MIL',marker='.',markersize=3)
  if dense:
   ax.plot([s['iteration'] for s in dense],log_loss([s['bce'] for s in dense]),color='#e6a347',linewidth=1.,marker='.',markersize=2,label='Validation ln(BCE), fixed n=16 / iter; diagnostic only')
  if hist:
   ax.scatter([s['iteration'] for s in hist],log_loss([s['bce'] for s in hist]),color='#c76d32',s=38,marker='D',zorder=5,label='Full validation ln(BCE), n=1035; selection')
  lr.set_xlim(0,max(2,steps[-1]['iteration']*1.03) if steps else 2);lr.xaxis.set_major_locator(MaxNLocator(integer=True))
  ax.set_title(arm['name']+' | '+row['state']);ax.set_ylabel('ln(BCE loss)');lr.set_ylabel('Recorded LR');lr.set_xlabel('Optimizer iteration (iter)');lr.set_yscale('log')
  for a in (ax,lr):
   a.grid(alpha=.2)
   if a.lines or a.collections:a.legend()
  fig.tight_layout();fig.savefig(out/(arm['name']+'.png'),dpi=130);pdf.savefig(fig);plt.close(fig)
  sections.append('<h2>'+html.escape(arm['name'])+'</h2><pre>'+html.escape(json.dumps(row,indent=2))+'</pre><img style="width:100%" src="'+arm['name']+'.png">')
 rows.append({'arm':'Historical_E03_iter384','state':'historical_reference_all_reward_train','iteration':384,'best_val_iteration':384,'best_val_bce':.3625782297,'test_auroc':.9295300761695874,'test_ap':.9239629158161309,'test_f1':.8454452405322416,'checkpoint_iteration':384})
 comparison=read(out/'paired_comparison.json',{})
 if comparison:
  fig=plt.figure(figsize=(11.7,8.3));fig.text(.05,.94,'Paired differences versus historical E03 iter384 (95% bootstrap CI)',fontsize=14)
  lines=[]
  for r in comparison['comparisons']:
   lines.append(r['arm']+'\n  AUROC delta %.4f [%.4f, %.4f]; F1 delta %.4f [%.4f, %.4f]' % (r['auroc_difference'],*r['auroc_difference_ci95'],r['f1_difference'],*r['f1_difference_ci95']))
  fig.text(.05,.82,'\n\n'.join(lines),fontsize=11,linespacing=1.6,va='top');fig.text(.05,.07,'Single training seed; historical test reused. CI covers sampling uncertainty, not training variance.',fontsize=10)
  pdf.savefig(fig);plt.close(fig)
 if any(r['test_auroc'] is not None for r in rows if r['arm']!='Historical_E03_iter384'):
  fig=plt.figure(figsize=(11.7,8.3));fig.text(.04,.94,'Validation-selected final comparison (historical test; exploratory)',fontsize=15)
  columns=['arm','best_val_iteration','best_val_bce','test_auroc','test_ap','test_f1'];table=[[(format(r[k],'.4f') if isinstance(r.get(k),float) else str(r.get(k,''))) for k in columns] for r in rows]
  ax=fig.add_axes([.03,.2,.94,.65]);ax.axis('off');tab=ax.table(cellText=table,colLabels=columns,loc='center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,1.7)
  pdf.savefig(fig);plt.close(fig)
(out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
with (out/'summary.csv').open('w') as f:
 keys=sorted({k for r in rows for k in r});writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
(out/'index.html').write_text('<meta charset="utf-8"><title>E08 Reward1 ablations</title><h1>E08: Reward=1 training ablations</h1><p><a href="E08_reward1_ablation.pdf">PDF report</a> · <a href="summary.csv">CSV</a> · <a href="paired_comparison.json">Paired bootstrap comparison (after final tests)</a></p><p>Loss panels display natural log ln(BCE); the 128-update train-average curve is removed. Full-validation observations are shown as separate points. Raw loss records and training are unchanged.</p><p>Dense validation curve: fixed16 reward1 validation trajectories, diagnostic only. Full1035 validation every128 iter selects checkpoints. Run full500 without early stopping. Snapshot every25 updates. One unified LR cosine1e-4 to1e-6 over500 updates.</p><p>Only full validation selects checkpoints and thresholds. Historical test is exploratory, single seed. Pending results remain blank. See protocol.json for the fixed matrix and matched optimizer-update budget.</p>'+''.join(sections))

# Refresh the aggregate-only saved-checkpoint status page alongside curves.
import runpy
if (root/'render_checkpoint_progress.py').exists():runpy.run_path(str(root/'render_checkpoint_progress.py'),run_name='__main__')
