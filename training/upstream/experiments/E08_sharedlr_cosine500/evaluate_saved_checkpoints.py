"""User-authorized in-training historical-test diagnostics. No training feedback."""
from runtime import *
import torch,time,gc,fcntl,traceback,random
from load_saved_iter import load
from lora_compare import cache_pass

output=root/'checkpoint_tests';output.mkdir(exist_ok=True)
lock=(output/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
torch.set_num_threads(2)
# Bound this evaluator's allocator; batch1, no autograd. Leave headroom for training.
torch.cuda.set_per_process_memory_fraction(.11)
policy=json.loads((root/'checkpoint_test_policy.json').read_text())

def status(value):writej(output/'status.json',value)
def infer(encoder,head,rows,folder,scope):
 dest=folder/f'{scope}_predictions.jsonl';progress=folder/f'{scope}_progress.json'
 # Deterministic resume after a process interruption; no samples are reweighted.
 completed=readl(dest) if dest.exists() else []
 assert [r['trajectory_id'] for r in completed]==[r['trajectory_id'] for r in rows[:len(completed)]]
 encoder.model.eval();head.eval()
 started=time.perf_counter();committed=len(completed)
 with torch.inference_mode():
  for i,row in enumerate(rows[len(completed):],start=len(completed)):
   encs,mapping,counts=encoder.requests_for([row]);reps=[]
   for enc in encs:
    reps.append(encoder.vectors([enc]))
    # Deliberately yield between chunk forwards; this is not a GPU-priority claim.
    if policy['yield_seconds_per_chunk']:time.sleep(policy['yield_seconds_per_chunk'])
   bags=encoder.assemble(torch.cat(reps),mapping,counts)
   logit,scores,weights,_=head(bags[0],hard=True)
   completed.append({'trajectory_id':row['trajectory_id'],'hack_label':row['hack_label'],'p':float(logit.sigmoid()),'logit':float(logit),
    'original_steps':len(row['steps']),'retained_step_ids':encoder.last_plan.step_ids[0],'selection_weights':weights[:counts[0]].cpu().tolist()})
   if (i+1)%10==0 or i+1==len(rows):
    # Atomic file replacement avoids partial JSONL records when resuming.
    writel(dest,completed)
    value={'scope':scope,'completed':i+1,'total':len(rows),'new_rows_seconds':time.perf_counter()-started,'starting_completed':committed,
     'gpu_peak_GiB':torch.cuda.max_memory_allocated()/2**30}
    writej(progress,value);status({'state':'evaluating','arm':folder.parent.name,'iteration':int(folder.name.split('-')[1]),**value})
 y=[r['hack_label'] for r in completed];p=[r['p'] for r in completed]
 return completed,y,p

def render_summary():
 import csv,html
 rows=[]
 for task in policy['tasks']:
  folder=output/task['arm']/f"iter-{task['iteration']:07d}"
  m=json.loads((folder/'test_metrics.json').read_text()) if (folder/'test_metrics.json').exists() else {}
  rows.append({'arm':task['arm'],'iteration':task['iteration'],'state':'complete' if m else 'pending',
   **{k:m.get(k) for k in ('auroc','auprc','f1','bce','threshold')}})
 writej(output/'summary.json',rows)
 with (output/'summary.csv').open('w') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 page='<meta charset="utf-8"><title>E07 saved-iteration tests</title><h1>Saved-iteration checkpoint diagnostics</h1><p>User requested tests during training. Historical reward1 test n=1037. Threshold for each checkpoint comes only from its full reward1 validation n=1035. All requested checkpoints are listed; test metrics do not select models, adjust training, or set thresholds. Repeated historical-test comparisons are exploratory.</p><table border="1" cellpadding="6"><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr>'
 for r in rows:page+='<tr>'+''.join('<td>'+html.escape('' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>'
 (output/'index.html').write_text(page+'</table>')

try:
 render_summary()
 for task in policy['tasks']:
  name=task['arm'];iteration=task['iteration'];folder=output/name/f'iter-{iteration:07d}';folder.mkdir(parents=True,exist_ok=True)
  if (folder/'test_metrics.json').exists():continue
  free,total=torch.cuda.mem_get_info()
  while free<policy['minimum_free_MiB']*2**20:
   status({'state':'waiting_for_GPU_memory','arm':name,'iteration':iteration,'free_MiB':free/2**20});time.sleep(30);free,total=torch.cuda.mem_get_info()
  random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
  status({'state':'loading_frozen_checkpoint','arm':name,'iteration':iteration})
  encoder,head,meta=load(name,iteration)
  assert not any(p.requires_grad for p in list(encoder.model.lm.parameters())+list(encoder.model.head.parameters())+list(head.parameters()))
  torch.cuda.reset_peak_memory_stats()
  pred,y,p=infer(encoder,head,split('val'),folder,'validation')
  threshold,caps=calibrate(y,p)
  writej(folder/'threshold_selection.json',{'threshold':threshold,'caps':caps,'basis':'full reward1 validation only, frozen same-iteration checkpoint','n':len(pred),'iteration':iteration,'selected_before_test':True,'validation_metrics':metrics(y,p,threshold)})
  # Once written, this threshold is never changed by observed test outcomes.
  pred,y,p=infer(encoder,head,split('test'),folder,'test')
  assert len(pred)==1037
  result=evaluate(y,p,threshold,caps)
  result.update(arm=name,checkpoint_iteration=iteration,checkpoint_sha256=meta['resume_sha256'],
   selection='prespecified saved iteration; not test-selected',in_training_diagnostic=True,no_test_feedback=True,
   gpu_peak_GiB=torch.cuda.max_memory_allocated()/2**30,microbatch=1)
  writej(folder/'test_metrics.json',result);render_summary()
  del encoder,head;gc.collect();torch.cuda.empty_cache()
 status({'state':'complete','completed_checkpoints':len(policy['tasks']),'no_test_feedback':True})
 writej(output/'complete.json',{'completed_checkpoints':len(policy['tasks'])})
except BaseException as exc:
 writej(output/'failed.json',{'type':type(exc).__name__,'message':str(exc),'predictions_preserved':True})
 status({'state':'failed','type':type(exc).__name__});traceback.print_exc();raise
