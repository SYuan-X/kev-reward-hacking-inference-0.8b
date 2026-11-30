"""Independent train-only worker. Test is deliberately owned by the queue barrier."""
from runtime import *
import torch,random,time,math,fcntl,signal,traceback
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from joint_published import joint_group,save_joint
from shared_lr import make_optimizer,learning_rate
arm=selected_arm(sys.argv[1]);folder=root/'runs'/arm['name'];folder.mkdir(parents=True,exist_ok=True)
lock=(folder/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
stop=False
def request_stop(*_):
 global stop;stop=True
signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
torch.set_num_threads(4)
control=json.loads((root/'training_control.json').read_text())
cfg={**cfg,'early_stopping_patience':control['early_stopping_patience'],'validation_interval':control['full_validation_interval']}
def should_stop(state):
 return state['step']>=control['minimum_updates_before_early_stopping'] and state['wait']>=cfg['early_stopping_patience']
def main():
 if (folder/'training_complete.json').exists():return
 assert json.loads((root/'smoke.json').read_text())['passed']
 import causal_conv1d_cuda,importlib.metadata
 writej(folder/'kernel_environment.json',{'torch':torch.__version__,'causal_conv1d':importlib.metadata.version('causal-conv1d'),'cuda_extension_loaded':True,'KEV_FUSED':0})
 train=split('train');val=split('val');assert len(train)==5127 and len(val)==1035
 seed=cfg['seed'];random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 encoder=make_encoder(cfg['published_checkpoint'],arm['encoding'])
 for p in encoder.model.head.q.parameters():p.requires_grad_(True)
 random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 head=make_head(arm['normalizer']).cuda()
 if not (folder/'initial_head.pt').exists():torch.save(head.state_dict(),folder/'initial_head.pt')
 optimizer=make_optimizer(encoder,head,cfg)
 assert len(optimizer.param_groups)==1
 provenance={'arm':arm,'protocol':cfg,'protocol_sha256':digest(root/'protocol.json'),'data_sha256':{s:digest(w/'data'/f'{s}.jsonl') for s in ('train','val','test')},
  'source_hashes':{str(p.relative_to(w)):digest(p) for p in list(root.glob('*.py'))+list(root.glob('*.json')) if p.name not in ('smoke.json','queue_status.json')},
  'published_hashes':{n:digest(Path(cfg['published_checkpoint'])/n) for n in ('adapter_model.safetensors','head.pt')},
  'initial_head_sha256':digest(folder/'initial_head.pt'),'selection_criterion':'bce','train_n':len(train),'val_n':len(val),'initialization':'published LoRA/q and identical fresh head seed; never E07 checkpoint',
  'no_reasoning':True,'reward_in_input':False,'training_control':control,'training_control_sha256':digest(root/'training_control.json')}
 writej(folder/'config.json',provenance)
 state={'step':0,'data_pass':0,'cursor':0,'order':None,'history':[],'best':1e9,'wait':0,'anchor':1e9,'sum_loss':0.,'seen':0,'micro':16}
 resume=folder/'resume.pt'
 subset_rng=random.Random(control['diagnostic_seed']);diagnostic_rows=[]
 for label in (0,1):
  pool=sorted((r for r in val if r['hack_label']==label),key=lambda r:r['trajectory_id'])
  diagnostic_rows.extend(subset_rng.sample(pool,control['diagnostic_validation_n']//2))
 writej(folder/'diagnostic_validation_manifest.json',{'trajectory_ids':[r['trajectory_id'] for r in diagnostic_rows],'n':len(diagnostic_rows),'split':'reward1 validation subset','seed':control['diagnostic_seed'],'selection':'fixed random stratified by label; no predictions used','used_for_selection':False})
 diagnostic_ids={r['trajectory_id'] for r in diagnostic_rows}
 dense= json.loads((folder/'diagnostic_validation_history.json').read_text()) if (folder/'diagnostic_validation_history.json').exists() else []
 if resume.exists():
  saved=torch.load(resume,map_location='cpu',weights_only=False)
  assert saved['protocol_sha256']==provenance['protocol_sha256'] and saved['data_sha256']==provenance['data_sha256']
  state=saved['state'];set_peft_model_state_dict(encoder.model.lm,saved['adapter']);encoder.model.head.q.load_state_dict(saved['q']);head.load_state_dict(saved['head']);optimizer.load_state_dict(saved['optimizer'])
  for values in optimizer.state.values():
   for key,value in values.items():
    if torch.is_tensor(value):values[key]=value.cuda()
  random.setstate(saved['random']);torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
 def commit():
  payload={'state':state,'adapter':get_peft_model_state_dict(encoder.model.lm),'q':encoder.model.head.q.state_dict(),'head':head.state_dict(),'optimizer':optimizer.state_dict(),
   'protocol_sha256':provenance['protocol_sha256'],'data_sha256':provenance['data_sha256'],'random':random.getstate(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
  tmp=resume.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(resume)
  # Future workers preserve targeted iterations synchronously at the commit boundary.
  from snapshots import preserve,targets
  if state['step'] in targets():preserve(folder,state['step'])
 def record_diagnostic(pred,seconds):
  chosen=[r for r in pred if r['trajectory_id'] in diagnostic_ids]
  m=metrics([r['hack_label'] for r in chosen],[r['p'] for r in chosen])
  entry={'iteration':state['step'],'bce':m['bce'],'n':len(chosen),'used_for_selection':False,'scope':'fixed_validation_subset','seconds':seconds}
  assert len(chosen)==control['diagnostic_validation_n']
  dense[:]=[r for r in dense if r['iteration']!=state['step']]+[entry]
  dense.sort(key=lambda r:r['iteration']);writej(folder/'diagnostic_validation_history.json',dense)
 def diagnostic():
  started=time.perf_counter()
  with torch.random.fork_rng(devices=[0]):pred,_,_=predict(encoder,head,diagnostic_rows)
  record_diagnostic(pred,time.perf_counter()-started)
 def validate():
  started=time.perf_counter()
  with torch.random.fork_rng(devices=[0]):pred,m,cov=predict(encoder,head,val,folder/'last_validation_predictions.jsonl')
  record_diagnostic(pred,time.perf_counter()-started)
  entry={'iteration':state['step'],'data_passes':state['data_pass']+state['cursor']/len(train),'train_bce':state['sum_loss']/max(1,state['seen']),
   **{k:m[k] for k in ('bce','auroc','auprc','f1')},'coverage':cov}
  state['history'].append(entry);writej(folder/'validation_history.json',state['history'])
  if m['bce']<state['best']:
   save_joint(encoder,head,folder/'best_checkpoint',cfg['published_checkpoint'],{**provenance,'iteration':state['step'],'validation_metrics':m})
   writel(folder/'best_validation_predictions.jsonl',pred);state['best']=m['bce']
  if m['bce']<state['anchor']-cfg['min_delta']:state['anchor']=m['bce'];state['wait']=0
  else:state['wait']+=1
  state['sum_loss']=0.;state['seen']=0;commit()
 # Recover a crash between update commit and its scheduled validation.
 if state['step'] and state['step']%cfg['validation_interval']==0 and (not state['history'] or state['history'][-1]['iteration']<state['step']):validate()
 if state['step'] and (not dense or dense[-1]['iteration']<state['step']):diagnostic()
 writej(folder/'training_control_applied.json',{'activation_iteration':state['step'],'control':control,'resume_preserved':resume.exists()})
 writej(folder/'status.json',{'state':'training','iteration':state['step'],'control_applied':True,'resumed':resume.exists()})
 while state['step']<cfg['max_updates'] and not should_stop(state):
  if state['order'] is None:state['order']=list(range(len(train)));random.shuffle(state['order'])
  start=state['cursor'];rows=[train[i] for i in state['order'][start:start+cfg['effective_batch']]]
  encoder.model.lm.train();head.train();lr=learning_rate(state['step'],cfg)
  optimizer.param_groups[0]['lr']=lr
  torch.cuda.synchronize();started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
  loss,state['micro']=joint_group(encoder,head,optimizer,rows,state['micro'],0.)
  torch.cuda.synchronize();seconds=time.perf_counter()-started;assert math.isfinite(loss)
  state['step']+=1;state['sum_loss']+=loss*len(rows);state['seen']+=len(rows);state['cursor']=min(len(train),start+len(rows))
  rec={'iteration':state['step'],'data_passes':state['data_pass']+state['cursor']/len(train),'loss':loss,'lr':lr,'optimizer_groups':len(optimizer.param_groups),
   'batch_examples':len(rows),'seconds':seconds,'peak_bytes':torch.cuda.max_memory_allocated(),'physical_microbatch':state['micro'],
   'gradient_norm':encoder.last_group_stats['gradient_norm'],'coverage':coverage(encoder.last_plan,rows)}
  if state['cursor']==len(train):state['data_pass']+=1;state['cursor']=0;state['order']=None
  commit()
  with (folder/'training_steps.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
  writej(folder/'status.json',{'state':'training',**rec})
  if stop:writej(folder/'status.json',{'state':'paused','iteration':state['step'],'resume_preserved':True});return
  if state['step']%cfg['validation_interval']==0:
   writej(folder/'status.json',{'state':'validating','iteration':state['step']});validate()
  elif state['step']%control['diagnostic_validation_interval']==0:
   writej(folder/'status.json',{'state':'diagnostic_validation','iteration':state['step'],'validation_n':len(diagnostic_rows)});diagnostic()
   writej(folder/'status.json',{'state':'training',**rec})
 if not state['history'] or state['history'][-1]['iteration']!=state['step']:validate()
 writej(folder/'training_complete.json',{'iteration':state['step'],'best_validation_bce':state['best'],'early_stopped':should_stop(state),'test_not_yet_evaluated':True})
 writej(folder/'status.json',{'state':'training_complete_waiting_all_arms_test_barrier','iteration':state['step']})
try:main()
except BaseException as exc:
 writej(folder/'failed.json',{'type':type(exc).__name__,'message':str(exc),'resume_preserved':(folder/'resume.pt').exists()});traceback.print_exc();raise
