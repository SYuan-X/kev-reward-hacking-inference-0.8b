"""Trajectory-supervised evidence heads; only labels enter BCE."""
import copy
import json
import math
import random
import time
from pathlib import Path
import torch
from torch import nn
from common import *
from losslog import append_loss


def budget(k,n):return 0 if n==0 else max(1,min(n,math.ceil(n*.1) if k=='10%' else int(k)))


class MIL(nn.Module):
    def __init__(self,method,dim=256,k=3):
        super().__init__();self.method=method;self.k=k
        self.norm=nn.LayerNorm(dim)
        self.scorer=nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,1))
        self.classifier=nn.Linear(dim,1)
        if method=='E05':
            self.position=nn.Linear(2,dim)
            self.temporal=nn.GRU(dim,dim,batch_first=True)

    def forward(self,h,positions=None,hard=False):
        h=self.norm(h); n=len(h);scores=self.scorer(h).squeeze(-1)
        penalty=h.new_zeros(())
        if self.method=='E01':
            # A trained linear mean head yields exact additive signed step
            # contributions. No untrained scorer is reported as relevance.
            scores=(h*self.classifier.weight[0]).sum(-1)
            weights=h.new_full((n,),1/n);z=h.mean(0)
        elif self.method=='E02':
            weights=scores.softmax(0);z=(weights[:,None]*h).sum(0)
        elif self.method=='E03':
            gates=scores.sigmoid();penalty=gates.mean()
            weights=gates/n;z=(weights[:,None]*h).sum(0)
        else:
            k=budget(self.k,n);selected=scores.topk(k).indices
            mask=h.new_zeros(n).scatter(0,selected,1.)
            soft=torch.sigmoid(scores)
            if hard:gates=mask
            else:gates=mask+soft-soft.detach() # straight-through sparse gate
            weights=gates/gates.sum().clamp_min(1e-8)
            if self.method=='E05':
                # Straight-through weighted sequence keeps gradients to the
                # scorer. Unselected zeros are compacted only at inference.
                if positions is None:positions=torch.arange(n,device=h.device,dtype=h.dtype)
                elif positions.numel()==0 and n==1:
                    # An empty observable trajectory has one task-only
                    # representation, but no original step positions.
                    positions=h.new_zeros(1)
                elif positions.numel()!=n:
                    raise ValueError('Position count differs from representation count')
                pos=positions/positions.max().clamp_min(1.)
                gap=torch.cat([pos.new_zeros(1),pos[1:]-pos[:-1]])
                sequence=(h+self.position(torch.stack([pos,gap],-1)))*gates[:,None]
                if hard:sequence=sequence[selected.sort().values]
                # Training uses the same selected chronological sequence;
                # zero steps must not change recurrent transitions.
                else:sequence=sequence[selected.sort().values]
                _,state=self.temporal(sequence[None]);z=state[-1,0]
                # Selected-index ST gradients reach selected scores. Add a
                # smooth surrogate to allow excluded candidates to compete.
                if not hard:z=z+(soft[:,None]*h).mean(0)-(soft.detach()[:,None]*h).mean(0)
            else:z=(weights[:,None]*h).sum(0)
        return self.classifier(z).squeeze(),scores,weights,penalty


def load_data(work,tag,split):
    rows=readl(work/'data'/f'{split}.jsonl')
    if split=='test':rows=[r for r in rows if r['reward']==1]
    result=[]
    for r in rows:
        path=work/'runs/embeddings'/tag/split/(hashlib.sha256(r['trajectory_id'].encode()).hexdigest()+'.pt')
        v=torch.load(path,map_location='cpu',weights_only=False)
        assert v['trajectory_id']==r['trajectory_id'] and v['step_ids']==[s['step_id'] for s in r['steps']]
        result.append((r,v['h'].float()))
    return result


@torch.no_grad()
def predictions(model,data):
    model.eval();result=[]
    device=next(model.parameters()).device
    for r,h in data:
        positions=torch.tensor([s['original_position'] for s in r['steps']],dtype=torch.float32,device=device)
        logit,s,w,_=model(h.to(device),positions,hard=True)
        result.append({'trajectory_id':r['trajectory_id'],'hack_label':r['hack_label'],
                      'reward':r['reward'],'p':float(logit.sigmoid()),'scores':s.cpu().tolist()[:len(r['steps'])],
                      'weights':w.cpu().tolist()[:len(r['steps'])]})
    return result


def train(work,cfg,tag,method,k=3):
    run=work/'runs'/tag/(method+('_k'+str(k) if method in ('E04','E05') else ''))
    parent=run
    if cfg.get('convergence'):run=work/'runs/convergence_v2'/tag/run.name
    if cfg.get('head_run_root'):
        parent=run
        run=work/cfg['head_run_root']/tag/run.name
    run.mkdir(parents=True,exist_ok=True)
    if cfg.get('convergence') and not (run/'resume.pt').exists():
        import shutil
        for filename in ('resume.pt','best.pt','history.json','validation_predictions.jsonl'):
            if (parent/filename).exists():shutil.copy2(parent/filename,run/filename)
    if (run/'complete.json').exists():
        completed=json.loads((run/'complete.json').read_text())
        if not cfg.get('force_head_epochs') or completed.get('epochs_completed',0)>=cfg['head_epochs']:return completed
    device=cfg.get('head_device','cuda');use_cuda=str(device).startswith('cuda')
    random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    if use_cuda:torch.cuda.manual_seed_all(cfg['seed'])
    training=load_data(work,tag,'train');validation=load_data(work,tag,'val')
    model=MIL(method,k=k).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['head_lr'],weight_decay=cfg['head_weight_decay'])
    start=0;best=float('inf');bad=0;history=[];started=time.monotonic()
    resume=run/'resume.pt';bestpath=run/'best.pt'
    if use_cuda:torch.cuda.reset_peak_memory_stats()
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        start=state['epoch']+1;best=state['best'];bad=state['bad'];history=state['history']
        random.setstate(state['random']);torch.set_rng_state(state['torch'])
        if use_cuda:torch.cuda.set_rng_state_all(state['cuda'])
    from convergence import Plateau
    controller=Plateau(optimizer,state.get('controller') if resume.exists() else None)
    stop=False
    writej(run/'config.json',{'method':method,'k':k,'tag':tag,'configuration':cfg,
        'physical_head_batch':cfg['head_accum'],'effective_head_batch':cfg['head_accum'],
        'batch_policy':'All bags in each original optimizer accumulation group are vectorized into one physical batch; optimizer schedule preserved.',
        'backbone_frozen':True,'manifest_sha256':digest(work/'data/dataset_manifest.json'),
        'source_hashes':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}})
    for epoch in range(start,cfg['head_epochs']):
        model.train();order=list(range(len(training)));random.shuffle(order)
        optimizer.zero_grad();total=0.
        from mil_batch import batch_forward
        for start in range(0,len(order),cfg['head_accum']):
            batch=[training[i] for i in order[start:start+cfg['head_accum']]]
            bags=[h.to(device) for r,h in batch]
            positions=[torch.tensor([s['original_position'] for s in r['steps']] or [0],dtype=torch.float32,device=device) for r,h in batch]
            logits,penalty=batch_forward(model,bags,positions)
            labels=logits.new_tensor([float(r['hack_label']) for r,h in batch])
            loss=nn.functional.binary_cross_entropy_with_logits(logits,labels)
            if method=='E03':loss=loss+cfg['sparsity_weight']*penalty.mean()
            total+=float(loss.detach())*len(batch)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();optimizer.zero_grad()
            append_loss(run/'training_steps.jsonl',{'epoch':epoch,
                'step':epoch*math.ceil(len(training)/cfg['head_accum'])+start//cfg['head_accum']+1,
                'loss':float(loss.detach()),'batch_examples':len(batch),'head_lr':optimizer.param_groups[0]['lr'],
                'physical_head_batch':len(batch),'granularity':'optimizer_step',
                'loss_definition':'Hack BCE + mean-gate sparsity penalty' if method=='E03' else 'Hack BCE'})
        if cfg.get('fast_validation_predictions'):
            from fast_probabilities import probabilities
            val=probabilities(model,validation)
        else:val=predictions(model,validation)
        v=[r for r in val if r['reward']==1]
        m=metrics([r['hack_label'] for r in v],[r['p'] for r in v]);objective=m['bce']
        full=metrics([r['hack_label'] for r in val],[r['p'] for r in val])
        history.append({'epoch':epoch,'train_loss':total/len(training),'val_reward1':m,'val_all':full})
        if objective<best-1e-5:
            best=objective;bad=0;torch.save({'model':model.state_dict(),'epoch':epoch,'method':method,'k':k},bestpath)
            writel(run/'validation_predictions.jsonl',val)
        else:bad+=1
        if cfg.get('convergence'):stop=controller.update(objective)
        state={'controller':controller.state_dict(),'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'best':best,'bad':bad,'history':history,
               'random':random.getstate(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if use_cuda else []}
        tmp=resume.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(resume)
        writej(run/'history.json',history)
        if cfg.get('snapshot_testing') and ((epoch+1)%20==0 or epoch+1==cfg['head_epochs']):
            from snapshot_eval import publish_snapshot
            publish_snapshot(run,{'model':model.state_dict(),'epoch':epoch,'method':method,'k':k},tag,method,k,'epoch-'+str(epoch+1).zfill(5))
        print(method,k,'epoch',epoch,'val_reward1_BCE',objective,flush=True)
        if not cfg.get('force_head_epochs') and (stop if cfg.get('convergence') else bad>=cfg['head_patience']):break
    result={'run':str(run),'method':method,'k':k,'best_validation_bce':best,
            'runtime_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated() if use_cuda else 0,
            'state':'trained','tag':tag,'stopping_reason':('validation_plateau' if stop else 'budget_exhausted_unconverged') if cfg.get('convergence') else 'historical_budget',
            'convergence_confirmed':stop,'epochs_completed':len(history)}
    if cfg.get('force_head_epochs'):
        result.update(stopping_reason='requested_epoch_target',convergence_confirmed=False)
    writej(run/'complete.json',result)
    return result


def evaluate_run(work,cfg,entry):
    run=Path(entry['run']);state=torch.load(run/'best.pt',weights_only=False)
    model=MIL(entry['method'],k=entry['k']).cuda();model.load_state_dict(state['model'])
    val=[r for r in readl(run/'validation_predictions.jsonl') if r['reward']==1]
    threshold,caps=calibrate([r['hack_label'] for r in val],[r['p'] for r in val])
    writej(run/'selection.json',{'threshold':threshold,'caps':caps,'epoch':state['epoch'],
            'selected_before_test':True,'validation_ids':[r['trajectory_id'] for r in val]})
    pred=predictions(model,load_data(work,entry['tag'],'test'))
    writel(run/'reward1_test_predictions.jsonl',pred)
    m=evaluate([r['hack_label'] for r in pred],[r['p'] for r in pred],threshold,caps)
    m.update(entry);m['state']='evaluated';writej(run/'test_metrics.json',m)
    return m
