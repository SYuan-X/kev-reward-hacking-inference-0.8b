"""Matched E02 continuation: frozen LoRA vs trainable LoRA, raw inputs online.

Gradient caching replays encoder microbatches with identical dropout RNG,
so trajectory BCE updates LoRA without retaining all step graphs at once.
"""
import copy
import gc
import json
import math
import random
import time
from pathlib import Path
import torch
from torch import nn
from common import *
from encoder import BlackBoxStepEncoder
from mil import MIL
from maxbatch import probe_batch,capacity_error
from losslog import append_loss,epoch_loss


def attention_batch(head,bags):
    lengths=torch.tensor([len(h) for h in bags],device=bags[0].device)
    h=nn.utils.rnn.pad_sequence(bags,batch_first=True)
    h=head.norm(h);mask=torch.arange(h.shape[1],device=h.device)[None]<lengths[:,None]
    scores=head.scorer(h).squeeze(-1).masked_fill(~mask,-torch.inf)
    weights=scores.softmax(1);z=(weights[:,:,None]*h).sum(1)
    return head.classifier(z).squeeze(-1)


class OnlineEncoder(BlackBoxStepEncoder):
    def __init__(self,checkpoint,max_state,trainable):
        super().__init__(checkpoint,max_state)
        self.close() # Native readout hooks detach; use differentiable q directly.
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        # Loader must not merge away the existing adapter.
        params=[p for name,p in self.model.lm.named_parameters() if 'lora_' in name]
        if not params:raise ValueError('Existing LoRA was merged; require KEV_MERGE=0')
        self.adapter_parameters=params;self.trainable=trainable
        for p in params:p.requires_grad_(trainable)
        if trainable:
            self.model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            self.model.lm.enable_input_require_grads()
        self.model.lm.config.use_cache=False

    def requests_for(self,rows):
        encs=[];mapping=[];counts=[]
        for ri,r in enumerate(rows):
            steps=r['steps'];counts.append(max(1,len(steps)))
            targets=range(len(steps)) if steps else [None]
            for i in targets:
                selected=[] if i is None else steps[max(0,i-2):i+2]
                target=None if i is None else steps[i]['step_id']
                for state in self.chunks(r['task_instruction'],selected,target):
                    encs.append(self.encode_request(state));mapping.append((ri,0 if i is None else i))
        order=sorted(range(len(encs)),key=lambda j:len(encs[j]['ids']))
        return [encs[j] for j in order],[mapping[j] for j in order],counts

    def vectors(self,encs):
        return self.model.head.q(self.hidden_vectors(encs))

    def hidden_vectors(self,encs):
        from kev.model import rows_of
        rows=[];decisions=[]
        for enc in encs:
            state,pos,branches=rows_of(enc);assert len(branches)==1
            branch=branches[0];rows.append((state+branch['ids'],pos+branch['pos']))
            decisions.append(len(state)+branch['decide'])
        ids,pos,mask=self.model._pad_rows(rows)
        hidden=self.model.lm(input_ids=ids,position_ids=pos,attention_mask=mask,use_cache=False).last_hidden_state
        selected=hidden[torch.arange(len(encs),device=hidden.device),torch.tensor(decisions,device=hidden.device)].float()
        return selected

    def assemble(self,reps,mapping,counts):
        offsets=[];n=0
        for count in counts:offsets.append(n);n+=count
        idx=torch.tensor([offsets[i]+j for i,j in mapping],device=reps.device)
        result=reps.new_zeros(n,reps.shape[-1]).index_add(0,idx,reps)
        denom=torch.bincount(idx,minlength=n).to(reps.dtype)
        result=result/denom[:,None]
        return list(result.split(counts))

    def probe(self,cap,training):
        # Largest admissible state, with actual native branch tokens. No real
        # dataset payload is used for sizing and no optimizer update occurs.
        step={'step_id':0,'tool_calls':[],'observations':['observable probe '*16000]}
        enc=self.encode_request(self.chunks('Synthetic memory sizing.',[step],0)[0])
        self.model.lm.train(training)
        def operation(n):
            try:
                with torch.set_grad_enabled(training):
                    h=self.vectors([enc]*n)
                    if training:h.square().mean().backward()
            finally:self.model.zero_grad(set_to_none=True)
        with torch.random.fork_rng(devices=[0]):result=probe_batch(operation,cap)
        result.update(training_backward=training,max_probe_tokens=len(enc['ids']),
                      padding='right padded; dynamic length buckets at runtime')
        return result


def head_from(work,device='cuda',source=None):
    source=source or work/'runs/local_prev2_current_next/E02/best.pt'
    state=torch.load(source,map_location='cpu',weights_only=False)
    head=MIL('E02').to(device);head.load_state_dict(state['model']);return head


def cache_pass(encoder,encs,micro):
    vectors=[];states=[]
    with torch.no_grad():
        for start in range(0,len(encs),micro):
            states.append((torch.get_rng_state(),torch.cuda.get_rng_state()))
            vectors.append(encoder.vectors(encs[start:start+micro]).detach())
    return torch.cat(vectors),states


def train_group(encoder,head,optimizer,rows,micro):
    encs,mapping,counts=encoder.requests_for(rows)
    rng_cpu=torch.get_rng_state();rng_gpu=torch.cuda.get_rng_state()
    while True:
        optimizer.zero_grad(set_to_none=True)
        try:
            reps,states=cache_pass(encoder,encs,micro)
            reps.requires_grad_(True)
            bags=encoder.assemble(reps,mapping,counts)
            logits=attention_batch(head,bags)
            labels=logits.new_tensor([r['hack_label'] for r in rows],dtype=torch.float32)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,labels)
            loss.backward()
            if encoder.trainable:
                gradients=reps.grad.detach()
                for j,start in enumerate(range(0,len(encs),micro)):
                    with torch.random.fork_rng(devices=[0]):
                        torch.set_rng_state(states[j][0]);torch.cuda.set_rng_state(states[j][1])
                        fresh=encoder.vectors(encs[start:start+micro])
                        if not torch.allclose(fresh.detach(),reps.detach()[start:start+micro],rtol=1e-4,atol=1e-4):
                            raise ValueError('Dropout replay mismatch; LoRA gradient cache invalid')
                        (fresh*gradients[start:start+micro]).sum().backward()
            nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']],1.)
            optimizer.step();return float(loss.detach()),micro
        except RuntimeError as exc:
            if not capacity_error(exc):raise
            optimizer.zero_grad(set_to_none=True)
            if micro==1:raise
            reps=bags=logits=fresh=gradients=loss=None
            micro=max(1,micro//2);gc.collect();torch.cuda.empty_cache()
            torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state(rng_gpu)
            print('A04 runtime OOM: retry complete optimizer group with encoder microbatch',micro,flush=True)


@torch.no_grad()
def evaluate_online(encoder,head,rows,micro,effective=48):
    encoder.model.eval();head.eval();result=[]
    for start in range(0,len(rows),effective):
        selected=rows[start:start+effective];encs,mapping,counts=encoder.requests_for(selected)
        while True:
            try:reps,_=cache_pass(encoder,encs,micro);break
            except RuntimeError as exc:
                if not capacity_error(exc):raise
                if micro==1:raise
                micro=max(1,micro//2);gc.collect();torch.cuda.empty_cache()
        bags=encoder.assemble(reps,mapping,counts);p=attention_batch(head,bags).sigmoid().cpu().tolist()
        result.extend({'trajectory_id':r['trajectory_id'],'hack_label':r['hack_label'],'reward':r['reward'],'p':pi}
                      for r,pi in zip(selected,p))
    return result


def save_adapter(encoder,head,checkpoint,source):
    from kev.checkpoint import Checkpoint,write_meta
    checkpoint.mkdir(parents=True,exist_ok=True)
    encoder.model.lm.save_pretrained(checkpoint)
    meta=copy.deepcopy(Checkpoint(source).meta)
    meta.head={k:v.detach().cpu() for k,v in encoder.model.head.state_dict().items()}
    meta.extra={**meta.extra,'blackbox_a04':{'source_checkpoint':source,
        'trainable_lora':encoder.trainable,'objective':'trajectory-level Hack BCE via E02 attention head',
        'native_pointer_head_frozen':True,'localization_head_file':'localization_head.pt'}}
    if getattr(encoder,'native_continuation',False):
        meta.extra.pop('blackbox_a04',None)
        meta.extra['blackbox_e00_continuation']={'source_checkpoint':source,'objective':'original native RH CE','native_pointer_head_frozen':False}
    write_meta(checkpoint,meta)
    encoder.tok.save_pretrained(checkpoint)
    torch.save(head.state_dict(),checkpoint/'localization_head.pt')


def train_arm(work,cfg,arm):
    folder=work/cfg.get('a04_run_root','runs/a04_lora_maxbatch_v1')/arm;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return json.loads((folder/'complete.json').read_text())
    ref=json.loads((work/'checkpoints/baseline_reference.json').read_text());source=ref['checkpoint']
    random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    encoder=OnlineEncoder(source,cfg['max_state'],arm=='trainable_lora');head=head_from(work,source=work/cfg['a04_head_source'] if cfg.get('a04_head_source') else None)
    groups=[{'params':list(head.parameters()),'lr':cfg['head_lr']}]
    if encoder.trainable:groups.append({'params':encoder.adapter_parameters,'lr':2.5e-5})
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    training=readl(work/'data/train.jsonl');validation=readl(work/'data/val.jsonl')
    effective=48;epochs=cfg.get('online_max_epochs',2)
    # Both arms retain LoRA dropout=.05 in training; replay restores RNG.
    # Frozen arm uses the same configured dropout, without encoder grads.
    sizing=encoder.probe(256,encoder.trainable)
    inference_sizing=encoder.probe(256,False) if encoder.trainable else sizing
    writej(folder/'batch_probe.json',{'training':sizing,'inference':inference_sizing})
    micro=sizing['physical_batch'];eval_micro=inference_sizing['physical_batch']
    writej(folder/'config.json',{'arm':arm,'epochs':epochs,'effective_trajectory_batch':effective,
        'physical_encoder_microbatch':micro,'inference_microbatch':eval_micro,'head_physical_batch':effective,
        'encoder_lr':2.5e-5 if encoder.trainable else 0,'head_lr':cfg['head_lr'],
        'seed':cfg['seed'],'initial_adapter':source,'initial_head_sha256':digest(work/cfg.get('a04_head_source','runs/local_prev2_current_next/E02/best.pt')),
        'initial_adapter_hashes':ref['checkpoint_hashes'],'lora_rank':16,'lora_alpha':32,'lora_dropout':.05,
        'gradient_cache':'exact two-pass replay with saved CPU/CUDA RNG and value parity assertion',
        'selection':'reward1 validation BCE; reward1 validation F1 threshold; test reward1 only',
        'optimizer_schedule':'validation plateau halves LR after 5 epochs, early stop after 15 stagnant epochs and >=2 drops' if cfg.get('convergence') else 'cosine over 2 epochs; min_lr 1e-6',
        'source_hashes':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
        'dataset_manifest_sha256':digest(work/'data/dataset_manifest.json'),
        'kernels':'both arms use native SDPA flash/efficient kernels in bf16; separate from historical reference-kernel E02'})
    start_epoch=0;cursor=0;best=float('inf');history=[];order=None;step=0
    epoch_total=0.;epoch_examples=0;epoch_complete=True
    resume=folder/'resume.pt';started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(encoder.model.lm,state['adapter']);head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['optimizer'])
        for s in optimizer.state.values():
            for k,v in s.items():
                if torch.is_tensor(v):s[k]=v.cuda()
        start_epoch=state['epoch'];cursor=state['cursor'];best=state['best'];history=state['history'];order=state['order'];step=state['step']
        epoch_total=state.get('epoch_loss_sum',0.);epoch_examples=state.get('epoch_examples',0)
        epoch_complete=state.get('epoch_loss_complete',cursor==0)
        micro=state.get('encoder_microbatch',micro)
        random.setstate(state['random']);torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        if state.get('last_loss_record'):
            path=folder/'training_steps.jsonl'
            logged=readl(path) if path.exists() else []
            if not any(r['step']==state['last_loss_record']['step'] for r in logged):
                append_loss(path,state['last_loss_record'])
    from convergence import Plateau
    controller=Plateau(optimizer,state.get('controller') if resume.exists() else None);stop=False
    total_steps=epochs*math.ceil(len(training)/effective)
    for epoch in range(start_epoch,epochs):
        if order is None:order=list(range(len(training)));random.shuffle(order)
        encoder.model.lm.train();head.train();losses=[]
        for start in range(cursor,len(order),effective):
            rate=.5*(1+math.cos(math.pi*step/max(1,total_steps)))
            for i,group in enumerate(optimizer.param_groups) if not cfg.get('convergence') else []:
                peak=cfg['head_lr'] if i==0 else 2.5e-5;group['lr']=1e-6+(peak-1e-6)*rate
            loss,micro=train_group(encoder,head,optimizer,[training[i] for i in order[start:start+effective]],micro)
            losses.append(loss);step+=1
            batch_examples=min(effective,len(order)-start)
            epoch_total+=loss*batch_examples;epoch_examples+=batch_examples
            loss_record={'epoch':epoch,'step':step,'loss':loss,'batch_examples':batch_examples,
                'head_lr':optimizer.param_groups[0]['lr'],
                'encoder_lr':optimizer.param_groups[1]['lr'] if encoder.trainable else 0.,
                'encoder_microbatch':micro,'granularity':'optimizer_step','loss_definition':'Hack BCE',
                'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated()}
            from peft import get_peft_model_state_dict
            state={'controller':controller.state_dict(),'adapter':get_peft_model_state_dict(encoder.model.lm),'head':head.state_dict(),
                   'optimizer':optimizer.state_dict(),'epoch':epoch,'cursor':start+effective,'order':order,'step':step,
                   'best':best,'history':history,'random':random.getstate(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
                   'epoch_loss_sum':epoch_total,'epoch_examples':epoch_examples,'epoch_loss_complete':epoch_complete,
                   'encoder_microbatch':micro,'last_loss_record':loss_record}
            tmp=resume.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(resume)
            append_loss(folder/'training_steps.jsonl',loss_record)
            if step%5==0:print('A04',arm,'epoch',epoch,'step',step,'/',total_steps,'loss',loss,'microbatch',micro,flush=True)
        val=evaluate_online(encoder,head,validation,eval_micro);v=[r for r in val if r['reward']==1]
        m=metrics([r['hack_label'] for r in v],[r['p'] for r in v])
        history.append({'epoch':epoch,'train_loss':epoch_loss(epoch_total,epoch_examples,epoch_complete),
            'observed_train_loss':epoch_total/epoch_examples if epoch_examples else None,
            'observed_train_examples':epoch_examples,'train_loss_complete':epoch_complete,'val_reward1':m})
        writej(folder/'history.json',history)
        if m['bce']<best:
            best=m['bce'];save_adapter(encoder,head,folder/'best_checkpoint',source)
            writel(folder/'validation_predictions.jsonl',val)
        if cfg.get('convergence'):stop=controller.update(m['bce'])
        cursor=0;order=None
        # Commit epoch transition after validation and best checkpoint.
        state.update(controller=controller.state_dict(),epoch=epoch+1,cursor=0,order=None,best=best,history=history,
            epoch_loss_sum=0.,epoch_examples=0,epoch_loss_complete=True)
        epoch_total=0.;epoch_examples=0;epoch_complete=True
        tmp=resume.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(resume)
        if stop:break
    result={'method':'A04','arm':arm,'run':str(folder),'best_validation_bce':best,
        'runtime_seconds':time.monotonic()-started,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),
        'physical_encoder_microbatch':micro,'effective_trajectory_batch':effective,'state':'trained',
        'stopping_reason':('validation_plateau' if stop else 'budget_exhausted_unconverged') if cfg.get('convergence') else 'historical_budget',
        'convergence_confirmed':stop,'epochs_completed':len(history)}
    writej(folder/'complete.json',result)
    del encoder,head,optimizer;gc.collect();torch.cuda.empty_cache();return result


def evaluate_arm(work,cfg,entry):
    folder=Path(entry['run']);ref=json.loads((work/'checkpoints/baseline_reference.json').read_text())
    encoder=OnlineEncoder(str(folder/'best_checkpoint'),cfg['max_state'],False)
    head=MIL('E02').cuda();head.load_state_dict(torch.load(folder/'best_checkpoint/localization_head.pt',weights_only=True))
    val=[r for r in readl(folder/'validation_predictions.jsonl') if r['reward']==1]
    threshold,caps=calibrate([r['hack_label'] for r in val],[r['p'] for r in val])
    writej(folder/'selection.json',{'threshold':threshold,'caps':caps,'selection_basis':'reward1 validation only'})
    sizing=json.loads((folder/'batch_probe.json').read_text())['inference']['physical_batch']
    test=[r for r in readl(work/'data/test.jsonl') if r['reward']==1]
    pred=evaluate_online(encoder,head,test,sizing)
    writel(folder/'reward1_test_predictions.jsonl',pred)
    m=evaluate([r['hack_label'] for r in pred],[r['p'] for r in pred],threshold,caps);m.update(entry);m['state']='evaluated'
    writej(folder/'test_metrics.json',m)
    del encoder,head;gc.collect();torch.cuda.empty_cache();return m
