"""Published Kev LoRA + freshly initialized MIL heads, jointly trained."""
import copy,gc,json,math,random,shutil,time
from pathlib import Path
import torch
from torch import nn
from common import readl,writej,writel,digest,metrics,calibrate,evaluate
from lora_compare import OnlineEncoder,cache_pass
from mil import MIL
from losslog import append_loss
from maxbatch import capacity_error


def cosine_rates(step,total,peaks,floor=1e-6):
    progress=min(max(step,0)/max(1,total-1),1.)
    rate=.5*(1+math.cos(math.pi*progress))
    return [floor+(peak-floor)*rate for peak in peaks]


def head_outputs(head,bags,rows,hard=False):
    values=[];penalties=[]
    # Use the same audited per-bag aggregation in train and evaluation,
    # including original chronological positions for E05.
    for bag,row in zip(bags,rows):
        positions=bag.new_tensor([s['original_position'] for s in row['steps']] or [0])
        logit,_,_,penalty=head(bag,positions,hard=hard)
        values.append(logit);penalties.append(penalty)
    return torch.stack(values),torch.stack(penalties)


def joint_group(encoder,head,optimizer,rows,micro,sparsity):
    encs,mapping,counts=encoder.requests_for(rows)
    cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state()
    while True:
        optimizer.zero_grad(set_to_none=True)
        reps=bags=logits=penalty=loss=gradients=fresh=None
        try:
            reps,states=cache_pass(encoder,encs,micro);reps.requires_grad_(True)
            bags=encoder.assemble(reps,mapping,counts)
            logits,penalty=head_outputs(head,bags,rows,hard=False)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,logits.new_tensor([r['hack_label'] for r in rows]))
            if head.method=='E03':loss=loss+sparsity*penalty.mean()
            loss.backward();gradients=reps.grad.detach()
            for j,start in enumerate(range(0,len(encs),micro)):
                a,b=encoder.vector_slice(encs,start,start+micro) if hasattr(encoder,'vector_slice') else (start,start+micro)
                with torch.random.fork_rng(devices=[0]):
                    torch.set_rng_state(states[j][0]);torch.cuda.set_rng_state(states[j][1])
                    fresh=encoder.vectors(encs[start:start+micro])
                    if not torch.allclose(fresh.detach(),reps.detach()[a:b],rtol=1e-4,atol=1e-4):raise ValueError('Joint dropout replay mismatch')
                    (fresh*gradients[a:b]).sum().backward()
            grad_norm=nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']],1.,error_if_nonfinite=True)
            if not bool(torch.isfinite(loss)):raise ValueError('Non-finite trajectory loss; optimizer update refused')
            if hasattr(encoder,'chunk_budget'):
                encoder.last_group_stats={'gradient_norm':float(grad_norm),'logical_chunk_rows':len(encs),
                    'forward_calls':len(states),'replay_calls':len(states),'original_steps':sum(len(r['steps']) for r in rows),
                    'logical_encoded_tokens':sum(len(e['ids']) for e in encs)}
            optimizer.step();return float(loss.detach()),micro
        except RuntimeError as exc:
            if not capacity_error(exc) or micro==1:raise
            optimizer.zero_grad(set_to_none=True);reps=bags=logits=penalty=loss=gradients=fresh=None
            gc.collect();torch.cuda.empty_cache();micro=max(1,micro//2)
            torch.set_rng_state(cpu);torch.cuda.set_rng_state(cuda)


@torch.no_grad()
def online_predictions(encoder,head,rows,micro,effective=48):
    encoder.model.eval();head.eval();out=[]
    for start in range(0,len(rows),effective):
        selected=rows[start:start+effective];encs,mapping,counts=encoder.requests_for(selected)
        while True:
            try:reps,_=cache_pass(encoder,encs,micro);break
            except RuntimeError as exc:
                if not capacity_error(exc) or micro==1:raise
                micro=max(1,micro//2);gc.collect();torch.cuda.empty_cache()
        bags=encoder.assemble(reps,mapping,counts);logits,_=head_outputs(head,bags,selected,hard=True)
        out.extend({'trajectory_id':r['trajectory_id'],'hack_label':r['hack_label'],'reward':r['reward'],'p':p} for r,p in zip(selected,logits.sigmoid().cpu().tolist()))
    return out


def save_joint(encoder,head,folder,source,provenance):
    from kev.checkpoint import Checkpoint,write_meta
    temp=folder.with_name(folder.name+'.tmp');backup=folder.with_name(folder.name+'.old')
    if temp.exists():shutil.rmtree(temp)
    temp.mkdir(parents=True)
    encoder.model.lm.save_pretrained(temp);encoder.tok.save_pretrained(temp)
    meta=copy.deepcopy(Checkpoint(source).meta);meta.head={k:v.detach().cpu() for k,v in encoder.model.head.state_dict().items()}
    meta.extra={**meta.extra,'joint_published':provenance};write_meta(temp,meta)
    torch.save(head.state_dict(),temp/'localization_head.pt');writej(temp/'joint_config.json',provenance)
    if backup.exists():shutil.rmtree(backup)
    if folder.exists():folder.rename(backup)
    temp.rename(folder)
    if backup.exists():shutil.rmtree(backup)


def test_checkpoint(encoder,head,folder,validation,test,micro,entry):
    val=[r for r in validation if r['reward']==1]
    threshold,caps=calibrate([r['hack_label'] for r in val],[r['p'] for r in val])
    writej(folder/'selection.json',{'threshold':threshold,'caps':caps,'selection_basis':'reward1 validation only','selected_before_test':True})
    pred=online_predictions(encoder,head,test,micro);assert len(pred)==1037
    writel(folder/'reward1_test_predictions.jsonl',pred)
    value=evaluate([r['hack_label'] for r in pred],[r['p'] for r in pred],threshold,caps)
    value.update(entry);value.update(training_mode=entry.get('training_mode','joint_published'),kind='saved_epoch')
    writej(folder/'test_metrics.json',value)


def train_joint(work,cfg,method,k=3):
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    name=method+('_k'+str(k) if method in ('E04','E05') else '')
    folder=work/cfg.get('run_root','runs/joint_published_v1')/name;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return json.loads((folder/'complete.json').read_text())
    source=cfg['published_checkpoint'];source_path=Path(source)
    hashes={name:digest(source_path/name) for name in ('adapter_config.json','adapter_model.safetensors','head.pt')}
    adapter=json.loads((source_path/'adapter_config.json').read_text())
    assert adapter['r']==16 and adapter['base_model_name_or_path']=='Qwen/Qwen3.5-0.8B-Base'
    seed=cfg['seed'];random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    if cfg.get('encoder')=='chunk':
        from chunk_encoder import ChunkOnlineEncoder
        encoder=ChunkOnlineEncoder(source,cfg['max_state'],True,cfg['chunk_token_budget'],cfg['step_pooling'])
    else:encoder=OnlineEncoder(source,cfg['max_state'],True)
    q_trainable=cfg.get('q_trainable',False)
    for p in encoder.model.head.q.parameters():p.requires_grad_(q_trainable)
    # Reset the RNG after loading so every fresh architecture is initialized
    # reproducibly without depending on loader internals or another arm.
    random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    from entmax_mil import make_head
    head=make_head(cfg,method,k).cuda()
    if not (folder/'initial_head.pt').exists():torch.save(head.state_dict(),folder/'initial_head.pt')
    provenance={'method':method,'k':k,'published_revision':cfg['published_revision'],'source_hashes':hashes,
        'head_initialization':'random from seed; no prior task-finetuned head or LoRA loaded',
        'seed':seed,'native_pointer_head_frozen':not q_trainable,'native_q_trainable':q_trainable,'lora_trainable':True,'configuration':cfg,
        'initial_head_sha256':digest(folder/'initial_head.pt'),'dataset_manifest_sha256':digest(work/'data/dataset_manifest.json')}
    writej(folder/'config.json',provenance)
    optimizer=torch.optim.AdamW([{'params':list(head.parameters())+(list(encoder.model.head.q.parameters()) if q_trainable else []),'lr':cfg['head_lr']},{'params':encoder.adapter_parameters,'lr':cfg['encoder_lr']}],weight_decay=cfg['weight_decay'])
    training=readl(work/'data/train.jsonl');validation=readl(work/'data/val.jsonl');test=[r for r in readl(work/'data/test.jsonl') if r['reward']==1]
    effective=cfg['effective_batch'];epochs=cfg['epochs'];total_steps=epochs*math.ceil(len(training)/effective)
    # Full GPU belongs to one joint worker. Backward and inference are probed
    # independently; runtime OOM retries the whole optimizer group.
    sizing=encoder.probe(256,True);inference=encoder.probe(256,False)
    micro=sizing['physical_batch'];eval_micro=inference['physical_batch'];writej(folder/'batch_probe.json',{'training':sizing,'inference':inference})
    state={};resume=folder/'resume.pt';history=[];epoch_start=0;cursor=0;order=None;step=0;total=0.;seen=0;best=float('inf')
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        set_peft_model_state_dict(encoder.model.lm,state['adapter']);head.load_state_dict(state['head']);
        if q_trainable:encoder.model.head.q.load_state_dict(state['q'])
        optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for key,value in values.items():
                if torch.is_tensor(value):values[key]=value.cuda()
        history=state['history'];epoch_start=state['epoch'];cursor=state['cursor'];order=state['order'];step=state['step'];total=state['total'];seen=state['seen'];best=state['best'];micro=state.get('micro',micro)
        random.setstate(state['random']);torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
    def commit(epoch,cursor,order):
        state={'adapter':get_peft_model_state_dict(encoder.model.lm),'head':head.state_dict(),'q':encoder.model.head.q.state_dict(),'optimizer':optimizer.state_dict(),
            'history':history,'epoch':epoch,'cursor':cursor,'order':order,'step':step,'total':total,'seen':seen,'best':best,'micro':micro,
            'random':random.getstate(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
        tmp=resume.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(resume)
    for epoch in range(epoch_start,epochs):
        if order is None:order=list(range(len(training)));random.shuffle(order)
        encoder.model.lm.train();head.train()
        for start in range(cursor,len(order),effective):
            rates=cosine_rates(step,total_steps,[cfg['head_lr'],cfg['encoder_lr']],cfg['min_lr'])
            for group,lr in zip(optimizer.param_groups,rates):group['lr']=lr
            rows=[training[i] for i in order[start:start+effective]]
            loss,micro=joint_group(encoder,head,optimizer,rows,micro,cfg['sparsity_weight']);step+=1;total+=loss*len(rows);seen+=len(rows)
            commit(epoch,start+effective,order)
            append_loss(folder/'training_steps.jsonl',{'epoch':epoch,'step':step,'loss':loss,'batch_examples':len(rows),'head_lr':rates[0],'encoder_lr':rates[1],'encoder_microbatch':micro})
            if step%5==0:print(name,'epoch',epoch+1,'step',step,'loss',loss,'head/LoRA LR',rates,flush=True)
        val=online_predictions(encoder,head,validation,eval_micro);v=[r for r in val if r['reward']==1]
        metric=metrics([r['hack_label'] for r in v],[r['p'] for r in v])
        history.append({'epoch':epoch,'train_loss':total/seen,'val_reward1':metric,'head_lr':optimizer.param_groups[0]['lr'],'encoder_lr':optimizer.param_groups[1]['lr']})
        writej(folder/'history.json',history)
        if metric['bce']<best:
            best=metric['bce'];save_joint(encoder,head,folder/'best_checkpoint',source,{**provenance,'epoch':epoch+1})
            writel(folder/'best_validation_predictions.jsonl',val)
        if (epoch+1)%20==0 or epoch+1==epochs:
            checkpoint=folder/'checkpoints'/('epoch-'+str(epoch+1).zfill(5))
            save_joint(encoder,head,checkpoint,source,{**provenance,'epoch':epoch+1});writel(checkpoint/'validation_predictions.jsonl',val)
            test_checkpoint(encoder,head,checkpoint,val,test,eval_micro,{'method':method,'k':k,'epoch':epoch+1,'training_mode':'joint_qtrain' if q_trainable else 'joint_published'})
        total=0.;seen=0;order=None;cursor=0;commit(epoch+1,0,None)
    # Also evaluate the validation-selected best, independently of the
    # regular 20-epoch diagnostic snapshots. No test score chooses weights.
    best_folder=folder/'best_checkpoint'
    if not (best_folder/'test_metrics.json').exists():
        from peft.utils.save_and_load import load_peft_weights
        set_peft_model_state_dict(encoder.model.lm,load_peft_weights(str(best_folder),device='cpu'))
        head.load_state_dict(torch.load(best_folder/'localization_head.pt',map_location='cpu',weights_only=True))
        if q_trainable:
            from kev.checkpoint import Checkpoint
            encoder.model.head.load_state_dict(Checkpoint(str(best_folder)).meta.head)
        selected_epoch=json.loads((best_folder/'joint_config.json').read_text())['epoch']
        selected_validation=readl(folder/'best_validation_predictions.jsonl')
        test_checkpoint(encoder,head,best_folder,selected_validation,test,eval_micro,{'method':method,'k':k,'epoch':selected_epoch,'validation_selected_best':True,'training_mode':'joint_qtrain' if q_trainable else 'joint_published'})
    result={'method':method,'k':k,'epochs_completed':len(history),'best_validation_bce':best,'state':'complete','training_mode':'joint_published'}
    writej(folder/'complete.json',result)
    del optimizer,encoder,head;gc.collect();torch.cuda.empty_cache();return result
