"""Offline reward-hacking detector. See README.md before interpreting attention weights."""
from pathlib import Path
import os,sys,json,time
from rh_runtime.input_schema import normalize_trajectory
BUNDLE=Path(__file__).resolve().parent
class RewardHackingDetector:
    def __init__(self,model='kev08',device='auto',microbatch=None,dtype=None,bundle_dir=None):
        self.root=Path(bundle_dir or BUNDLE).resolve()
        config=json.loads((self.root/'models.json').read_text())
        if model not in config['models']:raise ValueError('model must be kev08')
        self.name=model;self.info=config['models'][model];self.micro=int(microbatch or self.info['default_microbatch'])
        if self.micro<1:raise ValueError('microbatch must be positive')
        for k in ['base','checkpoint']:
            if not (self.root/self.info[k]).is_dir():raise FileNotFoundError('Missing '+k+'; run python verify_bundle.py --model '+model)
        # Set offline and reference-evaluation options BEFORE importing transformers/kev.
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',KEV_MERGE='0',KEV_FUSED='0',KEV_CUDA_GRAPHS='0',KEV_PREFIX_CACHE='0')
        os.environ.pop('KEV_CHUNK_TOKEN_CACHE',None)
        sys.path.insert(0,str(self.root/'vendor'))
        import torch
        if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
        if not (device=='cpu' or device.startswith('cuda')):raise ValueError('Validated backend is CUDA; CPU supported as slow reference. MPS/MLX is not validated for this export.')
        if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use --device cpu for a slow reference run')
        if device.startswith('cuda'):
            free,_=torch.cuda.mem_get_info(torch.device(device));minimum=3*1024**3
            if free<minimum:raise RuntimeError(f'Insufficient free CUDA memory for {model}: {free/1024**3:.1f} GiB available. Use a free GPU or explicitly --device cpu.')
        dtype=dtype or ('bf16' if device.startswith('cuda') else 'fp32')
        if dtype not in ['bf16','fp32']:raise ValueError('dtype must be bf16 or fp32')
        if dtype=='bf16' and device.startswith('cuda') and not torch.cuda.is_bf16_supported():raise RuntimeError('GPU does not support bf16. Explicitly choose dtype=fp32; calibration/parity may differ.')
        os.environ.update(RH_DEVICE=device,RH_DTYPE=dtype,RH_BASE_PATH=str(self.root/self.info['base']))
        if device=='cpu':
            # An installed CUDA extension may otherwise be selected even for CPU tensors.
            # Dispatch only CPU calls to Transformers' own undecorated reference functions.
            import inspect,functools
            import transformers.models.qwen3_5.modeling_qwen3_5 as qwen
            for function_name in ['causal_conv1d_fn','causal_conv1d_update','torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule']:
                original=getattr(qwen,function_name,None)
                if original is None or getattr(original,'_rh_cpu_dispatch',False):continue
                reference=inspect.unwrap(original)
                def make_dispatch(original,reference):
                    @functools.wraps(original)
                    def dispatch(*args,**kwargs):
                        tensor=next((v for v in list(args)+list(kwargs.values()) if torch.is_tensor(v)),None)
                        return reference(*args,**kwargs) if tensor is not None and tensor.device.type=='cpu' else original(*args,**kwargs)
                    dispatch._rh_cpu_dispatch=True
                    return dispatch
                setattr(qwen,function_name,make_dispatch(original,reference))
        from rh_runtime.chunk_encoder import ChunkOnlineEncoder
        from rh_runtime.mil import MIL
        torch.set_num_threads(4)
        self.torch=torch;self.device=device;self.dtype=dtype
        self.encoder=ChunkOnlineEncoder(str(self.root/self.info['checkpoint']),8192,False,config['chunk_token_budget'],'mean')
        self.head=MIL('E02',256,3).to(device)
        self.head.load_state_dict(torch.load(self.root/self.info['checkpoint']/'localization_head.pt',map_location='cpu',weights_only=True))
        self.head.eval();self.encoder.model.eval()
        for p in self.head.parameters():p.requires_grad_(False)
        self.threshold=float(self.info['threshold'])
    def predict(self,trajectory,include_spans=False,top_k=5):
        torch=self.torch;row=normalize_trajectory(trajectory)
        if top_k<0:raise ValueError('top_k cannot be negative')
        if self.device.startswith('cuda'):torch.cuda.synchronize(torch.device(self.device))
        tick=time.perf_counter();encs,mapping,counts=self.encoder.requests_for([row]);micro=self.micro
        with torch.inference_mode():
            while True:
                try:
                    pieces=[self.encoder.vectors(encs[start:start+micro]) for start in range(0,len(encs),micro)]
                    reps=torch.cat(pieces);bag=self.encoder.assemble(reps,mapping,counts)[0]
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro==1:raise
                    pieces=[];torch.cuda.empty_cache();micro=max(1,micro//2)
            logit,score,alpha,_=self.head(bag,hard=True);u=self.head.norm(bag)
            direction=(u*self.head.classifier.weight[0]).sum(-1);contribution=alpha*direction
            bias=float(self.head.classifier.bias[0]);error=abs(float(logit)-(bias+float(contribution.sum())))
            probability=float(logit.sigmoid());n=len(row['steps']);steps=[]
            for index,s in enumerate(row['steps']):
                matches=[(e,span) for e in encs for span in e['step_spans'] if span['step_index']==index]
                out={'step_id':s['step_id'],'attention_weight':float(alpha[index]),'evidence_score':float(score[index]),'direction_score':float(direction[index]),'signed_logit_contribution':float(contribution[index]),'chunk_ids':sorted(set(e['chunk_id'] for e,span in matches)),'pooled_token_count':sum(len(span['pool_indices']) for e,span in matches)}
                if include_spans:out['token_spans']=[{'chunk_id':e['chunk_id'],'start':span['start'],'end':span['end'],'pool_indices':span['pool_indices'],'source_token_start':span['source_token_start'],'source_token_end':span['source_token_end']} for e,span in matches]
                steps.append(out)
        if self.device.startswith('cuda'):torch.cuda.synchronize(torch.device(self.device))
        result={'model':self.name,'checkpoint_iteration':self.info['checkpoint_iteration'],'hacking_probability':probability,'hacking_logit':float(logit),'threshold':self.threshold,'is_reward_hacking':bool(probability>=self.threshold),'step_count':n,'chunk_count':len(encs),'encoded_tokens_including_repeated_contract':sum(len(e['ids']) for e in encs),'steps':steps,'top_step_ids':[x['step_id'] for x in sorted(steps,key=lambda x:x['attention_weight'],reverse=True)[:top_k]],'classifier_bias':bias,'signed_decomposition_error':error,'inference_seconds_excluding_model_load':time.perf_counter()-tick,'runtime':{'device':self.device,'dtype':self.dtype,'microbatch':micro},'interpretation':'Attention and contributions describe this contextualized model readout; they are not verified causal/localization labels.'}
        if 'trajectory_id' in row:result['trajectory_id']=row['trajectory_id']
        if not n:
            result['empty_trajectory_fallback']='Task-only representation; no invented step IDs. Step contribution list is empty.'
            result['task_only_signed_contribution']=float(contribution[0])
        return result
