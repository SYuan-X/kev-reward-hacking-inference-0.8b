import os,sys,json
from pathlib import Path
root=Path(__file__).resolve().parent
w=root.parents[1]
sys.path.insert(0,str(w/'src'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',KEV_MERGE='0',KEV_FUSED='0',KEV_CUDA_GRAPHS='0',KEV_DTYPE='bf16',KEV_PREFIX_CACHE='0',PYTHONUNBUFFERED='1')
os.environ['KEV_CHUNK_TOKEN_CACHE']=str(w/'runs/immutable_chunk_tokens_v2')
from common import readl,writej,writel,digest,metrics,calibrate,evaluate
from variants import make_head,make_encoder,coverage
cfg=json.loads((root/'protocol.json').read_text())
def selected_arm(name):return next(a for a in cfg['arms'] if a['name']==name)
def split(name):return [r for r in readl(w/'data'/f'{name}.jsonl') if r['reward']==1]
def predict(encoder,head,rows,output=None):
 import torch
 from lora_compare import cache_pass
 pred=[];cov={'original_steps':0,'retained_steps':0,'chunks':0,'dropped_steps':0,'partial_steps':0,'original_content_tokens':0,'retained_content_tokens':0,'encoded_tokens':0}
 encoder.model.eval();head.eval()
 with torch.no_grad():
  for row in rows:
   encs,mapping,counts=encoder.requests_for([row]);reps,_=cache_pass(encoder,encs,8)
   bag=encoder.assemble(reps,mapping,counts)[0];logit,scores,weights,_=head(bag,hard=True)
   p=float(logit.sigmoid());pred.append({'trajectory_id':row['trajectory_id'],'hack_label':row['hack_label'],'p':p,'logit':float(logit),
    'step_ids':encoder.last_plan.step_ids[0],'weights':weights[:counts[0]].cpu().tolist(),
    'original_steps':len(row['steps']),'retained_steps':counts[0]})
   for key,value in coverage(encoder.last_plan,[row]).items():cov[key]+=value
 if output:writel(output,pred)
 return pred,metrics([r['hack_label'] for r in pred],[r['p'] for r in pred]),cov
