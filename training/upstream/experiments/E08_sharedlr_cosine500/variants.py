"""Independent E07 encoders/heads; shared historical modules are read only."""
import copy
import torch
from chunk_encoder import ChunkOnlineEncoder,ChunkPlan
from entmax_mil import EntmaxMIL
from mil import MIL
class MeanMIL(MIL):
 def __init__(self):
  super().__init__('E03',256,3)
  for p in self.scorer.parameters():p.requires_grad_(False)
 def forward(self,h,positions=None,hard=False):
  h=self.norm(h);scores=(h*self.classifier.weight[0]).sum(-1)
  weights=torch.ones_like(scores)/len(h)
  return self.classifier(h.mean(0)).squeeze(),scores,weights,h.new_tensor(0.)
def make_head(normalizer):
 return EntmaxMIL() if normalizer=='entmax15' else MIL('E02',256,3) if normalizer=='softmax' else MeanMIL()
class TruncatedEncoder(ChunkOnlineEncoder):
 def plan(self,rows):
  full=super().plan(rows);encs=[];mapping=[];counts=[];ids=[];weights=[]
  for ri,row in enumerate(rows):
   source=[e for e in full.encodings if e['trajectory_index']==ri]
   first=source[0];a=first['contract_span'][1];branch=first['ids'][first['branch_span'][0]:]
   tokens=list(first['ids'][:a]);spans=[];formats=[];seen=set();done=False
   for e in source:
    for span,fmt in zip(e['step_spans'],e['format_spans']):
     boundary=e['ids'][fmt[0]:fmt[1]] if span['step_index'] not in seen else []
     room=self.chunk_budget-len(tokens)-len(branch)-len(boundary)
     if room<=0:done=True;break
     content=e['ids'][span['start']:span['end']];take=min(room,len(content))
     if not take and content:done=True;break
     fs=len(tokens);tokens.extend(boundary);formats.append([fs,len(tokens)])
     start=len(tokens);tokens.extend(content[:take]);s=copy.deepcopy(span)
     s.update(start=start,end=len(tokens),pool_indices=[start+j-span['start'] for j in span['pool_indices'] if j<span['start']+take],source_token_end=span['source_token_start']+take)
     if take<len(content):
      _,offsets=self.tokenize_content(__import__('common').step_text(row['steps'][span['step_index']]).partition('\n')[2])
      s['source_char_end']=offsets[s['source_token_end']-1][1] if s['source_token_end'] else 0
     spans.append(s);seen.add(span['step_index'])
     if take<len(content):done=True;break
    if done:break
   retained=sorted(seen);remap={v:i for i,v in enumerate(retained)}
   for s in spans:s['step_index']=remap[s['step_index']]
   enc={**first,'ids':tokens+branch,'pos':list(range(len(tokens)+len(branch))),'step_spans':spans,'format_spans':formats,'branch_span':[len(tokens),len(tokens)+len(branch)],'chunk_id':0}
   if not spans:
    # Preserve original task-only fallback, including native decision position.
    native_offset=first.get('task_only_position',first['branch_span'][0])-first['branch_span'][0]
    enc['task_only_position']=len(tokens)+native_offset
    mapping.append((ri,-1));weights.append(0)
   else:
    for s in spans:mapping.append((ri,s['step_index']));weights.append(len(s['pool_indices']))
   encs.append(enc);counts.append(len(retained));ids.append([row['steps'][i]['step_id'] for i in retained])
  result=ChunkPlan(encs,mapping,counts,ids,weights,full.source_sha256)
  result.full_content_tokens=sum(s["end"]-s["start"] for e in full.encodings for s in e["step_spans"])
  return result
def make_encoder(checkpoint,encoding,trainable=True):
 return (TruncatedEncoder if encoding=='truncate' else ChunkOnlineEncoder)(checkpoint,8192,trainable,2048,'mean')
def coverage(plan,rows):
 spans=[s for e in plan.encodings for s in e['step_spans']]
 lengths={}
 for e in plan.encodings:
  for s in e['step_spans']:
   key=(e['trajectory_index'],s['step_index'])
   total,expected=lengths.get(key,(0,s['content_token_count']))
   lengths[key]=(total+s['source_token_end']-s['source_token_start'],expected)
 retained=sum(s['end']-s['start'] for s in spans)
 original=sum(len(r['steps']) for r in rows)
 return {'original_steps':original,'retained_steps':sum(plan.counts),'dropped_steps':original-sum(plan.counts),
  'chunks':len(plan.encodings),'partial_steps':sum(n<expected for n,expected in lengths.values()),
  'original_content_tokens':getattr(plan,'full_content_tokens',retained),'retained_content_tokens':retained,
  'encoded_tokens':sum(len(e['ids']) for e in plan.encodings)}
