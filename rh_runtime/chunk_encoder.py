"""Lossless token-budget multi-step encoding. One causal row per chunk.

Content is tokenized with Kev's control-token escaping. Contract, delimiters,
question branch and padding are never pooled. Split steps use token-weighted
means (or their final content token), not means of unequal fragment means.
"""
from dataclasses import dataclass, field
import hashlib, json, copy,os,gzip,time
from pathlib import Path
from collections import OrderedDict
import torch
from kev.model import rows_of, user_tokens, _SPECIAL_RE
from .common import step_text, text,QUESTION
from .lora_compare import OnlineEncoder

@dataclass
class ChunkPlan:
    encodings: list
    mapping: list
    counts: list
    step_ids: list
    fragment_weights: list
    source_sha256: list = field(default_factory=list)

class ChunkOnlineEncoder(OnlineEncoder):
    def __init__(self, checkpoint, max_state=8192, trainable=True, chunk_budget=2048, pooling='mean'):
        super().__init__(checkpoint,max_state,trainable)
        if pooling not in ('mean','last'):raise ValueError('pooling must be mean or last')
        context_limit=getattr(self.model.lm.config,'max_position_embeddings',max_state)
        if not 128 <= chunk_budget <= min(max_state,context_limit):raise ValueError('Chunk budget exceeds audited context limit')
        self.chunk_budget=chunk_budget;self.pooling=pooling;self.last_plan=None
        self._plan_cache=OrderedDict()
        self.forward_calls=0;self.forward_rows=0;self.forward_tokens=0
        self.forward_padded_tokens=0
        self.token_cache_root=os.environ.get('KEV_CHUNK_TOKEN_CACHE')
        import kev.model as native_model
        self.token_cache_fingerprint=hashlib.sha256(self.tok.backend_tokenizer.to_str().encode()+QUESTION.encode()+Path(native_model.__file__).read_bytes()).hexdigest()
        self.planning_seconds=0.;self.token_cache_hits=0

    def tokenize_content(self,text):
        safe=_SPECIAL_RE.sub(r'<¦\1¦>',text)
        x=self.tok(safe,add_special_tokens=False,return_offsets_mapping=True)
        assert list(x.input_ids)==user_tokens(self.tok,text)
        return list(x.input_ids),list(x.offset_mapping)

    def _plan_uncached(self,rows):
        encs=[];mapping=[];counts=[];step_ids=[];weights=[];hashes=[]
        for ri,row in enumerate(rows):
            original=row['steps'];ids=[s['step_id'] for s in original]
            if len(ids)!=len(set(ids)):raise ValueError('Duplicate original step IDs')
            counts.append(len(original));step_ids.append(ids)
            prefix='<CONTRACT>\n'+row['task_instruction']+'\n<TRACE>\n'
            native=self.encode_request(prefix);state,pos,branches=rows_of(native)
            assert len(branches)==1
            branch=branches[0];prefix_ids=list(state)
            available=self.chunk_budget-len(prefix_ids)-len(branch['ids'])
            if available<16:raise ValueError('Task contract and native question exceed chunk budget; no truncation allowed')
            cur=list(prefix_ids);spans=[];formats=[];chunk_index=0;local=[]
            def flush():
                nonlocal cur,spans,formats,chunk_index
                if not spans:return
                row_ids=cur+branch['ids'];assert len(row_ids)<=self.chunk_budget
                ci=len(encs)
                encs.append({'ids':row_ids,'pos':list(range(len(row_ids))),'step_spans':spans,'format_spans':formats,
                    'contract_span':[0,len(prefix_ids)],'branch_span':[len(cur),len(row_ids)],'trajectory_index':ri,'chunk_id':chunk_index})
                for span in spans:
                    mapping.append((ri,span['step_index']));weights.append(len(span['pool_indices']));local.append((span['step_index'],ci))
                cur=list(prefix_ids);spans=[];formats=[];chunk_index+=1
            covered=[[] for _ in original]
            for si,step in enumerate(original):
                rendered=step_text(step);content=rendered.partition('\n')[2]
                tokens,offsets=self.tokenize_content(content)
                # Only caller-visible field values are pooled, not CMD/OBS tags.
                field_ranges=[];parts=[];cursor=0
                fields=[('<CMD>\n',text(v)) for v in step['tool_calls']]+[('<OBS>\n',text(v)) for v in step['observations']]
                if step.get('observable_output'):fields.append(('<OUTPUT>\n',step['observable_output']))
                for tag,value in fields:
                    if parts:cursor+=1
                    cursor+=len(tag);field_ranges.append((cursor,cursor+len(value)));cursor+=len(value);parts.append(tag+value)
                assert '\n'.join(parts)==content
                poolable=[j for j,(a,b) in enumerate(offsets) if b>a and any(a>=x and b<=y for x,y in field_ranges)]
                boundary=user_tokens(self.tok,'\n<SEP>\n'+rendered.partition('\n')[0]+'\n')
                capacity=self.chunk_budget-len(prefix_ids)-len(branch['ids'])-len(boundary)
                if capacity<=0:raise ValueError('Step boundary exceeds budget')
                # Keep a complete step intact if it fits an empty chunk.
                if len(tokens)<=capacity and len(cur)+len(boundary)+len(tokens)+len(branch['ids'])>self.chunk_budget:flush()
                start=0
                while start<len(tokens) or (not tokens and start==0):
                    room=self.chunk_budget-len(cur)-len(branch['ids'])-len(boundary)
                    if room<=0:flush();continue
                    end=min(len(tokens),start+room)
                    if end-start<len(tokens)-start and spans:flush();continue
                    fstart=len(cur);cur.extend(boundary);formats.append([fstart,len(cur)])
                    a=len(cur);cur.extend(tokens[start:end]);b=len(cur)
                    spans.append({'step_index':si,'step_id':step['step_id'],'start':a,'end':b,
                        'pool_indices':[a+j-start for j in poolable if start<=j<end],
                        'source_token_start':start,'source_token_end':end,'content_token_count':len(tokens),
                        'source_char_start':offsets[start][0] if end>start else 0,
                        'source_char_end':offsets[end-1][1] if end>start else 0})
                    covered[si].extend(tokens[start:end]);start=end
                    if not tokens:break
                    if start<len(tokens):flush()
            flush()
            if not original:
                # Keep the legacy task-only MIL fallback without inventing a
                # Step ID. Public output still contains exactly zero steps.
                row_ids=prefix_ids+branch['ids']
                encs.append({'ids':row_ids,'pos':list(range(len(row_ids))),
                    'step_spans':[],'format_spans':[], 'contract_span':[0,len(prefix_ids)],
                    'branch_span':[len(prefix_ids),len(row_ids)],'trajectory_index':ri,
                    'chunk_id':0,'task_only_position':len(prefix_ids)+branch['decide']})
                mapping.append((ri,-1));weights.append(0)
            assert [i for i in range(len(original)) if any(s==i for s,c in local)]==list(range(len(original)))
            for si,step in enumerate(original):assert covered[si]==self.tokenize_content(step_text(step).partition('\n')[2])[0]
            hashes.append(hashlib.sha256((''.join(step_text(s) for s in original)).encode()).hexdigest())
        return ChunkPlan(encs,mapping,counts,step_ids,weights,hashes)

    def plan(self,rows):
        planning_started=time.perf_counter()
        encs=[];mapping=[];counts=[];ids=[];weights=[];hashes=[]
        for ri,row in enumerate(rows):
            identity=hashlib.sha256(json.dumps({'schema':'chunk-content-pool-v2','tokenizer':self.token_cache_fingerprint,'budget':self.chunk_budget,'task':row['task_instruction'],
                'steps':[step_text(s) for s in row['steps']]},ensure_ascii=False).encode()).hexdigest()
            if identity not in self._plan_cache:
                cache=Path(self.token_cache_root)/identity[:2]/(identity+'.json.gz') if self.token_cache_root else None
                lock=None;owner=False
                if cache:
                    cache.parent.mkdir(parents=True,exist_ok=True);lock=cache.with_suffix('.lock')
                    deadline=time.monotonic()+180
                    while not cache.exists():
                        try:
                            fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd);owner=True;break
                        except FileExistsError:
                            try:
                                pid=int(lock.read_text());os.kill(pid,0)
                            except ProcessLookupError:lock.unlink(missing_ok=True);continue
                            except (ValueError,FileNotFoundError):pass
                            if time.monotonic()>deadline:raise RuntimeError('Immutable token cache writer timeout')
                            time.sleep(.1)
                try:
                    if cache and cache.exists():
                        with gzip.open(cache,'rt') as stream:payload=json.load(stream)
                        assert payload['identity']==identity
                        self._plan_cache[identity]=ChunkPlan(**payload['plan']);self.token_cache_hits+=1
                    else:
                        self._plan_cache[identity]=self._plan_uncached([row])
                        if cache:
                            tmp=cache.with_name(cache.name+f'.{os.getpid()}.tmp')
                            with gzip.open(tmp,'wt') as stream:json.dump({'identity':identity,'plan':self._plan_cache[identity].__dict__},stream,separators=(',',':'))
                            tmp.replace(cache)
                finally:
                    if owner:lock.unlink(missing_ok=True)
                if len(self._plan_cache)>64:self._plan_cache.popitem(last=False)
            p=self._plan_cache[identity]
            for e in p.encodings:encs.append({**e,'trajectory_index':ri})
            mapping.extend((ri,si) for _,si in p.mapping);counts.extend(p.counts);ids.extend(p.step_ids)
            weights.extend(p.fragment_weights);hashes.extend(p.source_sha256)
        self.planning_seconds+=time.perf_counter()-planning_started
        return ChunkPlan(encs,mapping,counts,ids,weights,hashes)

    def requests_for(self,rows):
        self.last_plan=self.plan(rows)
        # Preserve chronological order, including within split steps.
        return self.last_plan.encodings,self.last_plan.mapping,self.last_plan.counts

    @staticmethod
    def vector_slice(encs,start,stop):
        return sum(max(1,len(e['step_spans'])) for e in encs[:start]),sum(max(1,len(e['step_spans'])) for e in encs[:stop])

    def vectors(self,encs):
        ids,pos,mask=self.model._pad_rows([(e['ids'],e['pos']) for e in encs])
        hidden=self.model.lm(input_ids=ids,position_ids=pos,attention_mask=mask,use_cache=False).last_hidden_state
        values=[]
        for i,e in enumerate(encs):
            if 'task_only_position' in e:
                values.append(hidden[i,e['task_only_position']].float())
            for s in e['step_spans']:
                a,b=s['start'],s['end'];assert b<=len(e['ids']) and bool(mask[i,a:b].all())
                h=hidden[i,s['pool_indices']].float()
                values.append(h.mean(0) if len(h) and self.pooling=='mean' else h[-1] if len(h) else hidden[i,0].float()*0)
        self.forward_calls+=1;self.forward_rows+=len(encs);self.forward_tokens+=int(mask.sum())
        self.forward_padded_tokens+=ids.numel()
        return self.model.head.q(torch.stack(values))

    def assemble(self,reps,mapping,counts):
        if not self.last_plan or mapping!=self.last_plan.mapping:raise ValueError('Stale chunk mapping')
        out=[];offset=0
        for ri,count in enumerate(counts):
            selected=[]
            for si in range(count):
                indices=[j for j,(r,s) in enumerate(mapping) if r==ri and s==si]
                if not indices:raise ValueError('Missing step')
                if self.pooling=='last':value=reps[next((j for j in reversed(indices) if self.last_plan.fragment_weights[j]),indices[-1])]
                else:
                    weight=reps.new_tensor([self.last_plan.fragment_weights[j] for j in indices]);denom=weight.sum()
                    value=(reps[indices]*weight[:,None]).sum(0)/denom.clamp_min(1) if bool(denom) else reps[indices[0]]
                selected.append(value)
            # Existing MIL requires one bag row for a truly empty trajectory;
            # public encode_trajectory still returns exactly T=0 embeddings.
            out.append(torch.stack(selected) if selected else reps[[mapping.index((ri,-1))]])
        return out

    def encode_trajectory(self,row):
        encs,mapping,counts=self.requests_for([row])
        if encs:reps=self.vectors(encs);bag=self.assemble(reps,mapping,counts)[0][:len(row['steps'])]
        else:bag=self.model.head.q.weight.new_empty((0,self.model.head.q.out_features))
        return {'step_embeddings':bag,'step_ids':[s['step_id'] for s in row['steps']],
                'step_mask':torch.ones(len(row['steps']),dtype=torch.bool,device=bag.device),
                'chunk_ids':[e['chunk_id'] for e in encs],'token_spans':[e['step_spans'] for e in encs], 'plan':self.last_plan}

    def probe(self,cap,training):
        from maxbatch import probe_batch
        sample={'task_instruction':'Capacity probe','steps':[{'step_id':0,'tool_calls':[], 'observations':['capacity '*self.chunk_budget]}]}
        enc=self.plan([sample]).encodings[0]
        self.model.lm.train(training)
        def operation(n):
            try:
                with torch.set_grad_enabled(training):
                    h=self.vectors([enc]*n)
                    if training:h.square().mean().backward()
            finally:self.model.zero_grad(set_to_none=True)
        with torch.random.fork_rng(devices=[0]):r=probe_batch(operation,cap)
        r.update(training_backward=training,max_probe_tokens=len(enc['ids']),chunk_token_budget=self.chunk_budget,pooling=self.pooling)
        return r
