import math
import torch
from torch import nn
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
