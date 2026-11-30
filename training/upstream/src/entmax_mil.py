"""Separate E03 Entmax-1.5 arm; legacy sigmoid E03 remains unchanged."""
import torch
from mil import MIL

class _Entmax15(torch.autograd.Function):
    @staticmethod
    def forward(ctx,scores):
        x=(scores-scores.max())/2
        ordered=x.sort(descending=True).values
        rho=torch.arange(1,len(x)+1,device=x.device,dtype=x.dtype)
        mean=ordered.cumsum(0)/rho;mean_sq=ordered.square().cumsum(0)/rho
        delta=(1-rho*(mean_sq-mean.square()))/rho
        tau=mean-delta.clamp_min(0).sqrt()
        support=(tau<=ordered).sum().clamp_min(1)
        p=(x-tau[support-1]).clamp_min(0).square()
        ctx.save_for_backward(p)
        return p
    @staticmethod
    def backward(ctx,gradient):
        p,=ctx.saved_tensors;root=p.sqrt()
        weighted=gradient*root
        return weighted-root*weighted.sum()/root.sum()

def entmax15(scores):
    """Entmax-1.5 with its support-aware analytic gradient (Peters et al. 2019).
    Reference: https://github.com/deep-spin/entmax/blob/master/entmax/activations.py
    """
    return _Entmax15.apply(scores)

class EntmaxMIL(MIL):
    def __init__(self,method='E03',dim=256,k=3):
        if method!='E03':raise ValueError('EntmaxMIL is the separately named E03 Entmax arm')
        super().__init__(method,dim,k)
        self.normalizer='entmax15'
    def forward(self,h,positions=None,hard=False):
        h=self.norm(h);scores=self.scorer(h).squeeze(-1)
        weights=entmax15(scores);z=(weights[:,None]*h).sum(0)
        # No mean-sigmoid gate regularizer: normalized L1 is constant.
        return self.classifier(z).squeeze(),scores,weights,h.new_zeros(())

def make_head(cfg,method,k=3):
    if method=='E05' and cfg.get('temporal_type')=='transformer':
        from temporal_transformer_mil import TemporalTransformerMIL
        return TemporalTransformerMIL(k=k,layers=cfg.get('temporal_layers',1),heads=cfg.get('temporal_heads',4),dropout=cfg.get('temporal_dropout',.1))
    return EntmaxMIL(method,k=k) if method=='E03' and cfg.get('e03_normalizer')=='entmax15' else MIL(method,k=k)
