"""A single actual optimizer parameter group for all trainable modules."""
import math

def learning_rate(update,cfg):
 progress=min(max(update,0),cfg['lr_decay_updates']-1)/max(1,cfg['lr_decay_updates']-1)
 return cfg['min_lr']+(cfg['lr']-cfg['min_lr'])*.5*(1+math.cos(math.pi*progress))

def make_optimizer(encoder,head,cfg):
 import torch
 params=[p for p in head.parameters() if p.requires_grad]+[p for p in encoder.model.head.q.parameters() if p.requires_grad]+[p for p in encoder.adapter_parameters if p.requires_grad]
 assert len(params)==len({id(p) for p in params})
 return torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
