"""Disposable real-gradient smoke test for single-group cosine500 training."""
from runtime import *
import torch,random,copy
from shared_lr import learning_rate,make_optimizer
from joint_published import joint_group

def main():
 torch.set_num_threads(2)
 schedule=[learning_rate(i,cfg) for i in range(cfg['max_updates'])]
 assert abs(schedule[0]-1e-4)<1e-12 and abs(schedule[-1]-1e-6)<1e-12
 assert all(a>=b for a,b in zip(schedule,schedule[1:]))
 assert learning_rate(800,cfg)==schedule[-1]
 train=split('train');assert len(train)==5127 and len(split('val'))==1035 and len(split('test'))==1037
 random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);encoder=make_encoder(cfg['published_checkpoint'],'chunk')
 for p in encoder.model.head.q.parameters():p.requires_grad_(True)
 sample=[train[0],train[1]];initial=None;results=[]
 for arm in cfg['arms']:
  torch.manual_seed(cfg['seed']);head=make_head(arm['normalizer']).cuda()
  current={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
  if initial is None:initial=current
  else:assert all(torch.equal(current[k],initial[k]) for k in current)
  opt=make_optimizer(encoder,head,cfg);assert len(opt.param_groups)==1
  expected={id(p) for p in list(head.parameters())+list(encoder.model.head.q.parameters())+encoder.adapter_parameters if p.requires_grad}
  assert {id(p) for p in opt.param_groups[0]['params']}==expected
  encoder.model.lm.train();head.train()
  frozen=next(p for p in encoder.model.lm.parameters() if not p.requires_grad);before=frozen.detach().clone()
  loss,micro=joint_group(encoder,head,opt,sample,2,0.)
  assert torch.equal(frozen,before)
  lora_grad=sum(float(p.grad.abs().sum()) for p in encoder.adapter_parameters if p.grad is not None)
  q_grad=sum(float(p.grad.abs().sum()) for p in encoder.model.head.q.parameters() if p.grad is not None)
  assert lora_grad>0 and q_grad>0
  # AdamW state round-trip retains the single parameter group and true LR.
  state=opt.state_dict();opt2=make_optimizer(encoder,head,cfg);opt2.load_state_dict(state)
  assert len(opt2.param_groups)==1 and opt2.param_groups[0]['lr']==cfg['lr']
  results.append({'arm':arm['name'],'loss':loss,'optimizer_groups':1,'lr':opt.param_groups[0]['lr'],'lora_gradient_l1':lora_grad,'q_gradient_l1':q_grad,'backbone_unchanged':True,'replay_consistent':True})
  del opt,opt2,head
 writej(root/'smoke.json',{'passed':True,'disposable_updates_only':True,'same_head_initialization':True,'cosine_first':schedule[0],'cosine_middle':schedule[249],'cosine_last':schedule[-1],'schedule_monotone':True,'results':results})
if __name__=='__main__':main()
