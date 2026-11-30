"""Load a prespecified saved-iter model for later explicit evaluation."""
from runtime import *
import torch
from peft import set_peft_model_state_dict

def load(arm_name,iteration):
 arm=selected_arm(arm_name);folder=root/'runs'/arm_name/'checkpoints'/f'iter-{iteration:07d}'
 meta=json.loads((folder/'checkpoint.json').read_text());assert meta['iteration']==iteration
 assert digest(folder/'resume.pt')==meta['resume_sha256']
 state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
 assert state['state']['step']==iteration
 encoder=make_encoder(meta['initialization_reference'],arm['encoding'],False)
 set_peft_model_state_dict(encoder.model.lm,state['adapter']);encoder.model.head.q.load_state_dict(state['q'])
 head=make_head(arm['normalizer']).cuda();head.load_state_dict(state['head'])
 encoder.model.eval();head.eval()
 for p in list(encoder.model.lm.parameters())+list(encoder.model.head.parameters())+list(head.parameters()):p.requires_grad_(False)
 return encoder,head,meta
