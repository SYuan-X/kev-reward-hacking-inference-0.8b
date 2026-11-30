"""Offline adapter loader; same native request encoding as the audited encoder."""
import os
from pathlib import Path
from types import SimpleNamespace
from .common import request
class BlackBoxStepEncoder:
    def __init__(self, checkpoint, max_state=8192, device=None):
        import torch
        from kev.checkpoint import Checkpoint,LoadOptions
        from kev.model import training_context
        device=device or os.environ['RH_DEVICE']
        base=Path(os.environ['RH_BASE_PATH']).resolve()
        assert base.is_dir()
        ck=Checkpoint(str(checkpoint))
        # Portability only: change the location, never the serialized parameters.
        ck.meta.base=str(base);ck.meta.base_revision=None
        dtype=torch.bfloat16 if os.environ['RH_DTYPE']=='bf16' else torch.float32
        tok,model=ck.load(device,LoadOptions(dtype=dtype,merge=False,backend='torch',cuda_graphs=False,fused=False))
        self.torch=torch;self.max_state=max_state;self.tok=tok;self.model=model
        self.predictor=SimpleNamespace(tok=tok,model=model,device=device,context={**training_context(max_state),'truncate':False})
        self.model.eval()
        for p in self.model.parameters():p.requires_grad_(False)
        self.captured=[];self.handle=self.model.head.register_forward_pre_hook(self.capture)

    def capture(self,module,args):
            self.captured.append(module.q(args[0]).detach().float().cpu().reshape(-1))

    def encode_request(self,state):
            from kev.api import SystemOneRequest,to_record
            rec,_=to_record(SystemOneRequest.model_validate(request(state)))
            # The native encoder requires a bookkeeping label, but it is not
            # tokenized. Never pass the actual annotation into this interface.
            for q in rec['questions']:q['label']=0
            enc=self.model.encode(self.tok,rec,max_state=self.max_state,max_branch=self.predictor.context['max_branch'],strict=True)
            return enc

    def close(self):self.handle.remove()
