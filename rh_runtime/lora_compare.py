import torch
from .encoder import BlackBoxStepEncoder
class OnlineEncoder(BlackBoxStepEncoder):
    def __init__(self,checkpoint,max_state,trainable):
            super().__init__(checkpoint,max_state)
            self.close() # Native readout hooks detach; use differentiable q directly.
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            # Loader must not merge away the existing adapter.
            params=[p for name,p in self.model.lm.named_parameters() if 'lora_' in name]
            if not params:raise ValueError('Existing LoRA was merged; require KEV_MERGE=0')
            self.adapter_parameters=params;self.trainable=trainable
            for p in params:p.requires_grad_(trainable)
            if trainable:
                self.model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
                self.model.lm.enable_input_require_grads()
            self.model.lm.config.use_cache=False
