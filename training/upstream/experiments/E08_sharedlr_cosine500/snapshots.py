"""Pin exact atomic resume inodes without stopping or modifying a live worker."""
from pathlib import Path
import os,json,fcntl,hashlib,time
root=Path(__file__).resolve().parent

def targets():return json.loads((root/'snapshot_policy.json').read_text())['iterations']
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def preserve(folder,expected=None):
 import torch
 target_steps=targets()
 if expected is not None and expected not in target_steps:return None
 resume=folder/'resume.pt'
 if not resume.exists():return None
 checkpoints=folder/'checkpoints';checkpoints.mkdir(exist_ok=True)
 with (checkpoints/'snapshot.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  pinned=checkpoints/f'.pinned-{os.getpid()}.pt';pinned.unlink(missing_ok=True)
  # resume.pt is replaced atomically: hardlink freezes its inode immediately.
  os.link(resume,pinned)
  try:
   state=torch.load(pinned,map_location='cpu',weights_only=False);iteration=state['state']['step']
   if iteration not in target_steps or (expected is not None and iteration!=expected):return None
   final=checkpoints/f'iter-{iteration:07d}';final.mkdir(exist_ok=True)
   destination=final/'resume.pt'
   if not destination.exists():os.link(pinned,destination)
   else:
    previous=torch.load(destination,map_location='cpu',weights_only=False)
    assert previous['state']['step']==iteration
   keys=('adapter','q','head','optimizer','random','cpu_rng','cuda_rng','data_sha256','protocol_sha256')
   assert all(k in state for k in keys)
   meta={'iteration':iteration,'complete_training_state':True,'weights':['LoRA','q','MIL'],
    'optimizer_rng_data_order_cursor_included':True,'protocol_sha256':state['protocol_sha256'],
    'data_sha256':state['data_sha256'],'resume_sha256':sha(destination),
    'initialization_reference':json.loads((root/'protocol.json').read_text())['published_checkpoint'],
    'selection':'prespecified saved iter; not validation-selected; no test triggered'}
   tmp=final/'checkpoint.json.tmp';tmp.write_text(json.dumps(meta,indent=2)+'\n');tmp.replace(final/'checkpoint.json')
   return iteration
  finally:pinned.unlink(missing_ok=True)

def watch():
 with (root/'snapshot_watcher.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  cfg=json.loads((root/'protocol.json').read_text())
  while True:
   summary={};done=True
   for arm in cfg['arms']:
    folder=root/'runs'/arm['name'];status=folder/'status.json'
    current=json.loads(status.read_text()).get('iteration',0) if status.exists() else 0
    complete=(folder/'training_complete.json').exists()
    missing=[i for i in targets() if not (folder/'checkpoints'/f'iter-{i:07d}'/'checkpoint.json').exists()]
    if current in missing:preserve(folder,current)
    missing=[i for i in targets() if not (folder/'checkpoints'/f'iter-{i:07d}'/'checkpoint.json').exists()]
    summary[arm['name']]={'current_iteration':current,'saved':[i for i in targets() if i not in missing],
     'missed':[i for i in missing if i<current],'pending':[i for i in missing if i>=current],
     'not_reached_before_stop':[i for i in missing if complete and i>current]}
    if missing and not complete:done=False
   tmp=root/'snapshot_status.json.tmp';tmp.write_text(json.dumps(summary,indent=2)+'\n');tmp.replace(root/'snapshot_status.json')
   if done:return
   time.sleep(1)
if __name__=='__main__':watch()
