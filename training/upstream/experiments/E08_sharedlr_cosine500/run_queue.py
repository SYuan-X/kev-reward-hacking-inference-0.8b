"""Durable token-free local GPU queue; never starts historical workers."""
from runtime import *
import subprocess,time,fcntl
lock=(root/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if (root/'PAUSED.json').exists():raise SystemExit('Paused by user; explicit resume required')
active={};failed=[]
while True:
 for name,proc in list(active.items()):
  if proc.poll() is not None:
   if proc.returncode:failed.append(name)
   del active[name]
 for arm in cfg['arms']:
  name=arm['name'];folder=root/'runs'/name
  if name in active or name in failed or (folder/'failed.json').exists() or (folder/'training_complete.json').exists():continue
  if len(active)>=cfg['max_concurrent_workers']:break
  folder.mkdir(parents=True,exist_ok=True)
  log=(folder/'worker.log').open('a')
  active[name]=subprocess.Popen([sys.executable,str(root/'worker.py'),name],stdout=log,stderr=log);log.close()
 complete=[a['name'] for a in cfg['arms'] if (root/'runs'/a['name']/'training_complete.json').exists()]
 writej(root/'queue_status.json',{'active':list(active),'training_complete':complete,'failed':sorted(set(failed+[a['name'] for a in cfg['arms'] if (root/'runs'/a['name']/'failed.json').exists()]))})
 report_env={**os.environ,'PYTHONPATH':'/home/xsy/Research/kev/.venv/lib/python3.13/site-packages'}
 with (root/'report.log').open('a') as log:
  subprocess.run(['/tmp/kev-chunk-report-env/bin/python',str(root/'report.py')],env=report_env,stdout=log,stderr=log,check=True)
 if not active:break
 time.sleep(30)
if len(complete)==len(cfg['arms']):
 subprocess.run([sys.executable,str(root/'finalize.py')],check=True)
 subprocess.run([sys.executable,str(root/'compare.py')],check=True)
 subprocess.run([sys.executable,str(root/'audit.py')],check=True)
 subprocess.run(['/tmp/kev-chunk-report-env/bin/python',str(root/'report.py')],env=report_env,check=True)
 writej(root/'complete.json',{'training_and_test_complete':True,'report':'report/index.html'})
