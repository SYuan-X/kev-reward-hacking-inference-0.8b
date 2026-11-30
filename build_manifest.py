"""Rebuild source-file hashes; preserve original remote weight hashes as truth."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
source=json.loads((R/'reports/source_weight_hashes.json').read_text());files=source['files'].copy()
for p in sorted(R.rglob('*')):
    if not p.is_file():continue
    rel=p.relative_to(R)
    if rel.parts[0] in ['bases','models'] or '__pycache__' in rel.parts or p.name=='MANIFEST.json':continue
    if rel.parts[0]=='reports' and p.name not in ['source_weight_hashes.json','parity_check.json','model_comparison.json','validation_kev08_cuda.json']:continue
    files[str(rel)]={'bytes':p.stat().st_size,'sha256':digest(p)}
(R/'MANIFEST.json').write_text(json.dumps({'schema':1,'weight_hash_origin':'original remote snapshots and validation-selected checkpoints, calculated before download verification','files':files},indent=2))
print('Manifest entries:',len(files))
