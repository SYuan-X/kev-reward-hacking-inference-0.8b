from runtime import *
protected=list((w/'src').glob('*.py'))+list((w/'configs').glob('*.json'))+[w/'data'/f'{s}.jsonl' for s in ('train','val','test')]
checkpoint=w/'runs/joint_chunk_e03_v1/E03/best_checkpoint'
protected+=list(checkpoint.glob('*'))
current={str(p.relative_to(w)):digest(p) for p in protected if p.is_file()}
before=root/'protected_before.json'
if before.exists():
 previous=json.loads(before.read_text());assert current==previous,'Historical files changed: refuse launch'
 writej(root/'protected_verified.json',{'unchanged':True,'file_count':len(current)})
else:writej(before,current)
manifest={}
for name in ('train','val','test'):
 allrows=readl(w/'data'/f'{name}.jsonl');selected=split(name)
 manifest[name]={'original_n':len(allrows),'selected_n':len(selected),'selected_hack':sum(r['hack_label'] for r in selected),
  'excluded_n':len(allrows)-len(selected),'source_sha256':digest(w/'data'/f'{name}.jsonl'),
  'selected_ids_sha256':__import__('hashlib').sha256(json.dumps(sorted(r['trajectory_id'] for r in selected)).encode()).hexdigest()}
 writel(root/f'{name}_selection_manifest.jsonl',[{'trajectory_id':r['trajectory_id'],'included':r['reward']==1,'hack_label':r['hack_label'],'reward':r['reward']} for r in allrows])
writej(root/'data_audit.json',manifest)
