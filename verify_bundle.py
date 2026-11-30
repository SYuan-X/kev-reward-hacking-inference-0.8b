#!/usr/bin/env python3
"""Check offline model completeness and optional SHA256 without importing Torch."""
import argparse,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['kev08','all'],default='all');ap.add_argument('--sha256',action='store_true',help='Read every selected weight byte and compare remote-source SHA256');a=ap.parse_args();config=json.loads((ROOT/'models.json').read_text());names=list(config['models']) if a.model=='all' else [a.model];errors=[];total=0
    manifest=json.loads((ROOT/'MANIFEST.json').read_text()) if (ROOT/'MANIFEST.json').exists() else None
    for name in names:
        m=config['models'][name];base=ROOT/m['base'];ck=ROOT/m['checkpoint']
        required=[base/'config.json',base/'tokenizer.json',base/'model.safetensors.index.json']+[ck/n for n in ['adapter_config.json','adapter_model.safetensors','head.pt','localization_head.pt']]
        index=base/'model.safetensors.index.json'
        if index.exists():required += [base/n for n in sorted(set(json.loads(index.read_text())['weight_map'].values()))]
        for path in required:
            if not path.is_file():errors.append('Missing '+str(path.relative_to(ROOT)));continue
            total+=path.stat().st_size
            if manifest:
                info=manifest['files'].get(str(path.relative_to(ROOT)))
                if info and path.stat().st_size!=info['bytes']:errors.append('Size mismatch '+str(path.relative_to(ROOT)))
        print(name+': '+('CHECK FAILED' if errors else 'required files present'))
    if a.sha256:
        if not manifest:errors.append('MANIFEST.json is missing; cannot verify SHA256')
        else:
            selected_prefixes=[config['models'][name][part]+'/' for name in names for part in ['base','checkpoint']]
            files=[(name,info) for name,info in manifest['files'].items() if any(name.startswith(p) for p in selected_prefixes) or not name.startswith(('bases/','models/'))]
            for name,info in files:
                path=ROOT/name
                if not path.is_file() or sha(path)!=info['sha256']:errors.append('SHA256 mismatch '+name)
            print('SHA256 checked files:',len(files))
    print(json.dumps({'passed':not errors,'selected_models':names,'required_file_bytes':total,'errors':errors},indent=2));raise SystemExit(bool(errors))
if __name__=='__main__':main()
