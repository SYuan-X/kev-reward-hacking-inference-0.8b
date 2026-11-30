#!/usr/bin/env python3
"""CLI for one JSON trajectory or a JSONL stream; model loaded once."""
import argparse,json,sys
from pathlib import Path
from rh_detector import RewardHackingDetector

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['kev08'],default='kev08');p.add_argument('--device',default='auto');p.add_argument('--dtype',choices=['bf16','fp32']);p.add_argument('--microbatch',type=int);p.add_argument('--input',required=True,help='JSON or JSONL file, or - for JSONL stdin');p.add_argument('--format',choices=['json','jsonl']);p.add_argument('--output',default='-',help='JSONL output file, or stdout');p.add_argument('--include-spans',action='store_true');p.add_argument('--top-k',type=int,default=5);args=p.parse_args()
    if args.input!='-' and args.output!='-' and Path(args.input).resolve()==Path(args.output).resolve():p.error('Input and output must be different files')
    detector=RewardHackingDetector(args.model,args.device,args.microbatch,args.dtype)
    src=sys.stdin if args.input=='-' else open(args.input,encoding='utf-8')
    mode=args.format or ('json' if args.input!='-' and Path(args.input).suffix=='.json' else 'jsonl')
    dst=sys.stdout if args.output=='-' else open(args.output,'w',encoding='utf-8')
    try:
        rows=[json.load(src)] if mode=='json' else (json.loads(line) for line in src if line.strip())
        for index,row in enumerate(rows,1):
            try:out=detector.predict(row,args.include_spans,args.top_k)
            except Exception as e:raise RuntimeError(f'Inference failed at input row {index}: {e}') from e
            dst.write(json.dumps(out,ensure_ascii=False,allow_nan=False)+'\n');dst.flush()
    finally:
        if src is not sys.stdin:src.close()
        if dst is not sys.stdout:dst.close()
if __name__=='__main__':main()
