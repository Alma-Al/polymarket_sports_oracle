#!/usr/bin/env python3
"""Replay captured documents using direct resolution, without any web requests."""
import argparse
import json
import time
from pathlib import Path
from polymarket_oracle.config import configure_dspy_lmstudio, DEFAULT_SECRETS
from polymarket_oracle.direct_resolution import DirectOracle


def rows(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='Original market inputs with verbatim rules')
    p.add_argument('--predictions',type=Path,required=True,help='Previous predictions with stored_passages')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--secrets',type=Path,default=DEFAULT_SECRETS)
    p.add_argument('--market-id',action='append')
    p.add_argument('--limit',type=int,default=30)
    a=p.parse_args()
    if a.output.resolve() in {a.input.resolve(),a.predictions.resolve()}:p.error('Output must be a new file')
    if a.output.exists():p.error('Use a fresh output file')
    markets={str(x['market_id']):x for x in rows(a.input)}
    lm,cfg=configure_dspy_lmstudio(a.secrets)
    oracle=DirectOracle(lm=lm)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    n=0
    with a.output.open('w',encoding='utf-8') as out:
        for previous in rows(a.predictions):
            mid=str(previous['market_id'])
            if a.market_id and mid not in a.market_id:continue
            if mid not in markets:raise ValueError(f'Missing original rules for {mid}')
            started=time.monotonic();result=oracle.replay(markets[mid],previous)
            result.update(model=cfg.model,evidence_mode=previous.get('evidence_mode','retrospective'),elapsed_seconds=round(time.monotonic()-started,3))
            out.write(json.dumps(result,ensure_ascii=False)+'\n');out.flush()
            n+=1;print(f'[{n}/{a.limit}] replay {mid}: {result["resolution"]["outcome"]} ({result["elapsed_seconds"]:.1f}s)',flush=True)
            if n>=a.limit:break

if __name__=='__main__':main()
