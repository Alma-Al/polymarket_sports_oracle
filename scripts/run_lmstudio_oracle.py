#!/usr/bin/env python3
"""Run the hybrid oracle; retrospective live evidence by default."""
from __future__ import annotations
import argparse
import json
import os
import time
import traceback
from pathlib import Path
from polymarket_oracle.config import DEFAULT_SECRETS, PROJECT_ROOT, configure_dspy_lmstudio, load_search_config


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=PROJECT_ROOT/'data/model_inputs/train.jsonl')
    p.add_argument('--output', type=Path, default=PROJECT_ROOT/'outputs/hybrid_repaired/predictions.jsonl')
    p.add_argument('--audit-db', type=Path, default=None)
    p.add_argument('--errors', type=Path, default=None)
    p.add_argument('--secrets', type=Path, default=DEFAULT_SECRETS)
    p.add_argument('--limit', type=int, default=30)
    p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--market-id', action='append', help='Select specific market IDs (repeatable)')
    p.add_argument('--historical', action='store_true', help='Enforce frozen evidence cutoffs; default retrospective')
    p.add_argument('--archive-fallback', action='store_true', help='Allow Wayback when live retrieval fails in retrospective mode')
    p.add_argument('--cutoffs', type=Path, default=PROJECT_ROOT/'data/evidence_cutoffs.jsonl')
    p.add_argument('--query-budget', type=float, default=15)
    p.add_argument('--market-budget', type=float, default=45)
    p.add_argument('--fetch-workers', type=int, default=6)
    p.add_argument('--max-candidates', type=int, default=8)
    a = p.parse_args()
    if min(a.limit,a.top_k,a.fetch_workers,a.max_candidates,a.query_budget,a.market_budget) <= 0:
        p.error('Limits and budgets must be positive')
    a.audit_db = a.audit_db or a.output.with_name('retrieval_audit.sqlite3')
    a.errors = a.errors or a.output.with_name('errors.jsonl')
    for path in (a.output,a.audit_db,a.errors):
        path.parent.mkdir(parents=True,exist_ok=True)
    search = load_search_config(a.secrets)
    if search.serper_api_key:
        os.environ['SERPER_API_KEY'] = search.serper_api_key
    os.environ['ORACLE_MARKET_RETRIEVAL_BUDGET'] = str(a.market_budget)
    os.environ.setdefault('ORACLE_RELEVANCE_GATE','0')
    from polymarket_oracle import controlled_retrieval as cr
    from polymarket_oracle.fast_retrieval import FastControlledWebRetriever
    from polymarket_oracle.evidence_grounded_oracle import EvidenceGroundedOracle
    cr.SERPER_API_KEY = search.serper_api_key or None
    _, cfg = configure_dspy_lmstudio(a.secrets)
    mode = os.getenv('ORACLE_EVIDENCE_MODE','direct').lower()
    if mode not in {'direct','extracted'}: p.error('ORACLE_EVIDENCE_MODE must be direct or extracted')
    os.environ['ORACLE_EVIDENCE_MODE'] = mode
    retriever = FastControlledWebRetriever(audit_db=str(a.audit_db),search_provider=search.provider,
        searxng_url=search.searxng_url or None, enforce_cutoff=a.historical,
        archive_fallback=a.archive_fallback, allow_live_fallback=False,
        fetch_workers=a.fetch_workers,max_candidates=a.max_candidates,query_budget_s=a.query_budget,
        passage_chars=max(600,int(os.getenv('ORACLE_DIRECT_DOC_CHARS','3000'))-600) if mode=='direct' else 1800)
    if mode == 'direct':
        from polymarket_oracle.direct_resolution import DirectOracle
        oracle = DirectOracle(retriever,top_k=a.top_k,require_cutoff=a.historical)
    elif mode == 'extracted':
        oracle = EvidenceGroundedOracle(retriever,top_k_per_query=a.top_k,require_cutoff=a.historical)
    else:
        p.error('ORACLE_EVIDENCE_MODE must be direct or extracted')
    print(f'[pipeline] {mode} evidence',flush=True)
    print(f'[retriever] FastControlledWebRetriever; historical={a.historical}; archive_fallback={a.archive_fallback}; query_budget={a.query_budget}s; market_budget={a.market_budget}s',flush=True)
    cutoffs = {str(r['market_id']):r['evidence_cutoff'] for r in read_jsonl(a.cutoffs)} if a.historical else {}
    completed = {str(r['market_id']) for r in read_jsonl(a.output)} if a.output.exists() else set()
    processed = 0
    try:
        with a.output.open('a',encoding='utf-8') as sink:
            for market in read_jsonl(a.input):
                mid = str(market['market_id'])
                if mid in completed or (a.market_id and mid not in a.market_id):
                    continue
                started = time.monotonic()
                try:
                    inference = dict(market)
                    if a.historical:
                        inference['evidence_cutoff'] = cutoffs[mid]
                    else:
                        inference.pop('evidence_cutoff',None)
                    result = oracle.run(inference)
                    result.update(model=cfg.model,lm_base_url=cfg.base_url,fast_model=os.getenv('LM_STUDIO_FAST_MODEL') or cfg.model,
                                  evidence_mode='historical' if a.historical else 'retrospective',elapsed_seconds=round(time.monotonic()-started,3))
                    sink.write(json.dumps(result,ensure_ascii=False,sort_keys=True)+'\n'); sink.flush()
                    completed.add(mid)
                    status = 'resolved '+mid+': '+result['resolution']['outcome']
                except Exception as exc:
                    with a.errors.open('a',encoding='utf-8') as errors:
                        errors.write(json.dumps(dict(market_id=mid,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()),ensure_ascii=False)+'\n')
                    status = f'failed {mid}: {type(exc).__name__}: {exc}'
                processed += 1
                print(f'[{processed}/{a.limit}] {status} ({time.monotonic()-started:.1f}s)',flush=True)
                if processed >= a.limit:
                    break
    finally:
        retriever._pool.shutdown(wait=False,cancel_futures=True)
        retriever.audit_store.close()

if __name__ == '__main__':
    main()
