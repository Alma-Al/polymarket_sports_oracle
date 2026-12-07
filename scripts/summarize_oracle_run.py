#!/usr/bin/env python3
"""Summarize oracle coverage, latency and optional exact-label accuracy (stdlib only)."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def read_rows(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def summarize(rows, labels=None):
    rows = list({str(r['market_id']): r for r in rows}.values())
    n = len(rows)
    answered = [r for r in rows if r['resolution']['outcome'] != 'ABSTAIN']
    times = [r['elapsed_seconds'] for r in rows if isinstance(r.get('elapsed_seconds'), (int, float))]
    failures = Counter(r['resolution'].get('abstain_reason') or 'Unspecified' for r in rows if r['resolution']['outcome'] == 'ABSTAIN')
    hosts = Counter(h for r in rows for h in r.get('retrieval_diagnostics', {}).get('unavailable_hosts', []))
    result = dict(completed=n, answered=len(answered), abstained=n-len(answered),
                  coverage=round(len(answered)/n,4) if n else None,
                  mean_seconds=round(statistics.mean(times),2) if times else None,
                  median_seconds=round(statistics.median(times),2) if times else None,
                  answered_with_verified_citations=sum(bool(r.get('citation_audit',{}).get('verified')) and bool(r.get('citation_audit',{}).get('cited_passage_ids')) for r in answered),
                  abstention_reasons=dict(failures), unavailable_hosts=dict(hosts))
    if labels is not None:
        matched=[r for r in rows if str(r['market_id']) in labels]
        selected=[r for r in matched if r['resolution']['outcome']!='ABSTAIN']
        correct=sum(r['resolution']['outcome']==labels[str(r['market_id'])] for r in selected)
        result.update(labeled_markets=len(matched), labeled_answered=len(selected), correct=correct,
                      wrong=len(selected)-correct, selective_accuracy=correct/len(selected) if selected else None,
                      correct_fraction_of_labeled=correct/len(matched) if matched else None)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions',type=Path)
    p.add_argument('--baseline',type=Path,help='Optional previous predictions JSONL; compare only shared market IDs')
    p.add_argument('--labels',type=Path,help='Optional labels JSONL containing market_id and exact outcome strings')
    p.add_argument('--label-field',default='label')
    a=p.parse_args()
    rows=read_rows(a.predictions)
    labels=None
    if a.labels:
        labels={str(r['market_id']):r[a.label_field] for r in read_rows(a.labels)}
        if not all(isinstance(v,str) for v in labels.values()):
            p.error('Label field must contain exact outcome strings')
    out={'current':summarize(rows,labels)}
    if a.baseline:
        base=read_rows(a.baseline)
        shared={str(r['market_id']) for r in rows}&{str(r['market_id']) for r in base}
        out['shared_market_comparison']={'n':len(shared), 'baseline':summarize([r for r in base if str(r['market_id']) in shared],labels), 'current':summarize([r for r in rows if str(r['market_id']) in shared],labels)}
    print(json.dumps(out,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
