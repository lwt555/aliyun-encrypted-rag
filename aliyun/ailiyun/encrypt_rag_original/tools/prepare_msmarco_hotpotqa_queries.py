#!/usr/bin/env python3
"""Prepare 500-query samples + qrels for MS MARCO dev and HotpotQA test (CPU only, no corpus scan)."""
import os, json, csv, random

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SEED = 20261008
N = 500


def load_queries_jsonl(path):
    out = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out[str(d['_id'])] = d
    return out


def load_qrels(path):
    rel = {}
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if float(r['score']) > 0:
                rel.setdefault(str(r['query-id']), set()).add(str(r['corpus-id']))
    return rel


def prep(name, queries_path, qrels_path, qrel_subsets):
    rng = random.Random(SEED)
    rel = load_qrels(qrels_path)
    qbyid = load_queries_jsonl(queries_path)
    qids = sorted(set(rel) & set(qbyid))
    sample = rng.sample(qids, min(N, len(qids)))
    out_dir = os.path.join(BASE, 'datasets_fixed', f'{name}_prep')
    os.makedirs(os.path.join(out_dir, 'qrels'), exist_ok=True)
    json.dump([qbyid[q] for q in sample], open(os.path.join(out_dir, 'queries_500q.json'), 'w', encoding='utf-8'))
    rows = 0
    with open(os.path.join(out_dir, 'qrels', 'test_500q.tsv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t'); w.writerow(['query-id', 'corpus-id', 'score'])
        for q in sample:
            for c in sorted(rel[q]):
                w.writerow([q, c, 1]); rows += 1
    gold = set().union(*(rel[q] for q in sample))
    e_inv = sum(1.0 / len(rel[q]) for q in sample) / len(sample)
    info = {
        'name': name, 'queries_path': queries_path, 'qrels_path': qrels_path,
        'total_queries_with_qrels': len(qids), 'sampled': len(sample),
        'qrels_rows': rows, 'unique_gold_docs': len(gold),
        'E_1_over_R': e_inv, 'criterion1_upper_points': 100 * (1 - e_inv),
        'seed': SEED, 'qrel_subsets': qrel_subsets,
    }
    json.dump(info, open(os.path.join(out_dir, 'prep_info.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False, indent=2))


prep('msmarco', os.path.join(BASE, 'datasets', 'msmarco', 'queries.jsonl'),
     os.path.join(BASE, 'datasets', 'msmarco', 'qrels', 'dev.tsv'), ['dev.tsv'])
prep('hotpotqa', os.path.join(BASE, 'datasets', 'hotpotqa', 'queries.jsonl'),
     os.path.join(BASE, 'datasets', 'hotpotqa', 'qrels', 'test.tsv'), ['test.tsv'])
