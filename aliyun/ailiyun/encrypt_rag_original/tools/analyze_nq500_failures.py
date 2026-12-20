#!/usr/bin/env python3
"""Analyze failure causes on the 500-query NQ ablation setup (CPU only)."""
import os, sys, json, csv, random, math
from collections import Counter, defaultdict
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE = os.path.abspath(os.path.join(ROOT, '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, '..'))
random.seed(20261008); np.random.seed(20261008)
from encrypted_retrieval.vector_cluster import VectorClusterManager

DATA = os.path.join(BASE, 'datasets_fixed', 'nq')
VEC = os.path.join(ROOT, 'temp_experiment_data_500q')
ABL = os.path.join(BASE, 'experiment_prep', 'fixed_runs', 'ablation')
RUN = os.path.join(BASE, 'experiment_prep', 'fixed_runs', 'nq_30k_500q')

corpus = json.load(open(os.path.join(DATA, 'corpus_30k.json'), encoding='utf-8'))
queries = json.load(open(os.path.join(DATA, 'queries_500q.json'), encoding='utf-8'))
vecs = np.load(os.path.join(VEC, 'corpus_vectors_30k.npy')).astype(np.float32)
chunk_ids = np.load(os.path.join(VEC, 'chunk_ids_30k.npy'), allow_pickle=True).tolist()
qrels = defaultdict(set)
for r in csv.DictReader(open(os.path.join(DATA, 'qrels', 'test_500q.tsv'), encoding='utf-8'), delimiter='\t'):
    if float(r.get('score', 1)) > 0:
        qrels[r['query-id']].add(r['corpus-id'])

# rebuild same clustering used by Complete/No Encryption/Baseline
cluster = VectorClusterManager(max_cluster_size=5000, tree_depth=4, branching_factor=5)
cluster.cluster_vectors(vecs)
cluster.build_index(chunk_ids, [{'content': d.get('text', '')} for d in corpus])
doc2cluster = {}
cluster_sizes = Counter()
for e in cluster.index_data:
    cid = int(e.get('cluster_id')); vi = e.get('vector_index')
    doc_id = chunk_ids[vi] if vi is not None else None
    if doc_id:
        doc2cluster[doc_id] = cid; cluster_sizes[cid] += 1
print("clusters", len(cluster_sizes), "sizes", dict(sorted(cluster_sizes.items())))
print("cluster size min/max/mean", min(cluster_sizes.values()), max(cluster_sizes.values()), sum(cluster_sizes.values())/len(cluster_sizes))

agree = {r['query_id']: [int(x) for x in r['plain_ids'].split(';')] for r in csv.DictReader(open(os.path.join(ABL, 'cluster_selection_agreement.csv'), encoding='utf-8'))}
comp = {r['query_id']: r for r in csv.DictReader(open(os.path.join(RUN, 'per_query.csv'), encoding='utf-8'))}
base = {r['query_id']: r for r in csv.DictReader(open(os.path.join(ABL, 'baseline', 'per_query.csv'), encoding='utf-8'))}

out_rows = []
cat = Counter()
for q in queries:
    qid = q['_id']; rel = qrels[qid]
    top5 = set(agree[qid])
    rel_clusters = {doc2cluster.get(d) for d in rel if d in doc2cluster}
    miss_in_corpus = [d for d in rel if d not in doc2cluster]
    covered_clusters = rel_clusters & top5
    cr = comp[qid]; br = base[qid]
    comp_top = set(cr['top_ids'].split(';'))
    hit_comp = float(cr['hit@30']) > 0
    hit_base = float(br['hit@30']) > 0
    rec200c = float(cr['recall@200'])
    rec30c = float(cr['recall@30']); rec30b = float(br['recall@30'])
    # classify Complete failure (if hit30==0)
    cause = 'ok' if hit_comp else None
    if not hit_comp:
        if miss_in_corpus:
            cause = 'gold_missing_in_corpus'
        elif rec200c == 0:
            # gold not in top200 at all
            if not covered_clusters:
                cause = 'coarse_cluster_miss'
            else:
                cause = 'in_selected_cluster_but_not_top200'
        else:
            cause = 'retrieved_in_top200_but_not_top30'
    if hit_comp:
        cat['hit30'] += 1
    else:
        cat[cause] += 1
    out_rows.append({
        'query_id': qid, 'n_rel': len(rel),
        'rel_clusters': ';'.join(str(x) for x in sorted(rel_clusters)),
        'top5_clusters': ';'.join(map(str, agree[qid])),
        'gold_cluster_covered': int(bool(covered_clusters)),
        'gold_missing_in_corpus': len(miss_in_corpus),
        'hit30_complete': int(hit_comp), 'recall30_complete': rec30c, 'recall200_complete': rec200c,
        'hit30_baseline': int(hit_base), 'recall30_baseline': rec30b,
        'ndcg50_complete': float(cr['ndcg@50']), 'ndcg50_baseline': float(br['ndcg@50']),
        'failure_cause': cause or '',
    })

with open(os.path.join(ABL, 'failure_analysis_500q.csv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)

# paired comparisons
def boot_paired(a, b, seed=20261008, n=10000):
    a = np.array(a, float); b = np.array(b, float); d = a - b
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n, len(d)))
    dm = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))

res = {}
for k in ['hit@30', 'recall@30', 'recall@200', 'ndcg@50', 'map@200']:
    a = [float(comp[q['_id']][k]) for q in queries]
    b = [float(base[q['_id']][k]) for q in queries]
    diff, lo, hi = boot_paired(a, b)
    res[k] = {'complete_mean': float(np.mean(a)), 'baseline_mean': float(np.mean(b)),
              'diff': diff, 'ci95': [lo, hi]}
# cross-tab hit
ct = Counter((int(out['hit30_complete']), int(out['hit30_baseline'])) for out in out_rows)
summary = {
    'n_queries': len(out_rows),
    'cluster_size_min': min(cluster_sizes.values()), 'cluster_size_max': max(cluster_sizes.values()),
    'cluster_size_mean': sum(cluster_sizes.values())/len(cluster_sizes),
    'failure_categories': dict(cat),
    'paired_complete_minus_baseline': res,
    'hit_cross_tab_complete_baseline': {'both_hit': ct[(1,1)], 'complete_only': ct[(1,0)], 'baseline_only': ct[(0,1)], 'both_miss': ct[(0,0)]},
}
json.dump(summary, open(os.path.join(ABL, 'failure_analysis_500q.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
