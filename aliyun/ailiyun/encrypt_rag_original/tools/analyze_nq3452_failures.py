#!/usr/bin/env python3
"""Failure-cause analysis for the full NQ 3,452-query Complete run (CPU only)."""
import os, sys, json, csv, random
from collections import Counter, defaultdict
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE = os.path.abspath(os.path.join(ROOT, '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, BASE)
random.seed(20261008); np.random.seed(20261008)
from encrypted_retrieval.vector_cluster import VectorClusterManager

DATA = os.path.join(BASE, 'datasets_fixed', 'nq_full')
VEC = os.path.join(ROOT, 'temp_experiment_data_full')
RUN = os.path.join(BASE, 'experiment_prep', 'fixed_runs', 'nq_30k_3452q')

corpus = json.load(open(os.path.join(DATA, 'corpus_30k.json'), encoding='utf-8'))
queries = json.load(open(os.path.join(DATA, 'queries_3452.json'), encoding='utf-8'))
vecs = np.load(os.path.join(VEC, 'corpus_vectors_30k.npy')).astype(np.float32)
qvecs = np.load(os.path.join(VEC, 'query_vectors_3452.npy')).astype(np.float32)
chunk_ids = np.load(os.path.join(VEC, 'chunk_ids_30k.npy'), allow_pickle=True).tolist()
qrels = defaultdict(set)
for r in csv.DictReader(open(os.path.join(DATA, 'qrels', 'test_3452.tsv'), encoding='utf-8'), delimiter='\t'):
    if float(r.get('score', 1)) > 0:
        qrels[r['query-id']].add(r['corpus-id'])

t0 = __import__('time').time()
cluster = VectorClusterManager(max_cluster_size=5000, tree_depth=4, branching_factor=5)
cluster.cluster_vectors(vecs)
cluster.build_index(chunk_ids, [{'content': d.get('text', '')} for d in corpus])
doc2cluster = {}
cluster_sizes = Counter()
for e in cluster.index_data:
    cid = int(e.get('cluster_id')); vi = e.get('vector_index')
    if vi is not None:
        doc2cluster[chunk_ids[vi]] = cid; cluster_sizes[cid] += 1
leaf_nodes = cluster.get_leaf_clusters()
cluster_ids = list(getattr(cluster, 'cluster_id_list', [node.cluster_id for node in leaf_nodes.values()]))
print(f"rebuilt cluster in {__import__('time').time()-t0:.2f}s leaves={len(cluster_sizes)} sizes_min={min(cluster_sizes.values())} max={max(cluster_sizes.values())}", flush=True)

# plaintext top-5 clusters by cosine similarity (verified identical to CKKS on 500 queries)
centers = np.asarray(cluster.cluster_centers, dtype=np.float32)
cn = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
qn = qvecs / np.maximum(np.linalg.norm(qvecs, axis=1, keepdims=True), 1e-12)
sims = qn @ cn.T  # (3452, n_centers)
top5_idx = np.argsort(-sims, axis=1)[:, :5]
top5_ids = [[int(cluster_ids[j]) for j in row] for row in top5_idx]

per_query = {r['query_id']: r for r in csv.DictReader(open(os.path.join(RUN, 'per_query.csv'), encoding='utf-8'))}
assert len(per_query) == len(queries) == 3452

rows = []
cat = Counter()
for qi, q in enumerate(queries):
    qid = q['_id']; rel = qrels[qid]
    sel = top5_ids[qi]; sel_set = set(sel)
    sizes = [cluster_sizes.get(c, 0) for c in sel]
    pool = int(sum(sizes))
    rel_clusters = {doc2cluster.get(d) for d in rel}
    covered = {d for d in rel if doc2cluster.get(d) in sel_set}
    r = per_query[qid]
    hit30 = float(r['hit@30']) > 0
    rec200 = float(r['recall@200'])
    if hit30:
        cause = 'ok'
    elif any(d not in doc2cluster for d in rel):
        cause = 'gold_missing_in_corpus'
    elif rec200 == 0:
        cause = 'coarse_cluster_miss' if not (rel_clusters & sel_set) else 'in_selected_cluster_but_not_top200'
    else:
        cause = 'retrieved_in_top200_but_not_top30'
    cat['hit30' if hit30 else cause] += 1
    rows.append({
        'query_id': qid, 'n_rel': len(rel),
        'rel_clusters': ';'.join(str(x) for x in sorted(rel_clusters)),
        'top5_clusters': ';'.join(map(str, sel)),
        'candidate_pool_size': pool,
        'selected_cluster_sizes': ';'.join(map(str, sizes)),
        'candidate_recall_all_gold': len(covered) / len(rel) if rel else 0.0,
        'hit@30': float(r['hit@30']), 'recall@30': float(r['recall@30']), 'recall@200': rec200,
        'ndcg@50': float(r['ndcg@50']), 'map@200': float(r['map@200']),
        'retrieval_time_s': float(r['retrieval_time_s']),
        'failure_cause': '' if hit30 else cause,
    })

out_csv = os.path.join(RUN, 'failure_analysis_3452q.csv')
with open(out_csv, 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

pools = np.array([r['candidate_pool_size'] for r in rows], dtype=float)
by_R = {}
for Rv in sorted({r['n_rel'] for r in rows}):
    sub = [r for r in rows if r['n_rel'] == Rv]
    by_R[str(Rv)] = {
        'n_queries': len(sub),
        'hit@30': float(np.mean([r['hit@30'] for r in sub])),
        'recall@30': float(np.mean([r['recall@30'] for r in sub])),
        'recall@200': float(np.mean([r['recall@200'] for r in sub])),
        'ndcg@50': float(np.mean([r['ndcg@50'] for r in sub])),
        'map@200': float(np.mean([r['map@200'] for r in sub])),
        'coarse_cluster_miss': int(sum(r['failure_cause'] == 'coarse_cluster_miss' for r in sub)),
        'mean_candidate_recall_all_gold': float(np.mean([r['candidate_recall_all_gold'] for r in sub])),
    }
summary = {
    'n_queries': len(rows),
    'cluster_structure': {'n_leaves': len(cluster_sizes), 'size_min': int(min(cluster_sizes.values())),
                          'size_max': int(max(cluster_sizes.values())), 'size_mean': float(np.mean(list(cluster_sizes.values()))),
                          'size_median': float(np.median(list(cluster_sizes.values())))},
    'failure_categories': dict(cat),
    'failure_rates': {k: round(v / len(rows), 4) for k, v in cat.items()},
    'candidate_pool_size': {'min': int(pools.min()), 'p10': float(np.percentile(pools, 10)),
                            'median': float(np.median(pools)), 'mean': float(pools.mean()),
                            'p90': float(np.percentile(pools, 90)), 'max': int(pools.max())},
    'mean_candidate_recall_all_gold': float(np.mean([r['candidate_recall_all_gold'] for r in rows])),
    'queries_candidate_recall_zero': int(sum(r['candidate_recall_all_gold'] == 0 for r in rows)),
    'by_n_rel': by_R,
}
json.dump(summary, open(os.path.join(RUN, 'failure_analysis_3452q.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
print('WROTE', out_csv)
