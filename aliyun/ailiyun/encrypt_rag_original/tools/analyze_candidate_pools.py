#!/usr/bin/env python3
"""A2/C3 candidate-pool diagnostics for the NQ 500-query ablation setup (CPU only)."""
import os, sys, json, csv, random
from collections import Counter
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE = os.path.abspath(os.path.join(ROOT, '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, BASE + os.sep)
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

cluster = VectorClusterManager(max_cluster_size=5000, tree_depth=4, branching_factor=5)
cluster.cluster_vectors(vecs)
cluster.build_index(chunk_ids, [{'content': d.get('text', '')} for d in corpus])
doc2cluster = {}
cluster_sizes = Counter()
for e in cluster.index_data:
    cid = int(e.get('cluster_id')); vi = e.get('vector_index')
    if vi is not None:
        doc2cluster[chunk_ids[vi]] = cid; cluster_sizes[cid] += 1

# tree node statistics
ht = cluster.hierarchical_tree
nodes = getattr(ht, 'nodes', {}) if ht is not None else {}
leaf_nodes = [n for n in nodes.values() if getattr(n, 'is_leaf', False)]
internal_nodes = [n for n in nodes.values() if not getattr(n, 'is_leaf', False)]
cluster_meta = {
    'n_leaf_clusters': len(cluster_sizes),
    'n_nodes': len(nodes),
    'n_leaf_nodes': len(leaf_nodes),
    'n_internal_nodes': len(internal_nodes),
    'n_cluster_centers': len(cluster.cluster_centers),
    'cluster_sizes': {str(k): int(v) for k, v in sorted(cluster_sizes.items())},
    'size_min': int(min(cluster_sizes.values())),
    'size_max': int(max(cluster_sizes.values())),
    'size_mean': float(np.mean(list(cluster_sizes.values()))),
    'size_median': float(np.median(list(cluster_sizes.values()))),
}

agree = {r['query_id']: [int(x) for x in r['plain_ids'].split(';')] for r in csv.DictReader(open(os.path.join(ABL, 'cluster_selection_agreement.csv'), encoding='utf-8'))}
comp = {r['query_id']: r for r in csv.DictReader(open(os.path.join(RUN, 'per_query.csv'), encoding='utf-8'))}
qrels = {}
for r in csv.DictReader(open(os.path.join(DATA, 'qrels', 'test_500q.tsv'), encoding='utf-8'), delimiter='\t'):
    if float(r.get('score', 1)) > 0:
        qrels.setdefault(r['query-id'], set()).add(r['corpus-id'])

rows = []
for q in queries:
    qid = q['_id']
    sel = agree[qid]
    sizes = [cluster_sizes.get(c, 0) for c in sel]
    pool = int(sum(sizes))
    rel = qrels.get(qid, set())
    rel_clusters = {doc2cluster.get(d) for d in rel}
    # candidate coverage within selected cluster docs (assuming all docs of selected clusters are candidates)
    covered_rel = {d for d in rel if doc2cluster.get(d) in set(sel)}
    rows.append({
        'query_id': qid,
        'selected_clusters': ';'.join(map(str, sel)),
        'selected_cluster_sizes': ';'.join(map(str, sizes)),
        'candidate_pool_size': pool,
        'n_rel': len(rel),
        'n_rel_in_selected_clusters': len(covered_rel),
        'candidate_recall_all_gold': len(covered_rel) / len(rel) if rel else 0.0,
        'b_q_slot_200': min(200, pool),
        'n_results_returned': int(comp[qid]['n_results']),
        'retrieval_time_s': float(comp[qid]['retrieval_time_s']),
    })

out_csv = os.path.join(ABL, 'candidate_pool_stats_500q.csv')
with open(out_csv, 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
pools = np.array([r['candidate_pool_size'] for r in rows], dtype=float)
summary = {
    'n_queries': len(rows),
    'cluster_structure': cluster_meta,
    'candidate_pool_size': {
        'min': int(pools.min()), 'p10': float(np.percentile(pools, 10)),
        'median': float(np.median(pools)), 'mean': float(pools.mean()),
        'p90': float(np.percentile(pools, 90)), 'max': int(pools.max()),
    },
    'b_q_equals_200_all': bool(all(r['b_q_slot_200'] == 200 for r in rows)),
    'mean_candidate_recall_all_gold': float(np.mean([r['candidate_recall_all_gold'] for r in rows])),
    'queries_candidate_recall_zero': int(sum(1 for r in rows if r['candidate_recall_all_gold'] == 0)),
    'queries_candidate_recall_one': int(sum(1 for r in rows if r['candidate_recall_all_gold'] == 1.0)),
}
json.dump(summary, open(os.path.join(ABL, 'candidate_pool_stats_500q.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("wrote", out_csv)
