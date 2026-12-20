#!/usr/bin/env python3
"""Compare plaintext vs CKKS coarse cluster selection on the 500-query NQ ablation setup."""
import os, sys, json, csv, random, time
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
BASE = os.path.abspath(os.path.join(ROOT, '..'))
sys.path.insert(0, os.path.join(ROOT, '..'))

from encrypted_retrieval.vector_cluster import VectorClusterManager
from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever
from encrypted_retrieval.he_manager import HEEncryptionManager

SEED = 20261008
random.seed(SEED); np.random.seed(SEED)
DATA_DIR = os.path.join(BASE, 'datasets_fixed', 'nq')
VEC_DIR = os.path.join(ROOT, 'temp_experiment_data_500q')
OUT_DIR = os.path.join(BASE, 'experiment_prep', 'fixed_runs', 'ablation')
os.makedirs(OUT_DIR, exist_ok=True)

corpus_list = json.load(open(os.path.join(DATA_DIR, 'corpus_30k.json'), encoding='utf-8'))
queries = json.load(open(os.path.join(DATA_DIR, 'queries_500q.json'), encoding='utf-8'))
vecs = np.load(os.path.join(VEC_DIR, 'corpus_vectors_30k.npy')).astype(np.float32)
qvecs = np.load(os.path.join(VEC_DIR, 'query_vectors_500q.npy')).astype(np.float32)
chunk_ids = np.load(os.path.join(VEC_DIR, 'chunk_ids_30k.npy'), allow_pickle=True).tolist()
doc_texts = [d.get('text', '') for d in corpus_list]

t0 = time.time()
cluster = VectorClusterManager(max_cluster_size=5000, tree_depth=4, branching_factor=5)
cluster.cluster_vectors(vecs)
cluster.build_index(chunk_ids, [{'content': t} for t in doc_texts])
print(f"cluster {time.time()-t0:.2f}s centroids={len(cluster.cluster_centers)}", flush=True)
# save centroids and sizes for diagnostics
np.save(os.path.join(OUT_DIR, 'cluster_centers_500q.npy'), np.asarray(cluster.cluster_centers, dtype=np.float32))
leaf_nodes = cluster.get_leaf_clusters()
cluster_ids = getattr(cluster, 'cluster_id_list', [node.cluster_id for node in leaf_nodes.values()])
sizes = {}
for entry in cluster.index_data:
    cid = int(entry.get('cluster_id')); sizes[cid] = sizes.get(cid, 0) + 1
print("cluster_ids", cluster_ids)
print("sizes", {k:sizes.get(k,0) for k in cluster_ids}, flush=True)

he = HEEncryptionManager()
pub = he.get_public_context()
enc_centroids = [he.encrypt_vector(c).serialize() for c in cluster.cluster_centers]
plain_tree = {'tree': cluster.hierarchical_tree, 'centroids': cluster.cluster_centers,
              'cluster_ids': cluster_ids, 'clusters': {}, 'index_data': cluster.index_data}
he_tree = {'tree': cluster.hierarchical_tree, 'centroids': enc_centroids, 'cluster_ids': cluster_ids,
           'clusters': {}, 'index_data': cluster.index_data}
plain_ret = EnhancedSecureRetriever(hierarchical_cluster_tree=plain_tree, weak_encryptor=None, aes_encryptor=None,
                                    client_reranker=None, cache_size=0, enable_async=False)
he_ret = EnhancedSecureRetriever(hierarchical_cluster_tree=he_tree, he_manager=he, public_context_bytes=pub,
                                 encrypted_centroids=enc_centroids, encrypted_super_centroids=[], super_to_sub={},
                                 aes_encryptor=None, client_reranker=None, cache_size=0, enable_async=False,
                                 use_cascade_search=False)

rows = []
exact = 0; overlap_sum = 0.0
t0 = time.time()
for i, q in enumerate(queries):
    iv = qvecs[i].astype(np.float32)
    p = plain_ret.coarse_search_tree(iv, top_k=5)
    eq = he.encrypt_vector(iv).serialize()
    h = he_ret.coarse_search_tree(eq, top_k=5)
    pid = [int(c) for c, _ in p]; hid = [int(c) for c, _ in h]
    same = pid == hid
    ov = len(set(pid) & set(hid))
    exact += int(same); overlap_sum += ov / len(pid)
    # rank displacement of plaintext ids in HE ranking
    pos = {c: j for j, c in enumerate(hid)}
    disp = [abs(j - pos.get(c, 99)) for j, c in enumerate(pid)]
    rows.append({'query_id': q['_id'], 'plain_ids': ';'.join(map(str, pid)), 'he_ids': ';'.join(map(str, hid)),
                 'exact': int(same), 'overlap_5': ov, 'max_disp': max(disp) if disp else 0})
    if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(queries):
        print(f"[{i+1}/{len(queries)}] exact={exact/(i+1):.4f} overlap={overlap_sum/(i+1)/5:.4f} ({time.time()-t0:.1f}s)", flush=True)
with open(os.path.join(OUT_DIR, 'cluster_selection_agreement.csv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
summary = {'n_queries': len(rows), 'exact_top5_match_rate': exact / len(rows), 'mean_overlap_5': overlap_sum / len(rows)}
json.dump(summary, open(os.path.join(OUT_DIR, 'cluster_selection_agreement.json'), 'w', encoding='utf-8'), indent=2)
print(summary, flush=True)
