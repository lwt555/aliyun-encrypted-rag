#!/usr/bin/env python3
"""Fixed-protocol retrieval evaluation on the recovered original VP-RAG implementation.

Differences from the legacy run_qrels_included_test.py:
- configurable corpus / queries / qrels / precomputed vectors (BGE-M3)
- Hit@30 and Recall@30 are truly truncated at 30 (legacy computed Recall over top-200)
- NDCG@50 on top-50; MAP with denominator = all relevant docs (reported @30 and @200)
- records per-query results, phase timings, mean/std and bootstrap 95% CI
- fixed seed for numpy / random
"""
import argparse, csv, json, math, os, random, sys, time
from collections import defaultdict
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=os.path.join(ROOT, '..', 'datasets_fixed', 'nq'))
    ap.add_argument('--vec-dir', default=os.path.join(ROOT, 'temp_experiment_data_500q'))
    ap.add_argument('--corpus-file', default='corpus_30k.json')
    ap.add_argument('--queries-file', default='queries_500q.json')
    ap.add_argument('--qrels-file', default=os.path.join('qrels', 'test_500q.tsv'))
    ap.add_argument('--vectors-file', default='corpus_vectors_30k.npy')
    ap.add_argument('--ids-file', default='chunk_ids_30k.npy')
    ap.add_argument('--query-vectors-file', default='query_vectors_500q.npy')
    ap.add_argument('--out-dir', default=os.path.join(ROOT, '..', 'experiment_prep', 'fixed_runs', 'nq_30k_500q'))
    ap.add_argument('--limit', type=int, default=0, help='run only first N queries (0=all)')
    ap.add_argument('--topk', type=int, default=200)
    ap.add_argument('--coarse', type=int, default=5)
    ap.add_argument('--max-cluster-size', type=int, default=5000)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--branch', type=int, default=5)
    ap.add_argument('--seed', type=int, default=20261008)
    ap.add_argument('--warmup', type=int, default=0)
    ap.add_argument('--resume', action='store_true', help='resume from existing per_query.csv in out-dir')
    ap.add_argument('--slot-budget', type=int, default=0,
                    help='if >0, truncate candidates per query to this B-slot budget before client reranking')
    return ap.parse_args()


def compute_metrics(rels, topk, cut30=30, cut50=50):
    rel = set(rels)
    top = list(topk)
    h = 1.0 if rel.intersection(top[:cut30]) else 0.0
    r30 = len(rel.intersection(top[:cut30])) / len(rel) if rel else 0.0
    r200 = len(rel.intersection(top)) / len(rel) if rel else 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(top[:cut50]) if d in rel)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), cut50)))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    def ap_at(k):
        if not rel: return 0.0
        hit = 0; ap = 0.0
        for i, d in enumerate(top[:k]):
            if d in rel:
                hit += 1
                ap += hit / (i + 1)
        return ap / len(rel)
    return {
        'hit@30': h, 'recall@30': r30, 'recall@200': r200,
        'ndcg@50': ndcg, 'map@30': ap_at(cut30), 'map@200': ap_at(len(top)),
    }


def bootstrap_ci(vals, n_boot=10000, seed=0):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0: return (0.0, 0.0)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.seed)
    except Exception:
        pass
    data_dir = os.path.abspath(args.data_dir)
    vec_dir = os.path.abspath(args.vec_dir)

    corpus_list = json.load(open(os.path.join(data_dir, args.corpus_file), encoding='utf-8'))
    corpus = {d['_id']: d for d in corpus_list}
    queries = json.load(open(os.path.join(data_dir, args.queries_file), encoding='utf-8'))
    if args.limit:
        queries = queries[:args.limit]
    qrels = defaultdict(set)
    with open(os.path.join(data_dir, args.qrels_file), encoding='utf-8') as f:
        rd = csv.DictReader(f, delimiter='\t')
        for r in rd:
            if float(r.get('score', 1)) > 0:
                qrels[r['query-id']].add(r['corpus-id'])
    test_vectors = np.load(os.path.join(vec_dir, args.vectors_file)).astype(np.float32)
    chunk_ids = np.load(os.path.join(vec_dir, args.ids_file), allow_pickle=True).tolist()
    qvecs = np.load(os.path.join(vec_dir, args.query_vectors_file)).astype(np.float32)
    assert len(test_vectors) == len(chunk_ids) == len(corpus_list), (len(test_vectors), len(chunk_ids), len(corpus_list))
    assert len(qvecs) >= len(queries)

    doc_texts = [corpus[cid].get('text', corpus[cid].get('content', '')) for cid in chunk_ids]
    print(f"loaded corpus={len(chunk_ids)} queries={len(queries)} vec_dim={test_vectors.shape[1]}", flush=True)

    from encrypted_retrieval.encryption import AESEncryptionManager
    from encrypted_retrieval.he_manager import HEEncryptionManager
    from encrypted_retrieval.vector_cluster import VectorClusterManager
    from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever
    from encrypted_retrieval.client_reranker import ClientSideReranker

    t0 = time.time()
    aes_encryptor = AESEncryptionManager(user_key="test_user_key_12345678")
    he_manager = HEEncryptionManager()
    public_context_bytes = he_manager.get_public_context()
    keygen_time = time.time() - t0
    print(f"keygen {keygen_time:.4f}s", flush=True)

    t0 = time.time()
    cluster = VectorClusterManager(
        max_cluster_size=args.max_cluster_size,
        tree_depth=args.depth,
        branching_factor=args.branch,
    )
    cluster.cluster_vectors(test_vectors)
    cluster_time = time.time() - t0
    t0 = time.time()
    text_info_list = [{'content': t} for t in doc_texts]
    cluster.build_index(chunk_ids, text_info_list)
    index_time = time.time() - t0
    t0 = time.time()
    encrypted_centroids = [he_manager.encrypt_vector(center).serialize() for center in cluster.cluster_centers]
    centroid_time = time.time() - t0
    n_leaves = len(cluster.get_leaf_clusters())
    print(f"cluster={cluster_time:.3f}s index={index_time:.3f}s centroid_he={centroid_time:.3f}s centroids={len(encrypted_centroids)} leaves={n_leaves}", flush=True)

    t0 = time.time()
    encrypted_text_info_list = [{'content': c} for c in aes_encryptor.encrypt_contents(doc_texts)]
    encrypted_vectors = []
    for vec in test_vectors:
        ct, tag = aes_encryptor.encrypt_vector(vec)
        encrypted_vectors.append({'ciphertext': ct, 'tag': tag})
    encrypted_index_data = []
    if cluster.index_data:
        for entry in cluster.index_data:
            e = entry.copy()
            vi = entry.get('vector_index')
            if vi is not None and vi < len(encrypted_vectors):
                e['encrypted_vector'] = encrypted_vectors[vi]
            encrypted_index_data.append(e)
    clusters_map = {}
    for entry in encrypted_index_data:
        cid = int(entry.get('cluster_id'))
        enc_id = entry.get('encrypted_content_id')
        vi = entry.get('vector_index')
        content = encrypted_text_info_list[vi].get('content', '') if vi is not None and vi < len(encrypted_text_info_list) else ''
        clusters_map.setdefault(cid, []).append({'chunk_id': enc_id, 'content': content})
    leaf_nodes = cluster.get_leaf_clusters()
    cluster_ids = getattr(cluster, 'cluster_id_list', [node.cluster_id for node in leaf_nodes.values()])
    hierarchical_tree = {
        'tree': cluster.hierarchical_tree,
        'centroids': encrypted_centroids,
        'original_centroids': cluster.cluster_centers,
        'cluster_ids': cluster_ids,
        'index_data': encrypted_index_data,
        'clusters': clusters_map,
        'encrypted_text_info_list': encrypted_text_info_list,
        'encrypted_vectors': encrypted_vectors,
    }
    client_reranker = ClientSideReranker(user_key="test_user_key_12345678", enable_keyword_matching=False)
    retriever = EnhancedSecureRetriever(
        hierarchical_cluster_tree=hierarchical_tree,
        he_manager=he_manager,
        public_context_bytes=public_context_bytes,
        encrypted_centroids=encrypted_centroids,
        encrypted_super_centroids=[],
        super_to_sub={},
        aes_encryptor=aes_encryptor,
        client_reranker=client_reranker,
        cache_size=0,
        enable_async=False,
        use_cascade_search=False,
        slot_budget=(args.slot_budget if args.slot_budget and args.slot_budget > 0 else None),
    )
    prep_time = time.time() - t0
    print(f"prep {prep_time:.3f}s", flush=True)

    encrypted_qvecs = [he_manager.encrypt_vector(qvecs[i]).serialize() for i in range(len(queries))]

    out_csv = os.path.join(args.out_dir, 'per_query.csv')
    rows = []
    done_ids = set()
    if args.resume and os.path.exists(out_csv):
        with open(out_csv, encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        done_ids = {r['query_id'] for r in rows}
        print(f"resume: loaded {len(rows)} finished rows from {out_csv}", flush=True)
    fieldnames = ['query_id', 'hit@30', 'recall@30', 'recall@200', 'ndcg@50', 'map@30', 'map@200',
                  'retrieval_time_s', 'coarse_time_s', 'rerank_time_s', 'n_results', 'top_ids']
    csv_f = open(out_csv, 'a' if (args.resume and rows) else 'w', encoding='utf-8', newline='')
    writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
    if not (args.resume and rows):
        writer.writeheader(); csv_f.flush()
    done_count = len(rows)
    for idx, q in enumerate(queries):
        qid = q['_id']; qtext = q['text']
        if qid in done_ids:
            continue
        rels = qrels.get(qid, set())
        t0 = time.time()
        results, metrics = retriever.retrieve(query_text=qtext, query_vector=encrypted_qvecs[idx], top_k=args.topk, top_k_coarse=args.coarse)
        wall = time.time() - t0
        topk = [r.chunk_id if hasattr(r, 'chunk_id') else str(r) for r in results[:args.topk]]
        m = compute_metrics(rels, topk)
        row = {
            'query_id': qid, **m,
            'retrieval_time_s': wall,
            'coarse_time_s': getattr(metrics, 'coarse_search_time', 0.0),
            'rerank_time_s': getattr(metrics, 'client_rerank_time', 0.0),
            'n_results': len(results),
            'top_ids': ';'.join(topk),
        }
        rows.append(row)
        writer.writerow(row); csv_f.flush()
        done_count += 1
        if done_count == 1 or done_count % 5 == 0 or idx + 1 == len(queries):
            print(f"[{done_count}/{len(queries)}] {qid} hit30={m['hit@30']:.3f} rec30={m['recall@30']:.3f} ndcg50={m['ndcg@50']:.3f} map200={m['map@200']:.3f} t={wall:.2f}s", flush=True)
    csv_f.close()

    metric_keys = ['hit@30', 'recall@30', 'recall@200', 'ndcg@50', 'map@30', 'map@200', 'retrieval_time_s', 'coarse_time_s', 'rerank_time_s']
    summary = {
        'config': vars(args),
        'n_queries': len(rows),
        'n_corpus': len(chunk_ids),
        'n_centroids': len(encrypted_centroids),
        'n_leaves': n_leaves,
        'keygen_s': keygen_time, 'cluster_s': cluster_time, 'index_s': index_time,
        'centroid_he_s': centroid_time, 'prep_s': prep_time,
        'metrics': {}, 'ci95': {},
    }
    for k in metric_keys:
        vals = [float(r[k]) for r in rows]
        summary['metrics'][k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'median': float(np.median(vals))}
        lo, hi = bootstrap_ci(vals, seed=args.seed)
        summary['ci95'][k] = [lo, hi]
    # E[1/R] over evaluated queries
    e_inv_R = float(np.mean([1.0 / len(qrels[q['_id']]) for q in queries if qrels.get(q['_id'])]))
    summary['E_1_over_R'] = e_inv_R
    summary['criterion1_upper_points'] = 100.0 * (1.0 - e_inv_R)
    json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(json.dumps(summary['metrics'], indent=2, ensure_ascii=False))
    print("E[1/R]", e_inv_R, "criterion1 upper", summary['criterion1_upper_points'])
    print("wrote", out_csv, flush=True)


if __name__ == '__main__':
    main()
