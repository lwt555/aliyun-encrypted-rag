#!/usr/bin/env python3
"""Table V ablation variants on the recovered original implementation (BGE-M3, 30k corpus).

Variants
- baseline: plaintext exhaustive dense top-200 candidates -> MiniLM rerank (no clustering, no encryption)
- no_encryption: original clustering/coarse selection but plaintext vectors and plaintext contents (no CKKS/AES),
  then MiniLM reranks all documents in the selected top-5 clusters (identical pipeline to Complete)
- no_clustering: no cluster pruning; MiniLM reranks all 30k docs and keeps top-200 (slow; intended for small --limit)
Complete variant results come from experiment_prep/fixed_runs/nq_30k_500q/.
"""
import argparse, csv, json, math, os, random, sys, time
from collections import defaultdict
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['baseline', 'no_encryption', 'no_clustering'], required=True)
    ap.add_argument('--data-dir', default=os.path.join(ROOT, '..', 'datasets_fixed', 'nq'))
    ap.add_argument('--vec-dir', default=os.path.join(ROOT, 'temp_experiment_data_500q'))
    ap.add_argument('--corpus-file', default='corpus_30k.json')
    ap.add_argument('--queries-file', default='queries_500q.json')
    ap.add_argument('--qrels-file', default=os.path.join('qrels', 'test_500q.tsv'))
    ap.add_argument('--vectors-file', default='corpus_vectors_30k.npy')
    ap.add_argument('--ids-file', default='chunk_ids_30k.npy')
    ap.add_argument('--query-vectors-file', default='query_vectors_500q.npy')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--topk', type=int, default=200)
    ap.add_argument('--coarse', type=int, default=5)
    ap.add_argument('--max-cluster-size', type=int, default=5000)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--branch', type=int, default=5)
    ap.add_argument('--seed', type=int, default=20261008)
    ap.add_argument('--warmup', type=int, default=0)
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
    return {'hit@30': h, 'recall@30': r30, 'recall@200': r200,
            'ndcg@50': ndcg, 'map@30': ap_at(cut30), 'map@200': ap_at(len(top))}


def bootstrap_ci(vals, n_boot=10000, seed=0):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0: return (0.0, 0.0)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    args = parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(ROOT, '..', 'experiment_prep', 'fixed_runs', 'ablation', args.variant)
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.seed)
    except Exception:
        torch = None
    data_dir = os.path.abspath(args.data_dir)
    vec_dir = os.path.abspath(args.vec_dir)
    corpus_list = json.load(open(os.path.join(data_dir, args.corpus_file), encoding='utf-8'))
    corpus = {d['_id']: d for d in corpus_list}
    queries = json.load(open(os.path.join(data_dir, args.queries_file), encoding='utf-8'))
    if args.limit:
        queries = queries[:args.limit]
    qrels = defaultdict(set)
    with open(os.path.join(data_dir, args.qrels_file), encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            if float(r.get('score', 1)) > 0:
                qrels[r['query-id']].add(r['corpus-id'])
    test_vectors = np.load(os.path.join(vec_dir, args.vectors_file)).astype(np.float32)
    chunk_ids = np.load(os.path.join(vec_dir, args.ids_file), allow_pickle=True).tolist()
    qvecs = np.load(os.path.join(vec_dir, args.query_vectors_file)).astype(np.float32)
    doc_texts = [corpus[cid].get('text', corpus[cid].get('content', '')) for cid in chunk_ids]
    print(f"variant={args.variant} corpus={len(chunk_ids)} queries={len(queries)}", flush=True)

    if args.variant == 'baseline':
        from encrypted_retrieval.english_reranker import EnglishReranker
        reranker = EnglishReranker()
        # dense scores via GPU torch if available else numpy
        t_index0 = time.time()
        if torch is not None and torch.cuda.is_available():
            dv = torch.from_numpy(test_vectors).cuda()
            def top_dense(qv, k):
                q = torch.from_numpy(qv).cuda()
                sc = dv @ q
                vals, idx = torch.topk(sc, k)
                return idx.cpu().numpy(), vals.cpu().numpy()
        else:
            def top_dense(qv, k):
                sc = test_vectors @ qv
                idx = np.argpartition(-sc, k)[:k]
                idx = idx[np.argsort(-sc[idx])]
                return idx, sc[idx]
        # warmup dense/reranker
        for w in range(args.warmup):
            top_dense(qvecs[0], args.topk)
            reranker.rerank_documents(queries[0]['text'], [{'chunk_id': chunk_ids[int(i)], 'content': doc_texts[int(i)]} for i in range(args.topk)], top_k=args.topk)
        rows = []
        for qi, q in enumerate(queries):
            qv = qvecs[qi].astype(np.float32)
            t0 = time.time()
            idx, _ = top_dense(qv, min(args.topk, len(test_vectors)))
            dense_time = time.time() - t0
            docs = [{'chunk_id': chunk_ids[int(i)], 'content': doc_texts[int(i)]} for i in idx]
            t1 = time.time()
            ranked = reranker.rerank_documents(q['text'], docs, top_k=args.topk)
            rerank_time = time.time() - t1
            topk = [d['chunk_id'] for d in ranked[:args.topk]]
            m = compute_metrics(qrels.get(q['_id'], set()), topk)
            rows.append({'query_id': q['_id'], **m, 'retrieval_time_s': dense_time + rerank_time,
                         'coarse_time_s': dense_time, 'rerank_time_s': rerank_time,
                         'n_results': len(topk), 'top_ids': ';'.join(topk)})
            if qi == 0 or (qi + 1) % 25 == 0 or qi + 1 == len(queries):
                print(f"[{qi+1}/{len(queries)}] hit30={m['hit@30']:.3f} rec30={m['recall@30']:.3f} ndcg={m['ndcg@50']:.3f} map={m['map@200']:.3f} t={dense_time+rerank_time:.3f}s", flush=True)
        prep = {'topk': args.topk}

    elif args.variant == 'no_encryption':
        from encrypted_retrieval.vector_cluster import VectorClusterManager
        from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever
        from encrypted_retrieval.client_reranker import ClientSideReranker
        t0 = time.time(); cluster = VectorClusterManager(max_cluster_size=args.max_cluster_size, tree_depth=args.depth, branching_factor=args.branch)
        cluster.cluster_vectors(test_vectors)
        cluster_time = time.time() - t0
        t0 = time.time(); text_info_list = [{'content': t} for t in doc_texts]
        cluster.build_index(chunk_ids, text_info_list); index_time = time.time() - t0
        leaf_nodes = cluster.get_leaf_clusters()
        cluster_ids = getattr(cluster, 'cluster_id_list', [node.cluster_id for node in leaf_nodes.values()])
        clusters_map = {}
        if cluster.index_data:
            for entry in cluster.index_data:
                cid = int(entry.get('cluster_id')); vi = entry.get('vector_index')
                enc_id = entry.get('encrypted_content_id')
                content = doc_texts[vi] if vi is not None and vi < len(doc_texts) else ''
                clusters_map.setdefault(cid, []).append({'chunk_id': enc_id, 'content': content})
        tree = {'tree': cluster.hierarchical_tree, 'centroids': cluster.cluster_centers,
                'original_centroids': cluster.cluster_centers, 'cluster_ids': cluster_ids,
                'index_data': cluster.index_data, 'clusters': clusters_map}
        client_reranker = ClientSideReranker(user_key="test_user_key_12345678", enable_keyword_matching=False)
        retriever = EnhancedSecureRetriever(hierarchical_cluster_tree=tree, weak_encryptor=None, aes_encryptor=None,
                                            client_reranker=client_reranker, cache_size=0, enable_async=False)
        print(f"cluster={cluster_time:.2f}s index={index_time:.2f}s centroids={len(cluster.cluster_centers)} leaves={len(leaf_nodes)}", flush=True)
        rows = []
        for qi, q in enumerate(queries):
            qv = qvecs[qi].astype(np.float32)
            t0 = time.time()
            results, metrics = retriever.retrieve(query_text=q['text'], query_vector=qv, top_k=args.topk, top_k_coarse=args.coarse)
            wall = time.time() - t0
            topk = [r.chunk_id if hasattr(r, 'chunk_id') else str(r) for r in results[:args.topk]]
            m = compute_metrics(qrels.get(q['_id'], set()), topk)
            rows.append({'query_id': q['_id'], **m, 'retrieval_time_s': wall,
                         'coarse_time_s': getattr(metrics, 'coarse_search_time', 0.0),
                         'rerank_time_s': getattr(metrics, 'client_rerank_time', 0.0),
                         'n_results': len(results), 'top_ids': ';'.join(topk)})
            if qi == 0 or (qi + 1) % 5 == 0 or qi + 1 == len(queries):
                print(f"[{qi+1}/{len(queries)}] hit30={m['hit@30']:.3f} rec30={m['recall@30']:.3f} ndcg={m['ndcg@50']:.3f} map={m['map@200']:.3f} t={wall:.2f}s", flush=True)
        prep = {'cluster_s': cluster_time, 'index_s': index_time, 'n_centroids': len(cluster.cluster_centers), 'n_leaves': len(leaf_nodes)}

    else:  # no_clustering
        from encrypted_retrieval.english_reranker import EnglishReranker
        reranker = EnglishReranker()
        all_docs = [{'chunk_id': cid, 'content': txt} for cid, txt in zip(chunk_ids, doc_texts)]
        rows = []
        for qi, q in enumerate(queries):
            docs = [{'chunk_id': cid, 'content': txt} for cid, txt in zip(chunk_ids, doc_texts)]
            t0 = time.time()
            ranked = reranker.rerank_documents(q['text'], docs, top_k=args.topk)
            wall = time.time() - t0
            topk = [d['chunk_id'] for d in ranked[:args.topk]]
            m = compute_metrics(qrels.get(q['_id'], set()), topk)
            rows.append({'query_id': q['_id'], **m, 'retrieval_time_s': wall,
                         'coarse_time_s': 0.0, 'rerank_time_s': wall,
                         'n_results': len(topk), 'top_ids': ';'.join(topk)})
            print(f"[{qi+1}/{len(queries)}] hit30={m['hit@30']:.3f} rec30={m['recall@30']:.3f} ndcg={m['ndcg@50']:.3f} map={m['map@200']:.3f} t={wall:.2f}s", flush=True)
        prep = {'n_docs_reranked_per_query': len(all_docs)}

    out_csv = os.path.join(args.out_dir, 'per_query.csv')
    with open(out_csv, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    metric_keys = ['hit@30', 'recall@30', 'recall@200', 'ndcg@50', 'map@30', 'map@200', 'retrieval_time_s', 'coarse_time_s', 'rerank_time_s']
    summary = {'variant': args.variant, 'config': vars(args), 'n_queries': len(rows), 'n_corpus': len(chunk_ids), 'prep': prep,
               'metrics': {}, 'ci95': {}}
    for k in metric_keys:
        vals = [float(r[k]) for r in rows]
        summary['metrics'][k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'median': float(np.median(vals))}
        summary['ci95'][k] = list(bootstrap_ci(vals, seed=args.seed))
    e_inv_R = float(np.mean([1.0 / len(qrels[q['_id']]) for q in queries if qrels.get(q['_id'])]))
    summary['E_1_over_R'] = e_inv_R
    summary['criterion1_upper_points'] = 100.0 * (1.0 - e_inv_R)
    json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(json.dumps(summary['metrics'], indent=2, ensure_ascii=False), flush=True)
    print('wrote', out_csv, flush=True)


if __name__ == '__main__':
    main()
