#!/usr/bin/env python3
"""
调试脚本：针对样本中的失败查询（mapping_yes but recall=0）导出簇内 chunk 列表与 rerank top-k
输出: test_reports/test_logs/retrieval_debug.csv 和 missing_qrels.csv
"""
import os
import csv
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from tests.integration_tests import NQDataLoader
from encrypted_retrieval.vector_cluster import VectorClusterManager
from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever

LOG_DIR = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs')
os.makedirs(LOG_DIR, exist_ok=True)
OUT_DEBUG = os.path.join(LOG_DIR, 'retrieval_debug.csv')
OUT_MISSING = os.path.join(LOG_DIR, 'missing_qrels.csv')

def main(sample_size=200):
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq')
    loader = NQDataLoader(DATA_DIR)
    queries, corpus, qrels = loader.load_all(sample_size=sample_size)
    print(f"Loaded queries: {len(queries)}, corpus: {len(corpus)}, qrels: {len(qrels)}")

    # 使用阿里云 text-embedding-v4 生成向量（严格要求，无回退）
    doc_texts = [doc.get('text', doc.get('content', '')) for doc in corpus.values()]
    try:
        from encrypted_retrieval.aliyun_text_embedding_v4 import generate_embeddings
    except Exception as e:
        print(f"错误：必须使用 aliyun_text_embedding_v4，但模块导入失败: {e}")
        raise SystemExit("aliyun_text_embedding_v4 不可用，终止")

    try:
        vectors_list = []
        BATCH_SIZE = 10
        for i in range(0, len(doc_texts), BATCH_SIZE):
            batch = doc_texts[i:i+BATCH_SIZE]
            batch_vectors = generate_embeddings(batch, return_dense=True)
            vectors_list.extend(batch_vectors)
        import numpy as np
        test_vectors = np.array([v['dense'] for v in vectors_list])
        print('使用 Aliyun text-embedding-v4 生成向量（分批）')
    except Exception as e:
        print(f"错误：调用 text-embedding-v4 生成向量失败: {e}")
        raise SystemExit("text-embedding-v4 生成向量失败，终止")

    test_chunk_ids = list(corpus.keys())
    text_info_list = []
    # ensure text_info preserves _id
    for k,doc in zip(test_chunk_ids, corpus.values()):
        t = {'_id': k, 'content': doc.get('text', doc.get('content', ''))}
        text_info_list.append(t)

    cluster = VectorClusterManager(max_cluster_size=100, tree_depth=3, branching_factor=5)
    cluster.cluster_vectors(test_vectors)
    cluster.build_index(test_chunk_ids, text_info_list)

    # build clusters_map
    clusters_map = {}
    if cluster.index_data:
        for entry in cluster.index_data:
            cid = int(entry.get('cluster_id'))
            encrypted_id = entry.get('encrypted_content_id')
            vec_idx = entry.get('vector_index')
            content = text_info_list[vec_idx].get('content', '') if vec_idx is not None and vec_idx < len(text_info_list) else ''
            clusters_map.setdefault(cid, []).append({'chunk_id': encrypted_id, 'content': content})

    # 构建与 centroids 顺序对齐的 cluster_ids 列表
    leaf_nodes = cluster.get_leaf_clusters()
    cluster_ids = getattr(cluster, 'cluster_id_list', [node.cluster_id for node in leaf_nodes.values()])

    hierarchical_tree = {
        'tree': cluster.hierarchical_tree,
        'centroids': cluster.cluster_centers,
        'cluster_ids': cluster_ids,
        'index_data': cluster.index_data,
        'clusters': clusters_map
    }

    # create retriever
    retriever = EnhancedSecureRetriever(
        hierarchical_cluster_tree=hierarchical_tree,
        weak_encryptor=None,
        aes_encryptor=None,
        client_reranker=None,
        cache_size=100,
        enable_async=False
    )

    # find qrels doc_ids missing from index
    index_ids = set(entry.get('encrypted_content_id') for entry in cluster.index_data)
    missing = []
    for qid, rels in qrels.items():
        for docid,score in rels:
            if docid not in index_ids:
                missing.append({'query_id': qid, 'relevant_doc_id': docid, 'score': score})

    with open(OUT_MISSING, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id','relevant_doc_id','score'])
        writer.writeheader()
        for r in missing:
            writer.writerow(r)
    print(f"写入缺失 qrels 到: {OUT_MISSING} (count={len(missing)})")

    # collect mapping_yes & recall==0 queries (use existing accuracy file if present)
    acc_file = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'accuracy_details.csv')
    bad_queries = set()
    if os.path.exists(acc_file):
        with open(acc_file, newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    recall = float(row.get('recall') or 0)
                except:
                    recall = 0.0
                if recall == 0.0:
                    bad_queries.add(row.get('query_id'))

    # intersect with queries that have mapping
    mapped_queries = set()
    mapping = defaultdict(list)
    for entry in cluster.index_data:
        mapping[entry.get('encrypted_content_id')].append(entry.get('cluster_id'))

    qid_to_mapped = defaultdict(list)
    # read id mapping sample
    idmap_file = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'id_mapping_sample.csv')
    if os.path.exists(idmap_file):
        with open(idmap_file, newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                q = row.get('query_id')
                doc = row.get('relevant_doc_id')
                mapped = row.get('mapped_cluster')
                if mapped and mapped.strip()!='':
                    qid_to_mapped[q].append((doc, mapped))

    target_qs = [q for q in qid_to_mapped.keys() if q in bad_queries]
    print(f"调试目标查询数量: {len(target_qs)}")

    # run retrieval for each target query and record cluster contents and rerank top-k
    rows = []
    for q in target_qs:
        # find query text
        qobj = next((qq for qq in queries if qq.get('_id')==q), None)
        if not qobj:
            continue
        qtext = qobj.get('text')
        # construct query vector as random fallback to align with previous runs
        import numpy as np
        qvec = np.random.randn(len(test_vectors[0])) if hasattr(test_vectors, 'shape') else np.random.randn(1024)
        results, metrics = retriever.retrieve(query_text=qtext, query_vector=qvec, top_k=10)
        # collect clusters returned
        clusters_returned = []
        for c in results.get('clusters', []) if isinstance(results, dict) else []:
            cid = c.get('cluster_id')
            chunks = c.get('chunks') or []
            chunk_ids = [ch.get('chunk_id') or ch.get('encrypted_content_id') for ch in chunks]
            clusters_returned.append({'cluster_id': cid, 'chunk_ids': chunk_ids})
        # collect rerank top-k chunk ids
        topk = []
        items = results.get('items') if isinstance(results, dict) else None
        if items:
            for it in items:
                topk.append(it.get('chunk_id') or it.get('encrypted_content_id'))

        # related qrels
        rels = qrels.get(q, [])

        rows.append({'query_id': q, 'query_text': qtext, 'related': ';'.join([d for d,_ in rels]),
                     'mapped_rels': ';'.join([f"{d}|{m}" for d,m in qid_to_mapped.get(q, [])]),
                     'clusters_returned': str(clusters_returned), 'rerank_topk': ';'.join([str(x) for x in topk])})

    # write debug CSV
    with open(OUT_DEBUG, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id','query_text','related','mapped_rels','clusters_returned','rerank_topk'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"写入调试 CSV: {OUT_DEBUG} (rows={len(rows)})")

if __name__ == '__main__':
    main()
