#!/usr/bin/env python3
"""
诊断脚本：构建小规模索引并打印 qrels 的 doc_id 与 hierarchical_tree 中 chunk_id 的映射样例
输出: test_reports/test_logs/id_mapping_sample.csv
"""
import os
import json
import csv
import numpy as np

import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT_DIR)

from tests.integration_tests import NQDataLoader
from encrypted_retrieval.vector_cluster import VectorClusterManager
from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever

LOG_DIR = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs')
os.makedirs(LOG_DIR, exist_ok=True)
OUT_FILE = os.path.join(LOG_DIR, 'id_mapping_sample.csv')

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq')

def main(sample_size=None, sample_queries=20):
    loader = NQDataLoader(DATA_DIR)

    # 优先使用已经修复的 corpus_fixed.json（避免重复解析或丢失）
    fixed_path = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq', 'corpus_fixed.json')
    if os.path.exists(fixed_path):
        print('使用修复后的语料:', fixed_path)
        with open(fixed_path, 'r', encoding='utf-8') as f:
            corpus_list = json.load(f)
        corpus = {doc['_id']: doc for doc in corpus_list}
        # 加载 queries 和 qrels 通过 loader
        queries_file = os.path.join(DATA_DIR, 'queries.jsonl')
        queries = loader.load_jsonl(queries_file)
        qrels_dir = os.path.join(DATA_DIR, 'qrels')
        qrels = {}
        qrels_file = os.path.join(qrels_dir, 'test.tsv')
        if os.path.exists(qrels_file):
            qrels = loader.load_qrels(qrels_file)
    else:
        queries, corpus, qrels = loader.load_all(sample_size=sample_size)

    print(f"Loaded queries: {len(queries)}, corpus: {len(corpus)}, qrels: {len(qrels)}")
    if not corpus:
        print("语料为空，退出")
        return

    # 文本列表
    doc_texts = [doc.get('text', doc.get('content', '')) for doc in corpus.values()]

    # 使用阿里云 text-embedding-v4 生成向量（严格要求，无回退）
    try:
        from encrypted_retrieval.aliyun_text_embedding_v4 import generate_embeddings
    except Exception as e:
        print(f"错误：必须使用 aliyun_text_embedding_v4，但模块导入失败: {e}")
        raise SystemExit("aliyun_text_embedding_v4 不可用，终止")

    try:
        # 分批请求以避免超出单次请求体积限制
        batch_size = 10
        vectors_list = []
        import time
        for i in range(0, len(doc_texts), batch_size):
            batch_texts = doc_texts[i:i+batch_size]
            batch_vectors = generate_embeddings(batch_texts, return_dense=True)
            vectors_list.extend(batch_vectors)
            # 小速率限制，避免短时间内触发API限流
            time.sleep(0.2)
        import numpy as np
        test_vectors = np.array([v['dense'] for v in vectors_list])
        print("使用 Aliyun text-embedding-v4 生成向量（分批完成）")
    except Exception as e:
        print(f"错误：调用 text-embedding-v4 生成向量失败: {e}")
        raise SystemExit("text-embedding-v4 生成向量失败，终止")

    test_chunk_ids = list(corpus.keys())
    text_info_list = [{"content": txt} for txt in doc_texts]

    cluster = VectorClusterManager(max_cluster_size=100, tree_depth=3, branching_factor=5)
    cluster.cluster_vectors(test_vectors)
    cluster.build_index(test_chunk_ids, text_info_list)

    # 构建 clusters map
    clusters_map = {}
    if cluster.index_data:
        for entry in cluster.index_data:
            cid = int(entry.get('cluster_id'))
            encrypted_id = entry.get('encrypted_content_id')
            vec_idx = entry.get('vector_index')
            content = text_info_list[vec_idx].get('content', '') if vec_idx is not None and vec_idx < len(text_info_list) else ''
            clusters_map.setdefault(cid, []).append({
                'chunk_id': encrypted_id,
                'content': content
            })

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

    # 保存样本映射
    rows = []
    # 对前 sample_queries 个 query，打印 qrels 中的相关 doc_id 与其 cluster、chunk 映射
    for q in queries[:min(sample_queries, len(queries))]:
        qid = q.get('_id')
        qtext = q.get('text')
        relevant = qrels.get(qid, [])
        for doc_id, score in relevant:
            # 查找 index_data 中对应 entry
            found_cluster = None
            for entry in cluster.index_data:
                if entry.get('encrypted_content_id') == doc_id:
                    found_cluster = int(entry.get('cluster_id'))
                    break
            rows.append({'query_id': qid, 'query_text': qtext[:80], 'relevant_doc_id': doc_id, 'relevance': score, 'mapped_cluster': found_cluster})

    # 额外：为每个 cluster 映射列出首个 chunk_id
    cluster_sample = []
    for cid, chunks in clusters_map.items():
        cluster_sample.append({'cluster_id': cid, 'example_chunk_id': chunks[0]['chunk_id'] if chunks else ''})

    with open(OUT_FILE, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id','query_text','relevant_doc_id','relevance','mapped_cluster'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"写入映射样本到: {OUT_FILE}")
    print("若部分 mapped_cluster 为 None，说明 qrels 的 doc_id 未出现在当前样本索引中。")

if __name__ == '__main__':
    main()
