#!/usr/bin/env python3
"""
导出 id_mapping_sample 中每个 mapped_cluster 的成员列表，并验证 mapped doc 是否实际包含在该簇中。
输出: test_reports/test_logs/mapped_cluster_members.csv 和 mapped_cluster_summary.txt
"""
import os
import csv
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from tests.integration_tests import NQDataLoader
from encrypted_retrieval.vector_cluster import VectorClusterManager

OUT_CSV = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'mapped_cluster_members.csv')
OUT_SUM = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'mapped_cluster_summary.txt')
IDMAP = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'id_mapping_sample.csv')

BATCH = 10


def main(sample_size=200):
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq')
    loader = NQDataLoader(DATA_DIR)
    queries, corpus, qrels = loader.load_all(sample_size=sample_size)
    print(f"Loaded queries: {len(queries)}, corpus: {len(corpus)}, qrels: {len(qrels)}")

    doc_texts = [doc.get('text', doc.get('content', '')) for doc in corpus.values()]
    try:
        from encrypted_retrieval.aliyun_text_embedding_v4 import generate_embeddings
    except Exception as e:
        print(f"错误：无法导入 aliyun_text_embedding_v4: {e}")
        raise SystemExit(1)

    vectors_list = []
    for i in range(0, len(doc_texts), BATCH):
        batch = doc_texts[i:i+BATCH]
        batch_vectors = generate_embeddings(batch, return_dense=True)
        vectors_list.extend(batch_vectors)

    import numpy as np
    test_vectors = np.array([v['dense'] for v in vectors_list])
    test_chunk_ids = list(corpus.keys())
    text_info_list = []
    for k, doc in zip(test_chunk_ids, corpus.values()):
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

    # read id mapping sample
    mappings = []
    if os.path.exists(IDMAP):
        with open(IDMAP, newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                mapped = row.get('mapped_cluster')
                if mapped and mapped.strip()!='':
                    mappings.append({'query_id': row.get('query_id'), 'relevant_doc_id': row.get('relevant_doc_id'), 'mapped_cluster': int(mapped)})

    # write output CSV
    rows = []
    summary = defaultdict(lambda: {'total':0, 'contains':0})
    for m in mappings:
        cid = m['mapped_cluster']
        members = clusters_map.get(cid, [])
        member_ids = [c['chunk_id'] for c in members]
        contains = 1 if m['relevant_doc_id'] in member_ids else 0
        summary[cid]['total'] += 1
        summary[cid]['contains'] += contains
        rows.append({'query_id': m['query_id'], 'relevant_doc_id': m['relevant_doc_id'], 'mapped_cluster': cid, 'cluster_size': len(member_ids), 'contains': contains, 'member_ids': ';'.join(member_ids)})

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id','relevant_doc_id','mapped_cluster','cluster_size','contains','member_ids'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # write summary
    with open(OUT_SUM, 'w', encoding='utf-8') as f:
        total_mappings = len(mappings)
        total_contains = sum(s['contains'] for s in summary.values())
        f.write(f"total_mappings={total_mappings}\n")
        f.write(f"clusters_with_mappings={len(summary)}\n")
        f.write(f"mapped_doc_ids_found_in_clusters={sum(r['contains'] for r in rows)}\n")
        f.write("per_cluster:\n")
        for cid, s in sorted(summary.items()):
            f.write(f"  cluster {cid}: total_mapped={s['total']} contains={s['contains']}\n")

    print(f"导出完成: {OUT_CSV}")
    print(f"汇总写入: {OUT_SUM}")


if __name__ == '__main__':
    main()
