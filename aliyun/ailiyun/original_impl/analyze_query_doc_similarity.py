#!/usr/bin/env python3
"""
计算 query 与其 qrels 指定文档的相似度，并生成 id 格式报告。
输出:
 - test_reports/test_logs/query_doc_similarity.csv
 - test_reports/test_logs/query_doc_similarity_summary.txt
 - test_reports/test_logs/qrels_id_format_report.txt
"""
import os
import csv
import sys
import time
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from tests.integration_tests import NQDataLoader

OUT_SIM = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'query_doc_similarity.csv')
OUT_SUM = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'query_doc_similarity_summary.txt')
OUT_FMT = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'qrels_id_format_report.txt')

BATCH = 10


def cosine(a, b):
    import math
    if len(a) != len(b):
        return 0.0
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x*y for x,y in zip(a,b)) / (na*nb)


def analyze(sample_size=None):
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq')
    loader = NQDataLoader(DATA_DIR)
    queries, corpus, qrels = loader.load_all(sample_size=sample_size)
    print(f"Loaded queries: {len(queries)}, corpus: {len(corpus)}, qrels: {len(qrels)}")

    # collect qrels ids
    qrels_ids = set()
    for rels in qrels.values():
        for docid, _ in rels:
            qrels_ids.add(docid)

    corpus_ids = set(corpus.keys())
    present_ids = [d for d in qrels_ids if d in corpus_ids]
    missing_ids = [d for d in qrels_ids if d not in corpus_ids]
    print(f"qrels unique ids={len(qrels_ids)}, present_in_corpus={len(present_ids)}, missing={len(missing_ids)}")

    # id format analysis
    def analyze_patterns(id_list):
        patterns = defaultdict(int)
        samples = {}
        for i in id_list:
            if '/' in i:
                k = 'has_slash'
            elif i.isdecimal():
                k = 'numeric'
            elif i.startswith('doc'):
                k = 'doc_prefix'
            else:
                k = 'other'
            patterns[k] += 1
            if k not in samples:
                samples[k] = i
        return patterns, samples

    q_patterns, q_samples = analyze_patterns(qrels_ids)
    c_patterns, c_samples = analyze_patterns(corpus_ids)

    # generate embeddings for present docs
    doc_list = [corpus[d] for d in present_ids]
    doc_texts = [doc.get('text', doc.get('content', '')) for doc in doc_list]

    try:
        from encrypted_retrieval.aliyun_text_embedding_v4 import generate_embeddings
    except Exception as e:
        print('Error importing aliyun_text_embedding_v4:', e)
        raise SystemExit(1)

    doc_vecs = {}
    vectors = []
    for i in range(0, len(doc_texts), BATCH):
        batch = doc_texts[i:i+BATCH]
        vecs = generate_embeddings(batch, return_dense=True)
        vectors.extend(vecs)
        time.sleep(0.05)
    import numpy as np
    if vectors:
        docs_array = [v['dense'] for v in vectors]
    else:
        docs_array = []
    for idx, did in enumerate(present_ids):
        doc_vecs[did] = docs_array[idx]

    # generate embeddings for queries (only those present in qrels)
    qid_to_idx = {q.get('_id'):i for i,q in enumerate(queries)}
    target_queries = [q for q in queries if q.get('_id') in qrels]
    q_texts = [q.get('text','') for q in target_queries]
    q_vectors = []
    for i in range(0, len(q_texts), BATCH):
        batch = q_texts[i:i+BATCH]
        vecs = generate_embeddings(batch, return_dense=True)
        q_vectors.extend(vecs)
        time.sleep(0.05)
    q_map = {}
    for idx, q in enumerate(target_queries):
        qid = q.get('_id')
        if idx < len(q_vectors):
            q_map[qid] = q_vectors[idx]['dense']
        else:
            q_map[qid] = None

    # compute similarities
    rows = []
    per_query_max = {}
    for qid, rels in qrels.items():
        if qid not in q_map or q_map[qid] is None:
            continue
        qvec = q_map[qid]
        sims = []
        for docid, score in rels:
            sim = None
            if docid in doc_vecs:
                sim = cosine(qvec, doc_vecs[docid])
            else:
                sim = None
            rows.append({'query_id': qid, 'doc_id': docid, 'similarity': '' if sim is None else f"{sim:.6f}"})
            if sim is not None:
                sims.append(sim)
        per_query_max[qid] = {'max': max(sims) if sims else None, 'avg': (sum(sims)/len(sims)) if sims else None, 'n_present': len(sims), 'n_total': len(rels)}

    os.makedirs(os.path.dirname(OUT_SIM), exist_ok=True)
    with open(OUT_SIM, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id','doc_id','similarity'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # summary
    total_q = len(per_query_max)
    with open(OUT_SUM, 'w', encoding='utf-8') as f:
        f.write(f"analyzed_queries={total_q}\n")
        num_with_present = sum(1 for v in per_query_max.values() if v['n_present']>0)
        f.write(f"queries_with_any_qrels_present={num_with_present}\n")
        # distribution of max similarity
        sims = [v['max'] for v in per_query_max.values() if v['max'] is not None]
        if sims:
            import statistics
            f.write(f"max_sim_mean={statistics.mean(sims):.6f}\n")
            f.write(f"max_sim_median={statistics.median(sims):.6f}\n")
            f.write(f"max_sim_min={min(sims):.6f}\n")
            f.write(f"max_sim_max={max(sims):.6f}\n")
        else:
            f.write("no similarities computed (no overlapping qrels docs)\n")

    # write id format report
    with open(OUT_FMT, 'w', encoding='utf-8') as f:
        f.write(f"qrels_unique_ids={len(qrels_ids)}\n")
        f.write(f"corpus_ids={len(corpus_ids)}\n")
        f.write(f"present_in_corpus={len(present_ids)}\n")
        f.write('\nqrels_patterns:\n')
        for k,v in q_patterns.items():
            f.write(f"  {k}: {v}, example: {q_samples.get(k,'') }\n")
        f.write('\ncorpus_patterns:\n')
        for k,v in c_patterns.items():
            f.write(f"  {k}: {v}, example: {c_samples.get(k,'') }\n")
        f.write('\nmissing_sample_ids (first 50):\n')
        for mid in missing_ids[:50]:
            f.write(f"  {mid}\n")

    print('similarity CSV written to', OUT_SIM)
    print('summary written to', OUT_SUM)
    print('id format report written to', OUT_FMT)


if __name__ == '__main__':
    analyze()
