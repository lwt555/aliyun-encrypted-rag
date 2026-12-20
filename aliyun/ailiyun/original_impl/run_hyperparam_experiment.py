#!/usr/bin/env python3
"""
超参数网格搜索实验

测试参数: TOPK_COARSE, tree_depth, max_cluster_size, branching_factor
目标: 评估不同配置下的召回率和检索时间，分别找出
     - 高召回率最佳配置
     - 短时间最佳配置
     - 最优折中配置

实验设计依据 (30k 数据集):
  - tree_depth × branching_factor → 叶子簇数 ≈ branching_factor^tree_depth
  - 叶子簇数越多 → 聚类粒度越细 → 召回潜力越高，但粗筛(比较更多中心点)更慢
  - TOPK_COARSE 越大 → 搜索更多簇 → 召回越高但精排更慢
  - max_cluster_size 约束单簇上限，当树结构天然簇大小超过此值时会触发更多分裂

输出: test_reports/test_logs/hyperparam_experiment.csv
"""
import os
import csv
import sys
import logging
import json
import numpy as np
import math
import time
from tqdm import tqdm

logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'hyperparam_experiment.log'), encoding='utf-8')
    ]
)
logger = logging.getLogger('hyperparam_experiment')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from tests.integration_tests import NQDataLoader
from encrypted_retrieval.vector_cluster import VectorClusterManager
from encrypted_retrieval.encryption import AESEncryptionManager
from encrypted_retrieval.he_manager import HEEncryptionManager
from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever
from encrypted_retrieval.client_reranker import ClientSideReranker
from encrypted_retrieval.sentence_transformers_embedding import generate_embeddings

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
TEMP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp_experiment_data')
os.makedirs(TEMP_DIR, exist_ok=True)

OUT_CSV = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'hyperparam_experiment.csv')
BATCH = 16
TOPK = 200  # 增大精排候选数，从 30→50，提升召回率（精排额外开销极小）

# ---------------------------------------------------------------------------
# 超参数网格设计
# ---------------------------------------------------------------------------
# 设计思路:
#   30k 数据集, 叶子簇数 ≈ branching_factor^tree_depth
#   - 时间优先: 低深度/低分支 → 少中心点(粗筛快) + 低 TOPK_COARSE(精排快)
#   - 召回优先: 高深度/高分支 → 细粒度聚类 + 高 TOPK_COARSE(更多簇参与精排)
#   - max_cluster_size 设为自然簇大小的 2~5 倍, 确保树深度是主要结构约束
#
#   叶子簇数参考:
#     (2,3)→9, (2,4)→16, (2,5)→25
#     (3,3)→27, (3,4)→64, (3,5)→125
#     (4,3)→81, (4,4)→256, (4,5)→625
#     (4,3)→81, (4,4)→256, (4,5)→625
#     avg_docs_per_leaf = 30000 / leaf_clusters

EXPERIMENT_CONFIGS = [
    # ─────────────────────────────────────────────────────────────
    # Group 1: 时间优先 (Speed-First)  — 6 configs
    #   少中心点 → 粗筛快; 低 TOPK_COARSE → 精排快
    #   (depth, branch, max_cluster, coarse, label)
    # ─────────────────────────────────────────────────────────────
    (2, 3, 5000, 1, "快速A_深度2_分支3_粗筛1"),
    (2, 3, 5000, 2, "快速B_深度2_分支3_粗筛2"),
    (2, 4, 5000, 1, "快速C_深度2_分支4_粗筛1"),
    (2, 4, 5000, 2, "快速D_深度2_分支4_粗筛2"),
    (3, 3, 3000, 1, "快速E_深度3_分支3_粗筛1"),
    (3, 3, 3000, 2, "快速F_深度3_分支3_粗筛2"),

    # ─────────────────────────────────────────────────────────────
    # Group 2: 平衡 (Balanced)  — 4 configs
    #   中等深度 + 中等分支 + 中等粗筛
    # ─────────────────────────────────────────────────────────────
    (3, 4, 1000, 2, "平衡A_深度3_分支4_粗筛2"),
    (3, 4, 1000, 4, "平衡B_深度3_分支4_粗筛4"),
    (3, 5, 500,  2, "平衡C_深度3_分支5_粗筛2"),
    (3, 5, 500,  4, "平衡D_深度3_分支5_粗筛4"),

    # ─────────────────────────────────────────────────────────────
    # Group 3: 召回优先 (Recall-First)  — 8 configs
    #   高深度/高分支 → 细粒度聚类 + 高 TOPK_COARSE
    # ─────────────────────────────────────────────────────────────
    (4, 3, 1000, 4,   "召回A_深度4_分支3_粗筛4"),
    (4, 3, 1000, 8,   "召回B_深度4_分支3_粗筛8"),
    (4, 4, 500,  4,   "召回C_深度4_分支4_粗筛4"),
    (4, 4, 500,  8,   "召回D_深度4_分支4_粗筛8"),
    (4, 5, 200,  4,   "召回E_深度4_分支5_粗筛4"),
    (4, 5, 200,  8,   "召回F_深度4_分支5_粗筛8"),
    (4, 5, 200, 12,   "召回G_深度4_分支5_粗筛12"),
    (4, 5, 5000, 4,   "基线_原配置_粗筛4"),
]

# 为了加速实验，可设置只跑前 N 个配置（None = 全部）
QUICK_TEST_N = None  # 设为 3 可快速验证脚本是否跑通


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def run_single_config(
    depth, branch, max_cluster, topk_coarse, label,
    doc_texts, test_vectors, chunk_ids, text_info_list,
    queries, qrels, qvecs, encrypted_qvecs,
    aes_encryptor, he_manager, public_context_bytes,
    client_reranker,
):
    """执行单个超参数配置的聚类→索引→检索全流程，返回指标字典"""
    result = {
        'label': label,
        'tree_depth': depth,
        'branching_factor': branch,
        'max_cluster_size': max_cluster,
        'topk_coarse': topk_coarse,
    }

    # ── 1. 聚类 ──
    cluster_start = time.time()
    cluster_mgr = VectorClusterManager(
        max_cluster_size=max_cluster,
        tree_depth=depth,
        branching_factor=branch,
    )
    cluster_mgr.cluster_vectors(test_vectors)
    cluster_time = time.time() - cluster_start

    leaf_nodes = cluster_mgr.get_leaf_clusters()
    n_clusters = len(leaf_nodes)

    # ── 2. 构建索引 ──
    index_start = time.time()
    cluster_mgr.build_index(chunk_ids, text_info_list)
    index_time_val = time.time() - index_start

    # ── 3. HE 加密聚类中心点 ──
    encrypt_centroid_start = time.time()
    encrypted_centroids_local = []
    for center in cluster_mgr.cluster_centers:
        enc = he_manager.encrypt_vector(center)
        encrypted_centroids_local.append(enc.serialize())
    encrypt_centroid_time = time.time() - encrypt_centroid_start

    # ── 4. 准备加密数据（复用全局 AES 加密结果) ──
    # 这里只做必要的结构重组，不做新加密
    encrypted_index_data = []
    if cluster_mgr.index_data:
        for entry in cluster_mgr.index_data:
            e = entry.copy()
            vec_idx = entry.get('vector_index')
            if vec_idx is not None and vec_idx < len(_GLOBAL_ENCRYPTED_VECTORS):
                e['encrypted_vector'] = _GLOBAL_ENCRYPTED_VECTORS[vec_idx]
            encrypted_index_data.append(e)

    clusters_map = {}
    if encrypted_index_data:
        for entry in encrypted_index_data:
            cid = int(entry.get('cluster_id'))
            enc_id = entry.get('encrypted_content_id')
            vec_idx = entry.get('vector_index')
            content = (
                _GLOBAL_ENCRYPTED_TEXT_INFO[vec_idx].get('content', '')
                if vec_idx is not None and vec_idx < len(_GLOBAL_ENCRYPTED_TEXT_INFO)
                else ''
            )
            clusters_map.setdefault(cid, []).append({'chunk_id': enc_id, 'content': content})

    leaf_nodes2 = cluster_mgr.get_leaf_clusters()
    cluster_ids = getattr(cluster_mgr, 'cluster_id_list',
                          [node.cluster_id for node in leaf_nodes2.values()])

    hierarchical_tree = {
        'tree': cluster_mgr.hierarchical_tree,
        'centroids': encrypted_centroids_local,
        'original_centroids': cluster_mgr.cluster_centers,
        'cluster_ids': cluster_ids,
        'index_data': encrypted_index_data,
        'clusters': clusters_map,
        'encrypted_text_info_list': _GLOBAL_ENCRYPTED_TEXT_INFO,
        'encrypted_vectors': _GLOBAL_ENCRYPTED_VECTORS,
    }

    # ── 5. 创建检索器 ──
    retriever = EnhancedSecureRetriever(
        hierarchical_cluster_tree=hierarchical_tree,
        he_manager=he_manager,
        public_context_bytes=public_context_bytes,
        encrypted_centroids=encrypted_centroids_local,
        encrypted_super_centroids=[],
        super_to_sub={},
        aes_encryptor=aes_encryptor,
        client_reranker=client_reranker,
        cache_size=0,
        enable_async=False,
        use_cascade_search=False,
    )

    # ── 6. 检索评估 ──
    rows = []
    total_retrieval_time = 0.0

    for idx, q in enumerate(tqdm(queries, desc=f"  [{label}]", leave=False)):
        qid = q.get('_id')
        qtext = q.get('text', '')
        rels = [d for d, _ in qrels.get(qid, [])]

        if qvecs is not None and idx < len(qvecs):
            enc_qvec = encrypted_qvecs[idx]
        else:
            continue

        start_t = time.time()
        results, _ = retriever.retrieve(
            query_text=qtext,
            query_vector=enc_qvec,
            top_k=TOPK,
            top_k_coarse=topk_coarse,
        )
        retrieval_t = time.time() - start_t
        total_retrieval_time += retrieval_t

        topk = []
        if isinstance(results, list):
            topk = [r.chunk_id if hasattr(r, 'chunk_id') else str(r) for r in results[:TOPK]]
        elif isinstance(results, dict):
            items = results.get('items', [])
            topk = [it.get('chunk_id') or it.get('encrypted_content_id') for it in items][:TOPK]

        relevant_docs = set(rels)
        retrieved_docs = set(topk)

        recall = len(relevant_docs & retrieved_docs) / len(relevant_docs) if relevant_docs else 0.0
        precision = len(relevant_docs & retrieved_docs) / len(retrieved_docs) if retrieved_docs else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (recall + precision) > 0 else 0.0

        dcg = 0.0
        for i, doc_id in enumerate(topk[:50]):
            if doc_id in relevant_docs:
                dcg += 1.0 / math.log2(i + 2)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant_docs), 50)))
        ndcg = dcg / idcg if idcg > 0 else 0.0

        ap = 0.0
        num_rel = 0
        for i, doc_id in enumerate(topk):
            if doc_id in relevant_docs:
                num_rel += 1
                ap += num_rel / (i + 1)
        map_score = ap / len(relevant_docs) if relevant_docs else 0.0

        rows.append({
            'query_id': qid,
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'ndcg': ndcg,
            'map': map_score,
            'retrieval_time': retrieval_t,
        })

    n = len(rows)
    if n == 0:
        return {**result, 'error': 'no queries evaluated'}

    avg_recall = sum(r['recall'] for r in rows) / n
    avg_precision = sum(r['precision'] for r in rows) / n
    avg_f1 = sum(r['f1'] for r in rows) / n
    avg_ndcg = sum(r['ndcg'] for r in rows) / n
    avg_map = sum(r['map'] for r in rows) / n
    avg_retrieval_time = sum(r['retrieval_time'] for r in rows) / n

    result.update({
        'n_queries': n,
        'n_clusters': n_clusters,
        'cluster_time': cluster_time,
        'index_time': index_time_val,
        'encrypt_centroid_time': encrypt_centroid_time,
        'recall': avg_recall,
        'precision': avg_precision,
        'f1': avg_f1,
        'ndcg@50': avg_ndcg,
        'map': avg_map,
        'avg_retrieval_time_sec': avg_retrieval_time,
        'total_retrieval_time_sec': total_retrieval_time,
    })
    return result


# ── 全局缓存：AES 加密后的向量和文本，仅生成一次 ──
_GLOBAL_ENCRYPTED_VECTORS = []
_GLOBAL_ENCRYPTED_TEXT_INFO = []


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    global _GLOBAL_ENCRYPTED_VECTORS, _GLOBAL_ENCRYPTED_TEXT_INFO

    # ==================== Phase 0: 加载数据 & 生成向量 ====================
    print("=" * 70)
    print("Phase 0: 加载数据、生成嵌入向量（所有配置共用）")
    print("=" * 70)

    DATA_DIR = os.path.join('/', 'root', 'aliyun', 'ailiyun', 'datasets_2', 'nq')
    DATASET_NAME = '30k'
    VECTOR_FILE = os.path.join(TEMP_DIR, f'corpus_vectors_{DATASET_NAME}.npy')
    CHUNK_IDS_FILE = os.path.join(TEMP_DIR, f'chunk_ids_{DATASET_NAME}.npy')

    # ── 加载 queries / qrels / corpus ──
    loader = NQDataLoader(DATA_DIR)

    queries_path = os.path.join(DATA_DIR, 'queries_30k.json')
    with open(queries_path, 'r', encoding='utf-8') as f:
        queries = json.load(f)
    queries = queries[:47]
    query_ids = {q['_id'] for q in queries}
    print(f'加载 queries: {len(queries)} 个')

    qrels_path = os.path.join(DATA_DIR, 'qrels', 'test_30k.tsv')
    qrels = loader.load_qrels(qrels_path)
    qrels = {k: v for k, v in qrels.items() if k in query_ids}
    print(f'加载 qrels: {len(qrels)} 个查询')

    corpus_path = os.path.join(DATA_DIR, 'corpus_30k.json')
    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus_list = json.load(f)
    corpus = {doc['_id']: doc for doc in corpus_list}
    subset = list(corpus.values())
    doc_texts = [doc.get('text', doc.get('content', '')) for doc in subset]
    chunk_ids_list = [doc['_id'] for doc in subset]
    print(f'加载 corpus: {len(subset)} 篇文档')
    assert len(subset) == 30000, f"期望30000篇，实际{len(subset)}"

    # ── 加载/生成向量 ──
    if os.path.exists(VECTOR_FILE) and os.path.exists(CHUNK_IDS_FILE):
        print(f'加载已有向量: {VECTOR_FILE}')
        test_vectors = np.load(VECTOR_FILE)
        chunk_ids = np.load(CHUNK_IDS_FILE).tolist()
    else:
        print('生成文档向量...')
        vecs = []
        chunk_ids = []
        for i in tqdm(range(0, len(doc_texts), BATCH), desc="文档向量"):
            batch = doc_texts[i:i + BATCH]
            bv = generate_embeddings(batch, return_dense=True)
            vecs.extend(bv)
            chunk_ids.extend([doc['_id'] for doc in subset[i:i + BATCH]])
        test_vectors = np.array([v['dense'] for v in vecs])
        os.makedirs(os.path.dirname(VECTOR_FILE), exist_ok=True)
        np.save(VECTOR_FILE, test_vectors)
        np.save(CHUNK_IDS_FILE, np.array(chunk_ids))
    print(f'文档向量 shape: {test_vectors.shape}')

    text_info_list = [{'content': t} for t in doc_texts]

    # ── 生成查询向量 ──
    query_texts = [q.get('text', '') for q in queries]
    q_vecs_list = []
    for i in tqdm(range(0, len(query_texts), BATCH), desc="查询向量"):
        batch = query_texts[i:i + BATCH]
        bv = generate_embeddings(batch, return_dense=True)
        q_vecs_list.extend(bv)
    qvecs = np.array([v['dense'] for v in q_vecs_list]) if q_vecs_list else None
    print(f'查询向量 shape: {qvecs.shape}')

    # ==================== Phase 1: 初始化加密器（全局复用） ====================
    print("\n" + "=" * 70)
    print("Phase 1: 初始化加密管理器（全局复用）")
    print("=" * 70)

    aes_start = time.time()
    aes_encryptor = AESEncryptionManager(user_key="test_user_key_12345678")
    print(f"AES 初始化: {time.time() - aes_start:.2f}s")

    he_start = time.time()
    he_manager = HEEncryptionManager()
    print(f"HE  初始化: {time.time() - he_start:.2f}s")

    public_context_bytes = he_manager.get_public_context()

    # HE 加密所有查询向量（全局复用）
    print("HE 加密查询向量...")
    encrypted_qvecs = []
    for qv in tqdm(qvecs, desc="HE加密查询"):
        enc = he_manager.encrypt_vector(qv)
        encrypted_qvecs.append(enc.serialize())
    print(f"已加密 {len(encrypted_qvecs)} 个查询向量")

    # ==================== Phase 2: AES 加密文档（全局复用） ====================
    print("\n" + "=" * 70)
    print("Phase 2: AES 加密文档向量 & 内容（全局复用）")
    print("=" * 70)

    _GLOBAL_ENCRYPTED_VECTORS = []
    for vec in tqdm(test_vectors, desc="AES加密向量"):
        ciphertext, tag = aes_encryptor.encrypt_vector(vec)
        _GLOBAL_ENCRYPTED_VECTORS.append({'ciphertext': ciphertext, 'tag': tag})

    all_contents = [ti['content'] for ti in text_info_list]
    encrypted_contents = aes_encryptor.encrypt_contents(all_contents)
    _GLOBAL_ENCRYPTED_TEXT_INFO = [{'content': c} for c in encrypted_contents]
    print(f"已加密 {len(_GLOBAL_ENCRYPTED_VECTORS)} 个向量, {len(_GLOBAL_ENCRYPTED_TEXT_INFO)} 个文本")

    # ==================== Phase 3: 超参数网格搜索 ====================
    print("\n" + "=" * 70)
    print("Phase 3: 超参数网格搜索")
    print("=" * 70)

    client_reranker = ClientSideReranker(
        user_key="test_user_key_12345678",
        enable_keyword_matching=False,
    )

    configs = EXPERIMENT_CONFIGS
    if QUICK_TEST_N is not None:
        configs = configs[:QUICK_TEST_N]
        print(f"⚠️ 快速测试模式：仅跑前 {QUICK_TEST_N} 个配置")

    START_FROM = 11
    if START_FROM > 0:
        configs = configs[START_FROM:]
        print(f"⏭ 从第 {START_FROM + 1} 个实验开始运行，共 {len(configs)} 个配置")

    all_results = []
    best_recall = {'value': -1, 'config': None}
    best_speed = {'value': float('inf'), 'config': None}

    for idx, (depth, branch, max_cluster_size, topk_coarse, label) in enumerate(configs):
        n_clusters_est = branch ** depth
        avg_docs_est = 30000 / n_clusters_est
        print(f"\n--- [{idx + START_FROM + 1}/{len(EXPERIMENT_CONFIGS)}] {label} ---")
        print(f"    tree_depth={depth}, branching_factor={branch}, "
              f"max_cluster_size={max_cluster_size}, topk_coarse={topk_coarse}")
        print(f"    预估: {n_clusters_est} 个叶子簇, 每簇约 {avg_docs_est:.0f} 文档")

        try:
            r = run_single_config(
                depth, branch, max_cluster_size, topk_coarse, label,
                doc_texts, test_vectors, chunk_ids, text_info_list,
                queries, qrels, qvecs, encrypted_qvecs,
                aes_encryptor, he_manager, public_context_bytes,
                client_reranker,
            )
            all_results.append(r)

            # 打印单次结果
            print(f"   ✅ 实际叶子簇={r.get('n_clusters', '?')} | "
                  f"Recall={r['recall']:.4f} | "
                  f"Precision={r['precision']:.4f} | "
                  f"NDCG@50={r['ndcg@50']:.4f} | "
                  f"MAP={r['map']:.4f} | "
                  f"检索耗时={r['avg_retrieval_time_sec']:.4f}s | "
                  f"聚类耗时={r['cluster_time']:.2f}s")

            # 追踪最佳
            if r['recall'] > best_recall['value']:
                best_recall = {'value': r['recall'], 'config': r}
            if r['avg_retrieval_time_sec'] < best_speed['value']:
                best_speed = {'value': r['avg_retrieval_time_sec'], 'config': r}

        except Exception as e:
            print(f"   ❌ 失败: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                'label': label,
                'tree_depth': depth,
                'branching_factor': branch,
                'max_cluster_size': max_cluster_size,
                'topk_coarse': topk_coarse,
                'error': str(e),
            })

    # ==================== Phase 4: 输出结果 ====================
    print("\n" + "=" * 70)
    print("Phase 4: 实验结果汇总")
    print("=" * 70)

    # ── 保存 CSV ──
    fieldnames = [
        'label', 'tree_depth', 'branching_factor', 'max_cluster_size', 'topk_coarse',
        'n_clusters', 'n_queries',
        'recall', 'precision', 'f1', 'ndcg@50', 'map',
        'avg_retrieval_time_sec', 'total_retrieval_time_sec',
        'cluster_time', 'index_time', 'encrypt_centroid_time',
        'error',
    ]
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)
    print(f"详细结果已保存: {OUT_CSV}")

    # ── 终端汇总表格 ──
    valid = [r for r in all_results if 'error' not in r]
    if not valid:
        print("\n❌ 所有配置均失败，无法生成汇总")
        return

    # 按召回率排序
    by_recall = sorted(valid, key=lambda x: x['recall'], reverse=True)
    # 按耗时排序
    by_speed = sorted(valid, key=lambda x: x['avg_retrieval_time_sec'])

    print(f"\n{'='*100}")
    print("完整实验结果（按召回率降序）")
    print(f"{'='*100}")
    header = f"{'配置':<32} {'深度':<5} {'分支':<5} {'簇上限':<7} {'粗筛':<5} {'簇数':<6} {'Recall':<8} {'Prec':<8} {'NDCG':<8} {'MAP':<8} {'检索耗时':<10}"
    print(header)
    print("-" * 100)
    for r in by_recall:
        print(f"{r['label']:<32} {r['tree_depth']:<5} {r['branching_factor']:<5} "
              f"{r['max_cluster_size']:<7} {r['topk_coarse']:<5} {r.get('n_clusters', '?'):<6} "
              f"{r['recall']:<8.4f} {r['precision']:<8.4f} {r['ndcg@50']:<8.4f} "
              f"{r['map']:<8.4f} {r['avg_retrieval_time_sec']:<10.4f}")
    print("-" * 100)

    # ── Top 榜单 ──
    print(f"\n{'='*60}")
    print("🏆 TOP 榜单")
    print(f"{'='*60}")

    print(f"\n【高召回率 TOP 5】")
    print(f"{'排名':<5} {'配置':<40} {'Recall':<8} {'Precision':<8} {'耗时(s)':<10}")
    for i, r in enumerate(by_recall[:5], 1):
        flag = " ★最佳" if i == 1 else ""
        print(f"{i:<5} {r['label']:<40} {r['recall']:<8.4f} {r['precision']:<8.4f} {r['avg_retrieval_time_sec']:<10.4f}{flag}")

    print(f"\n【最短检索时间 TOP 5】")
    print(f"{'排名':<5} {'配置':<40} {'Recall':<8} {'耗时(s)':<10} {'节省比例':<10}")
    baseline_time = by_recall[-1]['avg_retrieval_time_sec'] if by_recall else 1.0  # 最慢作为基准
    if baseline_time == 0:
        baseline_time = 1.0
    for i, r in enumerate(by_speed[:5], 1):
        savings = (1 - r['avg_retrieval_time_sec'] / baseline_time) * 100 if baseline_time > 0 else 0
        flag = " ★最快" if i == 1 else ""
        print(f"{i:<5} {r['label']:<40} {r['recall']:<8.4f} {r['avg_retrieval_time_sec']:<10.4f} {savings:<9.1f}%{flag}")

    print(f"\n【最佳折中 (Recall×0.5 + Speed×0.5) TOP 5】")
    # 归一化后计算综合得分
    max_recall = max(r['recall'] for r in valid)
    min_time = min(r['avg_retrieval_time_sec'] for r in valid)
    max_time = max(r['avg_retrieval_time_sec'] for r in valid)
    if max_time == min_time:
        max_time = min_time + 1e-6
    for r in valid:
        norm_recall = r['recall'] / max_recall if max_recall > 0 else 0
        norm_speed = 1 - (r['avg_retrieval_time_sec'] - min_time) / (max_time - min_time)
        r['_score'] = 0.5 * norm_recall + 0.5 * norm_speed
    by_balanced = sorted(valid, key=lambda x: x['_score'], reverse=True)
    for i, r in enumerate(by_balanced[:5], 1):
        flag = " ★最佳折中" if i == 1 else ""
        print(f"{i:<5} {r['label']:<40} Recall={r['recall']:.4f}  耗时={r['avg_retrieval_time_sec']:.4f}s  "
              f"综合分={r['_score']:.3f}{flag}")

    print(f"\n{'='*60}")
    print(f"总配置数: {len(configs)}, 成功: {len(valid)}, 失败: {len(all_results)-len(valid)}")
    print(f"结果文件: {OUT_CSV}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()