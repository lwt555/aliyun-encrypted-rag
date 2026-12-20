#!/usr/bin/env python3
"""
参数调优测试脚本：测试不同top_k、粗检索簇数量和聚类参数下的平均召回率和平均时间
输出: test_reports/test_logs/parameter_tuning_results.csv
"""
import os
import csv
import sys
import logging
import json
import numpy as np
import time
from collections import defaultdict
from tqdm import tqdm

# 重定向所有输出到 /dev/null，只保留 tqdm 进度条和最终结果
class SuppressOutput:
    def __init__(self):
        self.old_stdout = sys.stdout
    def __enter__(self):
        # 只重定向stdout，保留stderr给tqdm使用
        sys.stdout = open(os.devnull, 'w')
    def __exit__(self, *args):
        sys.stdout.close()
        sys.stdout = self.old_stdout

# 初始化日志记录器，只输出到文件
logging.basicConfig(
    level=logging.ERROR,  # 只记录错误信息
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'run_parameter_tuning.log'), encoding='utf-8')
    ]
)
logger = logging.getLogger('run_parameter_tuning')

# 禁用 tqdm 的自动日志记录
tqdm_logger = logging.getLogger('tqdm')
tqdm_logger.setLevel(logging.ERROR)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from tests.integration_tests import NQDataLoader
from encrypted_retrieval.vector_cluster import VectorClusterManager

# 使用/tmp目录保存向量文件，避免磁盘空间不足问题
TEMP_DIR = '/tmp/encrypt_rag'
# 确保目录存在
os.makedirs(TEMP_DIR, exist_ok=True)

OUT_RESULTS = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'parameter_tuning_results.csv')
VECTOR_FILE = os.path.join(TEMP_DIR, 'corpus_vectors.npy')
CHUNK_IDS_FILE = os.path.join(TEMP_DIR, 'chunk_ids.npy')

BATCH = 1000  # 增加批次大小，提高GPU利用率


def load_data():
    """加载测试数据"""
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq')
    # 支持通过环境变量 SAMPLE_SIZE 控制采样规模（默认 2000），传入空表示不采样（全部）
    SAMPLE_SIZE = os.environ.get('SAMPLE_SIZE')
    if SAMPLE_SIZE is None:
        sample_size = 2000
    else:
        try:
            sample_size = int(SAMPLE_SIZE)
        except Exception:
            sample_size = None

    loader = NQDataLoader(DATA_DIR)
    # load queries with sample_size, but load full corpus separately
    queries, _, qrels = loader.load_all(sample_size=sample_size)
    
    # load corpus separately
    fixed_path = os.path.join(DATA_DIR, 'corpus_fixed.json')
    corpus = None
    if os.path.exists(fixed_path):
        with open(fixed_path, 'r', encoding='utf-8') as f:
            corpus_list = json.load(f)
        corpus = {doc['_id']: doc for doc in corpus_list}
    else:
        corpus_json = os.path.join(DATA_DIR, 'corpus.json')
        corpus_jsonl = os.path.join(DATA_DIR, 'corpus.jsonl')
        if os.path.exists(corpus_json):
            with open(corpus_json, 'r', encoding='utf-8') as f:
                corpus_list = json.load(f)
            corpus = {doc['_id']: doc for doc in corpus_list}
        elif os.path.exists(corpus_jsonl):
            # load jsonl
            corpus_list = []
            with open(corpus_jsonl, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        corpus_list.append(json.loads(line))
            corpus = {doc['_id']: doc for doc in corpus_list}
        else:
            logger.error('未找到语料文件，退出')
            return None, None, None
    
    return queries, corpus, qrels


def generate_vectors(doc_texts, subset):
    """生成或加载文档向量"""
    try:
        from encrypted_retrieval.sentence_transformers_embedding import generate_embeddings
    except Exception as e:
        logger.error('错误：无法导入 sentence_transformers_embedding:', e)
        raise SystemExit(1)

    # 检查是否已存在向量缓存
    if os.path.exists(VECTOR_FILE) and os.path.exists(CHUNK_IDS_FILE):
        print('检测到向量缓存文件，直接加载...')
        test_vectors = np.load(VECTOR_FILE)
        chunk_ids = np.load(CHUNK_IDS_FILE).tolist()
        print(f'已加载 {len(test_vectors)} 个文档向量')
        return test_vectors, chunk_ids
    else:
        print('未检测到向量缓存，开始生成...')
        vectors_list = []
        
        # 断点续传：检查是否有部分生成的向量
        start_idx = 0
        
        # 定义所有可能的临时文件路径
        temp_file_candidates = [
            (VECTOR_FILE + '.temp.npy', CHUNK_IDS_FILE + '.temp.npy'),
            (VECTOR_FILE.replace('.npy', '.temp.npy'), CHUNK_IDS_FILE.replace('.npy', '.temp.npy')),
            (VECTOR_FILE + '.temp', CHUNK_IDS_FILE + '.temp')
        ]
        
        # 检查是否存在有效的临时文件组合
        temp_vectors = None
        temp_chunk_ids = None
        for vector_candidate, chunk_ids_candidate in temp_file_candidates:
            if os.path.exists(vector_candidate) and os.path.exists(chunk_ids_candidate):
                print(f'检测到临时文件：{vector_candidate} 和 {chunk_ids_candidate}')
                temp_vectors = np.load(vector_candidate)
                temp_chunk_ids = np.load(chunk_ids_candidate).tolist()
                break
        
        if temp_vectors is not None and temp_chunk_ids is not None:
            print('检测到未完成的向量生成，继续从上次中断处生成...')
            start_idx = len(temp_chunk_ids)
            vectors_list = [{'dense': v} for v in temp_vectors]
            chunk_ids = temp_chunk_ids
            print(f'已恢复 {start_idx} 个文档向量，从第 {start_idx} 个文档继续生成...')
        else:
            chunk_ids = []
        
        # 边生成边保存，每处理10个批次保存一次
        save_interval = 10
        batches_processed = 0
        
        # 计算总批次数和初始批次偏移量
        total_batches = (len(doc_texts) + BATCH - 1) // BATCH
        initial_batch = start_idx // BATCH if start_idx > 0 else 0
        
        for i in tqdm(range(start_idx, len(doc_texts), BATCH), desc="生成文档向量", initial=initial_batch, total=total_batches):
            batch = doc_texts[i:i+BATCH]
            batch_vectors = generate_embeddings(batch, return_dense=True)
            vectors_list.extend(batch_vectors)
            chunk_ids.extend([doc['_id'] for doc in subset[i:i+BATCH]])
            
            batches_processed += 1
            
            # 定期保存进度
            if batches_processed % save_interval == 0 or i + BATCH >= len(doc_texts):
                os.makedirs(os.path.dirname(VECTOR_FILE), exist_ok=True)
                temp_vectors = np.array([v['dense'] for v in vectors_list])
                
                # 使用正确的临时文件格式：*.temp.npy
                temp_save_vector_file = VECTOR_FILE.replace('.npy', '.temp.npy')
                temp_save_chunk_ids_file = CHUNK_IDS_FILE.replace('.npy', '.temp.npy')
                
                np.save(temp_save_vector_file, temp_vectors)
                np.save(temp_save_chunk_ids_file, np.array(chunk_ids))
                print(f'已保存进度: {len(temp_vectors)} / {len(doc_texts)} 个文档向量')
        
        # 生成完成后，将临时文件重命名为正式文件
        test_vectors = np.array([v['dense'] for v in vectors_list])
        os.makedirs(os.path.dirname(VECTOR_FILE), exist_ok=True)
        np.save(VECTOR_FILE, test_vectors)
        np.save(CHUNK_IDS_FILE, np.array(chunk_ids))
        
        # 删除临时文件，支持多种格式
        all_temp_files = [
            VECTOR_FILE + '.temp.npy',
            CHUNK_IDS_FILE + '.temp.npy',
            VECTOR_FILE.replace('.npy', '.temp.npy'),
            CHUNK_IDS_FILE.replace('.npy', '.temp.npy'),
            VECTOR_FILE + '.temp',
            CHUNK_IDS_FILE + '.temp'
        ]
        
        for temp_file in all_temp_files:
            if os.path.exists(temp_file):
                os.remove(temp_file)
                print(f'已删除临时文件：{temp_file}')
        
        print(f'已保存 {len(test_vectors)} 个文档向量到 {VECTOR_FILE}')
        return test_vectors, chunk_ids


def test_parameter_combination(queries, qrels, test_vectors, chunk_ids, doc_texts, top_k, top_k_coarse, cluster_params):
    """测试特定参数组合的性能"""
    print(f"\n测试参数: top_k={top_k}, top_k_coarse={top_k_coarse}, 聚类参数={cluster_params}")
    
    # build cluster and index
    text_info_list = [{'content': t} for t in doc_texts]
    cluster = VectorClusterManager(
        max_cluster_size=cluster_params['max_cluster_size'],
        tree_depth=cluster_params['tree_depth'],
        branching_factor=cluster_params['branching_factor']
    )
    cluster.cluster_vectors(test_vectors)
    cluster.build_index(chunk_ids, text_info_list)

    # build hierarchical tree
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
    from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever
    from encrypted_retrieval.client_reranker import ClientSideReranker
    
    # Initialize client reranker with English model - 禁用重排序测试基础检索
    reranker = ClientSideReranker(
        user_key="test_user_key_12345678",  # 满足至少8个字符的密钥要求
        enable_keyword_matching=True  # 禁用关键词匹配和重排序
    )
    
    retriever = EnhancedSecureRetriever(
        hierarchical_cluster_tree=hierarchical_tree, 
        weak_encryptor=None, 
        aes_encryptor=None, 
        client_reranker=reranker, 
        cache_size=100, 
        enable_async=False
    )

    # 为所有查询生成向量（分批）
    query_texts = [q.get('text', '') for q in queries]
    try:
        from encrypted_retrieval.sentence_transformers_embedding import generate_embeddings
    except Exception as e:
        logger.error('错误：无法导入 sentence_transformers_embedding:', e)
        raise SystemExit(1)
    
    q_vectors_list = []
    for i in tqdm(range(0, len(query_texts), BATCH), desc="生成查询向量"):
        batch = query_texts[i:i+BATCH]
        batch_vecs = generate_embeddings(batch, return_dense=True)
        q_vectors_list.extend(batch_vecs)
    
    # 保证向量矩阵维度一致
    if q_vectors_list:
        qvecs = np.array([v['dense'] for v in q_vectors_list])
    else:
        qvecs = None

    # run retrieval for all queries and compute metrics
    total_time = 0
    recall_sum = 0
    precision_sum = 0
    f1_sum = 0
    total_queries = len(queries)
    
    for idx, q in tqdm(enumerate(queries), desc="执行检索测试"):
        qid = q.get('_id')
        qtext = q.get('text')
        rels = [d for d,_ in qrels.get(qid, [])]
        # use generated query vector if available
        if qvecs is not None and idx < len(qvecs):
            qvec = qvecs[idx]
        else:
            qvec = np.random.randn(test_vectors.shape[1]) if test_vectors.size else np.random.randn(1024)
        
        # 测量检索时间
        start_time = time.time()
        results, metrics = retriever.retrieve(query_text=qtext, query_vector=qvec, top_k=top_k, top_k_coarse=top_k_coarse)
        end_time = time.time()
        total_time += (end_time - start_time)
        
        topk = []
        
        # 处理不同类型的results
        if isinstance(results, list):
            topk = [r.chunk_id if hasattr(r, 'chunk_id') else str(r) for r in results[:top_k]]
        elif isinstance(results, dict):
            items = results.get('items') if isinstance(results, dict) else None
            if items:
                for it in items:
                    topk.append(it.get('chunk_id') or it.get('encrypted_content_id'))
        else:
            # 尝试直接转换为列表
            try:
                topk = [str(results)]
            except:
                pass
        
        # 确保只取top_k个结果
        topk = topk[:top_k]
        relevant_docs = set(rels)
        retrieved_docs = set(topk)
        
        # 计算 Recall@k
        if relevant_docs:
            recall = len(relevant_docs & retrieved_docs) / len(relevant_docs)
        else:
            recall = 0.0
        
        # 计算 Precision@k
        if retrieved_docs:
            precision = len(relevant_docs & retrieved_docs) / len(retrieved_docs)
        else:
            precision = 0.0
        
        # 计算 F1 分数
        if recall + precision > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        recall_sum += recall
        precision_sum += precision
        f1_sum += f1
    
    # 计算平均值
    avg_recall = recall_sum / total_queries if total_queries else 0
    avg_precision = precision_sum / total_queries if total_queries else 0
    avg_f1 = f1_sum / total_queries if total_queries else 0
    avg_time = total_time / total_queries if total_queries else 0
    
    print(f"测试结果: 平均召回率: {avg_recall:.4f}, 平均精确率: {avg_precision:.4f}, 平均F1分数: {avg_f1:.4f}, 平均查询时间: {avg_time:.4f}秒")
    
    return {
        'top_k': top_k,
        'top_k_coarse': top_k_coarse,
        'max_cluster_size': cluster_params['max_cluster_size'],
        'tree_depth': cluster_params['tree_depth'],
        'branching_factor': cluster_params['branching_factor'],
        'avg_recall': avg_recall,
        'avg_precision': avg_precision,
        'avg_f1': avg_f1,
        'avg_time': avg_time,
        'total_queries': total_queries
    }


def main():
    with SuppressOutput():
        # 1. 加载数据
        print("加载测试数据...")
        queries, corpus, qrels = load_data()
        if queries is None or corpus is None or qrels is None:
            print("数据加载失败，退出")
            return
        
        print(f"加载查询数量: {len(queries)}, qrels条目数量: {sum(len(v) for v in qrels.values())}")
        
        # 准备文档数据
        subset = list(corpus.values())
        doc_texts = [doc.get('text', doc.get('content', '')) for doc in subset]
        original_chunk_ids = [doc['_id'] for doc in subset]
        print(f"实际处理的文档数量: {len(doc_texts)}")
        
        # 2. 生成或加载向量
        test_vectors, chunk_ids = generate_vectors(doc_texts, subset)
        
        # 3. 定义测试参数组合
        test_configs = {
            'top_k_values': [10, 15, 20],
            'top_k_coarse_values': [10, 20, 30],
            'clustering_params': [
                {'max_cluster_size': 100, 'tree_depth': 3, 'branching_factor': 7},
                {'max_cluster_size': 90, 'tree_depth': 3, 'branching_factor': 8},
                {'max_cluster_size': 80, 'tree_depth': 3, 'branching_factor': 9}
            ]
        }
        
        # 4. 执行所有参数组合测试
        all_results = []
        total_combinations = (len(test_configs['top_k_values']) * 
                             len(test_configs['top_k_coarse_values']) * 
                             len(test_configs['clustering_params']))
        print(f"\n总测试组合数: {total_combinations}")
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(OUT_RESULTS), exist_ok=True)
        
        # 检查文件是否存在，决定是否写入表头
        file_exists = os.path.exists(OUT_RESULTS)
        
        for top_k in test_configs['top_k_values']:
            for top_k_coarse in test_configs['top_k_coarse_values']:
                for cluster_params in test_configs['clustering_params']:
                    result = test_parameter_combination(
                        queries, qrels, test_vectors, chunk_ids, doc_texts,
                        top_k, top_k_coarse, cluster_params
                    )
                    all_results.append(result)
                    
                    # 5. 增量写入结果到CSV文件
                    with open(OUT_RESULTS, 'a' if file_exists else 'w', encoding='utf-8', newline='') as f:
                        fieldnames = ['top_k', 'top_k_coarse', 'max_cluster_size', 'tree_depth', 'branching_factor', 
                                     'avg_recall', 'avg_precision', 'avg_f1', 'avg_time', 'total_queries']
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        
                        # 第一次写入时添加表头
                        if not file_exists:
                            writer.writeheader()
                            file_exists = True
                        
                        writer.writerow(result)
                    
                    print(f"\n已保存结果到 {OUT_RESULTS}")
        
        # 6. 输出最佳结果
        sys.stdout = sys.__stdout__  # 恢复标准输出
        print(f"\n\n参数调优测试完成！结果已保存到 {OUT_RESULTS}")
        
        # 按召回率排序，找出最佳参数组合
        all_results.sort(key=lambda x: x['avg_recall'], reverse=True)
        print("\n按召回率排序的最佳参数组合：")
        for i, result in enumerate(all_results[:5]):
            print(f"\n第{i+1}名：")
            print(f"  top_k: {result['top_k']}, top_k_coarse: {result['top_k_coarse']}")
            print(f"  聚类参数: max_cluster_size={result['max_cluster_size']}, tree_depth={result['tree_depth']}, branching_factor={result['branching_factor']}")
            print(f"  平均召回率: {result['avg_recall']:.4f}, 平均精确率: {result['avg_precision']:.4f}, 平均F1分数: {result['avg_f1']:.4f}")
            print(f"  平均查询时间: {result['avg_time']:.4f}秒")
        
        # 按查询时间排序，找出最快的参数组合
        all_results.sort(key=lambda x: x['avg_time'])
        print("\n\n按查询时间排序的最佳参数组合：")
        for i, result in enumerate(all_results[:5]):
            print(f"\n第{i+1}名：")
            print(f"  top_k: {result['top_k']}, top_k_coarse: {result['top_k_coarse']}")
            print(f"  聚类参数: max_cluster_size={result['max_cluster_size']}, tree_depth={result['tree_depth']}, branching_factor={result['branching_factor']}")
            print(f"  平均召回率: {result['avg_recall']:.4f}, 平均精确率: {result['avg_precision']:.4f}, 平均F1分数: {result['avg_f1']:.4f}")
            print(f"  平均查询时间: {result['avg_time']:.4f}秒")
        
        sys.stdout = open(os.devnull, 'w')  # 恢复重定向


if __name__ == '__main__':
    main()
