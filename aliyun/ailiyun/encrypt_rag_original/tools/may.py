#!/usr/bin/env python3
"""
构建包含所有 qrels 指定文档的子语料，重建索引并运行检索评估（Recall@k 和 Precision@k）。
输出: test_reports/test_logs/accuracy_qrels_included.csv
"""
import os
import csv
import sys
import logging
import json
import numpy as np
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
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'run_qrels_included.log'), encoding='utf-8')
    ]
)
logger = logging.getLogger('run_qrels_included')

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
import os
os.makedirs(TEMP_DIR, exist_ok=True)

OUT_ACC = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'accuracy_qrels_included.csv')
VECTOR_FILE = os.path.join(TEMP_DIR, 'corpus_vectors.npy')
CHUNK_IDS_FILE = os.path.join(TEMP_DIR, 'chunk_ids.npy')

BATCH = 1000  # 增加批次大小，提高GPU利用率
TOPK = 20


def main():
    with SuppressOutput():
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
        # logger.info(f"Loaded queries: {len(queries)}, qrels entries: {sum(len(v) for v in qrels.values())}")

        qrels_ids = set()
        for rels in tqdm(qrels.values(), desc="收集相关文档ID"):
            for docid, _ in rels:
                qrels_ids.add(docid)
        # logger.info(f"unique qrels doc ids: {len(qrels_ids)}")

        # load full corpus file separately (ignore sample_size)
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
                return

        # 使用完整语料库构建索引，不进行筛选
        subset = list(corpus.values())
        if not subset:
            logger.error('语料库为空，退出')
            return

        doc_texts = [doc.get('text', doc.get('content', '')) for doc in subset]
        chunk_ids = [doc['_id'] for doc in subset]
        # logger.info(f"实际处理的文档数量: {len(doc_texts)}")

        # generate embeddings with caching
        try:
            from encrypted_retrieval.sentence_transformers_embedding import generate_embeddings
        except Exception as e:
            logger.error('错误：无法导入 sentence_transformers_embedding:', e)
            raise SystemExit(1)

        # 导入加密模块
        from encrypted_retrieval.encryption import AESEncryptionManager
        
        # 初始化AES加密管理器，用于向量加密
        aes_encryptor = AESEncryptionManager(user_key="test_user_key_12345678")
        print("✅ AES加密管理器初始化完成，用于文档向量加密")

        # 定义加密向量存储路径
        VECTOR_FILE_ENCRYPTED = VECTOR_FILE.replace('.npy', '_encrypted.pkl')
        VECTOR_FILE_TAGS = VECTOR_FILE.replace('.npy', '_tags.pkl')
        
        # 检查是否已存在加密向量缓存
        if os.path.exists(VECTOR_FILE_ENCRYPTED) and os.path.exists(VECTOR_FILE_TAGS) and os.path.exists(CHUNK_IDS_FILE):
            print('检测到加密向量缓存文件，开始解密...')
            
            # 加载加密向量和标签
            import pickle
            with open(VECTOR_FILE_ENCRYPTED, 'rb') as f:
                encrypted_vectors = pickle.load(f)
            with open(VECTOR_FILE_TAGS, 'rb') as f:
                tags = pickle.load(f)
            
            # 解密向量
            test_vectors_list = []
            for ciphertext, tag in tqdm(zip(encrypted_vectors, tags), desc="解密文档向量"):
                decrypted_vec = aes_encryptor.decrypt_vector(ciphertext, tag)
                test_vectors_list.append(decrypted_vec)
            
            test_vectors = np.array(test_vectors_list)
            chunk_ids = np.load(CHUNK_IDS_FILE).tolist()
            print(f'已解密并加载 {len(test_vectors)} 个文档向量')
        else:
            print('未检测到加密向量缓存，开始生成...')
            vectors_list = []
            import time
            
            # 断点续传：检查是否有部分生成的向量
            # 支持多种临时文件格式：
            # 1. 原来的错误格式：*.npy.temp.npy（兼容旧文件）
            # 2. 新格式：*.temp.npy（正确格式）
            start_idx = 0
            
            # 定义所有可能的临时文件路径
            temp_file_candidates = [
                # 格式1：原来的错误命名格式
                (VECTOR_FILE + '.temp.npy', CHUNK_IDS_FILE + '.temp.npy'),
                # 格式2：正确的临时文件格式
                (VECTOR_FILE.replace('.npy', '.temp.npy'), CHUNK_IDS_FILE.replace('.npy', '.temp.npy')),
                # 格式3：旧代码中使用的格式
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
            
            # 边生成边保存，每处理10个批次保存一次（提高保存频率，确保断点续传可靠性）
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
                
                # 定期保存进度（使用明文临时文件，断点续传）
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
            
            # 加密文档向量
            print('开始加密文档向量...')
            import pickle
            encrypted_vectors = []
            tags = []
            
            for vec in tqdm(test_vectors, desc="加密文档向量"):
                ciphertext, tag = aes_encryptor.encrypt_vector(vec)
                encrypted_vectors.append(ciphertext)
                tags.append(tag)
            
            # 保存加密向量和标签
            os.makedirs(os.path.dirname(VECTOR_FILE), exist_ok=True)
            with open(VECTOR_FILE_ENCRYPTED, 'wb') as f:
                pickle.dump(encrypted_vectors, f)
            with open(VECTOR_FILE_TAGS, 'wb') as f:
                pickle.dump(tags, f)
            np.save(CHUNK_IDS_FILE, np.array(chunk_ids))
            
            # 删除临时文件，支持多种格式
            all_temp_files = [
                # 格式1：原来的错误格式
                VECTOR_FILE + '.temp.npy',
                CHUNK_IDS_FILE + '.temp.npy',
                # 格式2：正确的临时文件格式
                VECTOR_FILE.replace('.npy', '.temp.npy'),
                CHUNK_IDS_FILE.replace('.npy', '.temp.npy'),
                # 格式3：旧代码中使用的格式
                VECTOR_FILE + '.temp',
                CHUNK_IDS_FILE + '.temp'
            ]
            
            for temp_file in all_temp_files:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                    print(f'已删除临时文件：{temp_file}')
            
            # 删除可能存在的明文向量文件
            if os.path.exists(VECTOR_FILE):
                os.remove(VECTOR_FILE)
                print(f'已删除明文向量文件：{VECTOR_FILE}')
            
            print(f'已保存 {len(encrypted_vectors)} 个加密文档向量到 {VECTOR_FILE_ENCRYPTED}')

        # build cluster and index - 恢复原来的聚类参数
        text_info_list = [{'content': t} for t in doc_texts]
        cluster = VectorClusterManager(max_cluster_size=90, tree_depth=3, branching_factor=8)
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
            enable_keyword_matching=False  # 禁用关键词匹配和重排序
        )
        
        # 初始化加密管理器
        try:
            from encrypted_retrieval.weak_encryption import WeakEncryptionForCenters
            from encrypted_retrieval.encryption import AESEncryptionManager
            
            # 初始化弱加密器，用于聚类中心点加密
            weak_encryptor = WeakEncryptionForCenters(encryption_strength=0.2, random_state=42)
            
            # 初始化AES加密器，用于内容加密
            aes_encryptor = AESEncryptionManager(user_key="test_user_key_12345678")
            
            print("✅ 加密管理器初始化完成")
        except Exception as e:
            print(f"⚠️ 加密管理器初始化失败，使用模拟加密: {e}")
            weak_encryptor = None
            aes_encryptor = None
        
        # 禁用缓存机制，设置cache_size为0
        retriever = EnhancedSecureRetriever(hierarchical_cluster_tree=hierarchical_tree, weak_encryptor=weak_encryptor, aes_encryptor=aes_encryptor, client_reranker=reranker, cache_size=0, enable_async=False)

        # 为所有查询生成向量（分批），避免使用随机向量导致评估失真
        query_texts = [q.get('text', '') for q in queries]
        q_vectors_list = []
        import time
        for i in tqdm(range(0, len(query_texts), BATCH), desc="生成查询向量"):
            batch = query_texts[i:i+BATCH]
            batch_vecs = generate_embeddings(batch, return_dense=True)
            q_vectors_list.extend(batch_vecs)
        # 保证向量矩阵维度一致
        if q_vectors_list:
            qvecs = np.array([v['dense'] for v in q_vectors_list])
        else:
            qvecs = None

        # run retrieval for all queries and compute recall@TOPK
        rows = []
        total_time = 0  # 总检索时间
        for idx, q in tqdm(enumerate(queries), desc="执行检索测试"):
            qid = q.get('_id')
            qtext = q.get('text')
            rels = [d for d,_ in qrels.get(qid, [])]
            # use generated query vector if available
            if qvecs is not None and idx < len(qvecs):
                qvec = qvecs[idx]
            else:
                qvec = np.random.randn(test_vectors.shape[1]) if test_vectors.size else np.random.randn(1024)
            
            # 记录检索开始时间
            import time
            start_time = time.time()
            results, metrics = retriever.retrieve(query_text=qtext, query_vector=qvec, top_k=TOPK, top_k_coarse=30)
            # 计算检索耗时
            retrieval_time = time.time() - start_time
            total_time += retrieval_time
            
            topk = []
            
            # 调试：检查results的类型和内容
            if isinstance(results, list):
                topk = [r.chunk_id if hasattr(r, 'chunk_id') else str(r) for r in results[:TOPK]]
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
            relevant_docs = set(rels)
            retrieved_docs = set(topk)
            
            # 计算 Recall@k: 被召回的相关文档数 / 总相关文档数
            if relevant_docs:
                recall = len(relevant_docs & retrieved_docs) / len(relevant_docs)
            else:
                recall = 0.0
            
            # 计算 Precision@k: 被召回的相关文档数 / 被召回的文档总数
            if retrieved_docs:
                precision = len(relevant_docs & retrieved_docs) / len(retrieved_docs)
            else:
                precision = 0.0
            
            # 计算 F1 分数: 召回率和精确率的调和平均值
            if recall + precision > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
            
            rows.append({'query_id': qid, 'query_text': qtext[:80], 'related': ';'.join(rels), 'topk': ';'.join(topk), 
                       'recall': recall, 'precision': precision, 'f1': f1, 'retrieval_time': retrieval_time})

        # write accuracy with retrieval time
        os.makedirs(os.path.dirname(OUT_ACC), exist_ok=True)
        with open(OUT_ACC, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['query_id','query_text','related','topk','recall','precision','f1','retrieval_time'])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

        # summary
        total = len(rows)
        recall_sum = sum(r['recall'] for r in rows)
        precision_sum = sum(r['precision'] for r in rows)
        f1_sum = sum(r['f1'] for r in rows)
        # 计算平均检索时间
        avg_retrieval_time = total_time / total if total else 0
        avg_recall = recall_sum / total if total else 0
        avg_precision = precision_sum / total if total else 0
        avg_f1 = f1_sum / total if total else 0
        # logger.info(f"evaluated_queries={total}, avg_recall={avg_recall:.4f}, avg_precision={avg_precision:.4f}, avg_f1={avg_f1:.4f}, avg_retrieval_time={avg_retrieval_time:.4f}")
        
        # 只在控制台输出最终结果，不记录到日志
        sys.stdout = sys.__stdout__  # 临时恢复标准输出
        print(f"测试完成: 评估了 {total} 个查询, 平均召回率: {avg_recall:.4f}, 平均精确率: {avg_precision:.4f}, 平均F1分数: {avg_f1:.4f}, 平均检索时间: {avg_retrieval_time:.4f}秒")
        sys.stdout = open(os.devnull, 'w')  # 恢复重定向

if __name__ == '__main__':
    import json
    main()
