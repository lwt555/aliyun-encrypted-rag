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
import math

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

# 使用数据盘保存向量文件，避免系统盘空间不足问题
TEMP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp_experiment_data')
os.makedirs(TEMP_DIR, exist_ok=True)

OUT_ACC = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'accuracy_qrels_included.csv')

BATCH = 16  # 减小批处理大小以避免 CUDA 内存溢出
TOPK = 200
TOPK_COARSE = 5  # 搜索4个聚类（16个中的4个），平衡召回率和速度
USE_GPU = True  # 禁用GPU，避免300k数据集显存溢出
N_PROBE = 25  # IVF 索引探测的簇数量，平衡召回率和速度
NUM_RUNS = 1 # 多次运行取平均值

# AI API 评估配置
ENABLE_AI_EVALUATION = False  # 是否启用 AI 评估
AI_EVALUATION_PROVIDER = "qwen"  # API 提供商: "openai", "qwen", "ollama", "mock"
AI_EVALUATION_API_KEY = "REDACTED_AI_EVAL_API_KEY"  # API 密钥
AI_EVALUATION_MODEL = "qwen3.5-flash"  # Qwen3.5-Flash 模型（高效实惠）
AI_EVALUATION_SAMPLE_SIZE = 10  # AI 评估采样数量（避免 API 调用过多）


def main():
    with SuppressOutput():
        # 使用项目相对路径
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        DATA_DIR = os.path.join(project_root, 'datasets_2', 'nq')
        # 支持通过环境变量 SAMPLE_SIZE 控制采样规模，默认 None 表示加载全部
        SAMPLE_SIZE = os.environ.get('SAMPLE_SIZE')
        if SAMPLE_SIZE is None:
            sample_size = None  # 加载全部数据
        else:
            try:
                sample_size = int(SAMPLE_SIZE)
            except Exception:
                sample_size = None

        # 根据数据集名称设置向量文件路径
        DATASET_NAME = '30k'
        VECTOR_FILE = os.path.join(TEMP_DIR, f'corpus_vectors_{DATASET_NAME}.npy')
        CHUNK_IDS_FILE = os.path.join(TEMP_DIR, f'chunk_ids_{DATASET_NAME}.npy')
        VECTOR_FILE_ENCRYPTED = VECTOR_FILE.replace('.npy', '_encrypted.pkl')
        VECTOR_FILE_TAGS = VECTOR_FILE.replace('.npy', '_tags.pkl')

        loader = NQDataLoader(DATA_DIR)
        queries = []
        try:
            queries_json = os.path.join(DATA_DIR, 'queries_30k.json')
            with open(queries_json, 'r', encoding='utf-8') as f:
                queries = json.load(f)
            if sample_size:
                queries = queries[:sample_size]
        except Exception as e:
            print(f"⚠️ 加载queries_30k.json失败: {e}")
            queries = []

        # 使用30k数据集对应的queries、qrels和corpus文件
        queries_30k_path = os.path.join(DATA_DIR, 'queries_30k.json')
        if os.path.exists(queries_30k_path):
            with open(queries_30k_path, 'r', encoding='utf-8') as f:
                queries = json.load(f)
            queries = queries[:47]
            query_ids = {q['_id'] for q in queries}
            print(f'已加载30k queries: {len(queries)} 个查询')

        qrels_30k_path = os.path.join(DATA_DIR, 'qrels', 'test_30k.tsv')
        if os.path.exists(qrels_30k_path):
            qrels = loader.load_qrels(qrels_30k_path)
            qrels = {k: v for k, v in qrels.items() if k in query_ids}
            print(f'已加载30k qrels: {len(qrels)} 个查询的相关性标注')

        qrels_ids = set()
        for rels in tqdm(qrels.values(), desc="收集相关文档ID"):
            for docid, _ in rels:
                qrels_ids.add(docid)

        # load full corpus file separately (ignore sample_size)
        # 使用30k数据集对应的corpus文件
        corpus_30k_path = os.path.join(DATA_DIR, 'corpus_30k.json')
        corpus = None
        if os.path.exists(corpus_30k_path):
            with open(corpus_30k_path, 'r', encoding='utf-8') as f:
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

        # 检查是否已存在明文向量文件
        if os.path.exists(VECTOR_FILE) and os.path.exists(CHUNK_IDS_FILE):
            print(f'检测到明文向量文件，直接加载：{VECTOR_FILE}')
            test_vectors = np.load(VECTOR_FILE)
            chunk_ids = np.load(CHUNK_IDS_FILE).tolist()
            print(f'✅ 已加载 {len(test_vectors)} 个明文文档向量')
        else:
            print('未检测到明文向量文件，开始生成...')
            vectors_list = []
            import time
            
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
            
            # 在指定百分比点保存进度：25%, 50%, 60%, 70%, 80%, 90%
            save_percentages = [0.25, 0.50, 0.60, 0.70, 0.80, 0.90]
            saved_percentages = set()
            batches_processed = 0
            total_batches = (len(doc_texts) + BATCH - 1) // BATCH
            initial_batch = start_idx // BATCH if start_idx > 0 else 0
            
            for i in tqdm(range(start_idx, len(doc_texts), BATCH), desc="生成文档向量", initial=initial_batch, total=total_batches):
                batch = doc_texts[i:i+BATCH]
                batch_vectors = generate_embeddings(batch, return_dense=True)
                vectors_list.extend(batch_vectors)
                chunk_ids.extend([doc['_id'] for doc in subset[i:i+BATCH]])
                
                batches_processed += 1
                current_progress = len(chunk_ids) / len(doc_texts)
                
                # 在指定百分比点保存进度
                for pct in save_percentages:
                    if current_progress >= pct and pct not in saved_percentages:
                        saved_percentages.add(pct)
                        os.makedirs(os.path.dirname(VECTOR_FILE), exist_ok=True)
                        temp_vectors = np.array([v['dense'] for v in vectors_list])
                        
                        temp_save_vector_file = VECTOR_FILE.replace('.npy', '.temp.npy')
                        temp_save_chunk_ids_file = CHUNK_IDS_FILE.replace('.npy', '.temp.npy')
                        
                        np.save(temp_save_vector_file, temp_vectors)
                        np.save(temp_save_chunk_ids_file, np.array(chunk_ids))
                        print(f'已保存进度 ({int(pct*100)}%): {len(temp_vectors)} / {len(doc_texts)} 个文档向量')
            
            # 生成完成后，保存明文向量到正式文件
            test_vectors = np.array([v['dense'] for v in vectors_list])
            
            # 保存明文向量和chunk_ids
            os.makedirs(os.path.dirname(VECTOR_FILE), exist_ok=True)
            np.save(VECTOR_FILE, test_vectors)
            np.save(CHUNK_IDS_FILE, np.array(chunk_ids))
            print(f'✅ 已保存 {len(test_vectors)} 个明文文档向量到 {VECTOR_FILE}')
            
            # 删除临时文件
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

        # 导入加密模块
        from encrypted_retrieval.encryption import AESEncryptionManager
        from encrypted_retrieval.he_manager import HEEncryptionManager
        import tenseal as ts
        import time

        # ========== 测试密钥生成时间 ==========
        print("\n" + "="*60)
        print("密钥生成时间测试")
        print("="*60)

        # 初始化AES加密管理器
        aes_start = time.time()
        aes_encryptor = AESEncryptionManager(user_key="test_user_key_12345678")
        aes_time = time.time() - aes_start
        print(f"✅ AES加密管理器初始化: {aes_time:.4f} 秒")

        # 初始化同态加密管理器
        he_start = time.time()
        he_manager = HEEncryptionManager()
        he_time = time.time() - he_start
        print(f"✅ 同态加密管理器初始化: {he_time:.4f} 秒")

        # 提取公钥上下文
        ctx_start = time.time()
        public_context_bytes = he_manager.get_public_context()
        ctx_time = time.time() - ctx_start
        print(f"✅ 公钥上下文生成: {ctx_time:.4f} 秒 (大小: {len(public_context_bytes)} 字节)")

        global_key_gen_time = aes_time + he_time + ctx_time
        print(f"\n总密钥生成时间: {global_key_gen_time:.4f} 秒")
        print("="*60)

        # 定义加密向量存储路径
        VECTOR_FILE_ENCRYPTED = VECTOR_FILE.replace('.npy', '_encrypted.pkl')
        VECTOR_FILE_TAGS = VECTOR_FILE.replace('.npy', '_tags.pkl')
        
        # 加密文档向量（可选：如果需要保存加密向量用于其他用途）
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
        
        print(f'✅ 已保存 {len(encrypted_vectors)} 个加密文档向量到 {VECTOR_FILE_ENCRYPTED}')

        # ========== 测试索引构建时间 ==========
        print("\n" + "="*60)
        print("索引构建时间测试")
        print("="*60)

        text_info_list = [{'content': t} for t in doc_texts]
        cluster = VectorClusterManager(
            max_cluster_size=5000,   # 减小聚类大小，加快检索
            tree_depth=4,            # 3层
            branching_factor=5     # 4^3=264个聚类，每个约3750个文档
        )

        # 聚类时间
        cluster_start = time.time()
        cluster.cluster_vectors(test_vectors)
        cluster_time = time.time() - cluster_start
        print(f"✅ 聚类完成: {cluster_time:.4f} 秒")

        # 索引构建时间
        index_start = time.time()
        cluster.build_index(chunk_ids, text_info_list)
        index_time = time.time() - index_start
        print(f"✅ 索引构建完成: {index_time:.4f} 秒")

        # 聚类中心点加密时间
        print("开始对聚类中心点进行同态加密...")
        encrypt_centroid_start = time.time()
        encrypted_centroids = []
        for center in tqdm(cluster.cluster_centers, desc="HE加密聚类中心点"):
            encrypted_center = he_manager.encrypt_vector(center)
            encrypted_centroids.append(encrypted_center.serialize())
        encrypt_centroid_time = time.time() - encrypt_centroid_start
        print(f"✅ 聚类中心点HE加密: {encrypt_centroid_time:.4f} 秒 ({len(encrypted_centroids)} 个)")

        global_cluster_time = cluster_time
        global_index_time = index_time
        global_encrypt_centroid_time = encrypt_centroid_time
        global_total_index_time = cluster_time + index_time + encrypt_centroid_time
        print(f"\n总索引构建时间: {global_total_index_time:.4f} 秒")
        print("="*60)

        # ========== 跳过二级聚类，直接使用单级聚类 ==========
        print("\n" + "="*60)
        print("跳过二级聚类，使用单级聚类检索")
        print("="*60 + "\n")

        # 将超级中心点设为空列表
        encrypted_super_centroids = []
        super_to_sub = {}

        # 对文档内容、向量和聚类普通点进行AES加密
        print("开始对文档内容、向量和聚类普通点进行AES加密...")
        encrypted_text_info_list = []
        encrypted_vectors = []
        
        # 1. 加密向量
        print("开始加密文档向量...")
        for vec in tqdm(test_vectors, desc="加密文档向量", total=len(test_vectors)):
            ciphertext, tag = aes_encryptor.encrypt_vector(vec)
            encrypted_vectors.append({'ciphertext': ciphertext, 'tag': tag})
        
        # 2. 加密文档内容
        print("开始加密文档内容...")
        # 提取所有文档内容
        all_contents = [text_info['content'] for text_info in text_info_list]
        # 使用encrypt_contents方法加密所有文档内容
        encrypted_contents = aes_encryptor.encrypt_contents(all_contents)
        # 构建加密后的文本信息列表
        for i, encrypted_content in enumerate(encrypted_contents):
            encrypted_text_info_list.append({'content': encrypted_content})
        
        # 加密聚类普通点
        print("开始加密聚类普通点...")
        encrypted_index_data = []
        if cluster.index_data:
            for entry in cluster.index_data:
                # 复制原始条目
                encrypted_entry = entry.copy()
                
                # 获取向量索引
                vec_idx = entry.get('vector_index')
                if vec_idx is not None and vec_idx < len(encrypted_vectors):
                    # 获取加密后的向量
                    encrypted_vec = encrypted_vectors[vec_idx]
                    # 添加加密向量信息到索引条目
                    encrypted_entry['encrypted_vector'] = encrypted_vec
                
                encrypted_index_data.append(encrypted_entry)
        
        print(f"✅ 已加密 {len(encrypted_text_info_list)} 个文档内容和向量，{len(encrypted_index_data)} 个聚类普通点")

        # build hierarchical tree
        clusters_map = {}
        if encrypted_index_data:
            for entry in encrypted_index_data:
                cid = int(entry.get('cluster_id'))
                encrypted_id = entry.get('encrypted_content_id')
                vec_idx = entry.get('vector_index')
                # 使用加密后的文档内容，这样 _get_cluster_data 方法中的解密逻辑才能生效
                content = encrypted_text_info_list[vec_idx].get('content', '') if vec_idx is not None and vec_idx < len(encrypted_text_info_list) else ''
                clusters_map.setdefault(cid, []).append({'chunk_id': encrypted_id, 'content': content})

        # 构建与 centroids 顺序对齐的 cluster_ids 列表
        leaf_nodes = cluster.get_leaf_clusters()
        cluster_ids = getattr(cluster, 'cluster_id_list', [node.cluster_id for node in leaf_nodes.values()])

        hierarchical_tree = {
            'tree': cluster.hierarchical_tree,
            'centroids': encrypted_centroids,  # 使用弱加密后的中心点
            'original_centroids': cluster.cluster_centers,  # 保留原始中心点用于调试
            'cluster_ids': cluster_ids,
            'index_data': encrypted_index_data,  # 使用加密后的索引数据
            'clusters': clusters_map,
            'encrypted_text_info_list': encrypted_text_info_list,  # 添加加密后的文档内容列表
            'encrypted_vectors': encrypted_vectors  # 添加加密后的向量列表
        }

        # create retriever
        from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever
        from encrypted_retrieval.client_reranker import ClientSideReranker
        
        # 初始化客户端重排序器，确保重排序执行且禁用关键词匹配
        client_reranker = ClientSideReranker(
            user_key="test_user_key_12345678",
            enable_keyword_matching=False  # 明确禁用关键词匹配
        )
        
        # 禁用缓存机制，设置cache_size为0
        # 传入 he_manager 和 public_context_bytes 用于同态加密检索
        # 传入超级聚类参数用于二级级联检索
        retriever = EnhancedSecureRetriever(
            hierarchical_cluster_tree=hierarchical_tree, 
            he_manager=he_manager,
            public_context_bytes=public_context_bytes,
            encrypted_centroids=encrypted_centroids,
            encrypted_super_centroids=encrypted_super_centroids,
            super_to_sub=super_to_sub,
            aes_encryptor=aes_encryptor, 
            client_reranker=client_reranker, 
            cache_size=0, 
            enable_async=False,
            use_cascade_search=False  # 禁用二级级联检索，中心点数量少时直接计算更快
        )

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
            # 保存查询向量到数据盘
            query_vector_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp_query_vectors')
            os.makedirs(query_vector_dir, exist_ok=True)
            query_vector_file = os.path.join(query_vector_dir, 'query_vectors_300k.npy')
            np.save(query_vector_file, qvecs)
            print(f"✅ 已保存查询向量到: {query_vector_file}, shape: {qvecs.shape}")
            # 对查询向量进行同态加密，使用与聚类中心点相同的加密方式
            print("开始对查询向量进行同态加密...")
            encrypted_qvecs = []
            for qvec in tqdm(qvecs, desc="HE加密查询向量"):
                encrypted_qvec = he_manager.encrypt_vector(qvec)
                encrypted_qvecs.append(encrypted_qvec.serialize())
            print(f"✅ 已同态加密 {len(encrypted_qvecs)} 个查询向量")
        else:
            qvecs = None
            encrypted_qvecs = None

        # run retrieval for all queries and compute recall@TOPK
        # 多次运行取平均值
        all_runs_results = []
        all_runs_times = []
        
        print(f"所有数据准备完成，开始检索测试（运行 {NUM_RUNS} 次取平均值）...")
        import time
        
        for run_idx in range(NUM_RUNS):
            rows = []
            total_time = 0  # 总检索时间
            
            for idx, q in tqdm(enumerate(queries), desc=f"第 {run_idx+1}/{NUM_RUNS} 次检索", leave=False):
                qid = q.get('_id')
                qtext = q.get('text')
                rels = [d for d,_ in qrels.get(qid, [])]
                # use generated query vector if available
                if qvecs is not None and idx < len(qvecs):
                    qvec = qvecs[idx]
                    # 使用同态加密后的查询向量（序列化后的字节）
                    encrypted_qvec_bytes = encrypted_qvecs[idx]
                else:
                    qvec = np.random.randn(test_vectors.shape[1]) if test_vectors.size else np.random.randn(1024)
                    # 对随机生成的查询向量也进行同态加密
                    encrypted_qvec_obj = he_manager.encrypt_vector(qvec)
                    encrypted_qvec_bytes = encrypted_qvec_obj.serialize()
                
                # 记录单次检索开始时间（数据已准备好，只计算检索时间）
                start_time = time.time()
                # 使用同态加密后的查询向量进行检索，与加密后的聚类中心点匹配
                results, metrics = retriever.retrieve(query_text=qtext, query_vector=encrypted_qvec_bytes, top_k=TOPK, top_k_coarse=TOPK_COARSE)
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

                # 计算 NDCG@50
                dcg = 0.0
                for i, doc_id in enumerate(topk[:50]):
                    if doc_id in relevant_docs:
                        dcg += 1.0 / math.log2(i + 2)
                idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant_docs), 50)))
                ndcg = dcg / idcg if idcg > 0 else 0.0

                # 计算 MAP (Mean Average Precision)
                ap = 0.0
                num_relevant = 0
                for i, doc_id in enumerate(topk):
                    if doc_id in relevant_docs:
                        num_relevant += 1
                        ap += num_relevant / (i + 1)
                map_score = ap / len(relevant_docs) if relevant_docs else 0.0

                rows.append({'query_id': qid, 'query_text': qtext[:80], 'related': ';'.join(rels), 'topk': ';'.join(topk),
                           'recall': recall, 'precision': precision, 'f1': f1, 'ndcg@50': ndcg, 'map': map_score, 'retrieval_time': retrieval_time})
            
            # 计算本次运行的平均指标
            total = len(rows)
            avg_recall = sum(r['recall'] for r in rows) / total if total else 0
            avg_precision = sum(r['precision'] for r in rows) / total if total else 0
            avg_f1 = sum(r['f1'] for r in rows) / total if total else 0
            avg_ndcg = sum(r['ndcg@50'] for r in rows) / total if total else 0
            avg_map = sum(r['map'] for r in rows) / total if total else 0
            avg_time = total_time / total if total else 0
            
            all_runs_results.append({
                'recall': avg_recall,
                'precision': avg_precision,
                'f1': avg_f1,
                'ndcg@50': avg_ndcg,
                'map': avg_map,
                'time': avg_time
            })
            all_runs_times.append(total_time)
            
            print(f"  第 {run_idx+1} 次: 召回率={avg_recall:.4f}, 精确率={avg_precision:.4f}, F1={avg_f1:.4f}, NDCG@50={avg_ndcg:.4f}, MAP={avg_map:.4f}, 时间={avg_time:.4f}秒")
        
        # 计算多次运行的平均值
        final_recall = np.mean([r['recall'] for r in all_runs_results])
        final_precision = np.mean([r['precision'] for r in all_runs_results])
        final_f1 = np.mean([r['f1'] for r in all_runs_results])
        final_ndcg = np.mean([r['ndcg@50'] for r in all_runs_results])
        final_map = np.mean([r['map'] for r in all_runs_results])
        final_time = np.mean([r['time'] for r in all_runs_results])
        std_recall = np.std([r['recall'] for r in all_runs_results])
        std_time = np.std([r['time'] for r in all_runs_results])
        
        # 使用最后一次运行的结果写入文件
        rows = rows  # 保持最后一次的结果

        # write accuracy with retrieval time
        os.makedirs(os.path.dirname(OUT_ACC), exist_ok=True)
        with open(OUT_ACC, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['query_id','query_text','related','topk','recall','precision','f1','ndcg@50','map','retrieval_time'])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

        # summary - 使用多次运行的平均值
        total = len(rows)

        # 只在控制台输出最终结果（多次运行平均值）
        sys.stdout = sys.__stdout__  # 临时恢复标准输出
        print(f"\n{'='*60}")
        print(f"密钥生成时间（一次性）")
        print(f"{'='*60}")
        print(f"AES初始化: {aes_time:.4f} 秒")
        print(f"HE初始化: {he_time:.4f} 秒")
        print(f"公钥上下文: {ctx_time:.4f} 秒")
        print(f"总密钥生成时间: {global_key_gen_time:.4f} 秒")
        print(f"\n{'='*60}")
        print(f"索引构建时间（一次性）")
        print(f"{'='*60}")
        print(f"聚类时间: {global_cluster_time:.4f} 秒")
        print(f"索引构建时间: {global_index_time:.4f} 秒")
        print(f"中心点加密时间: {global_encrypt_centroid_time:.4f} 秒")
        print(f"总索引构建时间: {global_total_index_time:.4f} 秒")
        print(f"\n{'='*60}")
        print(f"多次运行测试结果（{NUM_RUNS} 次平均值）")
        print(f"{'='*60}")
        print(f"评估查询数: {total}")
        print(f"平均召回率: {final_recall:.4f} ± {std_recall:.4f}")
        print(f"平均精确率: {final_precision:.4f}")
        print(f"平均F1分数: {final_f1:.4f}")
        print(f"平均NDCG@50: {final_ndcg:.4f}")
        print(f"平均MAP: {final_map:.4f}")
        print(f"平均检索时间: {final_time:.4f} ± {std_time:.4f} 秒")
        print(f"{'='*60}")
        
        # AI API 生成质量评估
        if ENABLE_AI_EVALUATION:
            print(f"\n{'='*60}")
            print(f"AI API 生成质量评估")
            print(f"{'='*60}")
            
            try:
                from ai_evaluation import create_evaluator, RAGEvaluator
                
                # 创建评估器
                evaluator_kwargs = {}
                if AI_EVALUATION_API_KEY:
                    evaluator_kwargs['api_key'] = AI_EVALUATION_API_KEY
                if AI_EVALUATION_MODEL and AI_EVALUATION_PROVIDER != "mock":
                    evaluator_kwargs['model'] = AI_EVALUATION_MODEL
                
                evaluator = create_evaluator(AI_EVALUATION_PROVIDER, **evaluator_kwargs)
                rag_evaluator = RAGEvaluator(evaluator)
                
                # 采样进行 AI 评估
                sample_indices = list(range(min(AI_EVALUATION_SAMPLE_SIZE, len(queries))))
                
                print(f"API 提供商: {AI_EVALUATION_PROVIDER}")
                print(f"评估样本数: {len(sample_indices)}")
                print()
                
                ai_queries = []
                ai_docs_list = []
                
                for idx in sample_indices:
                    q = queries[idx]
                    qid = q.get('_id')
                    qtext = q.get('text')
                    
                    # 获取检索结果
                    if qvecs is not None and idx < len(qvecs):
                        encrypted_qvec_bytes = encrypted_qvecs[idx]
                    else:
                        continue
                    
                    results, _ = retriever.retrieve(
                        query_text=qtext, 
                        query_vector=encrypted_qvec_bytes, 
                        top_k=TOPK, 
                        top_k_coarse=TOPK_COARSE
                    )
                    
                    # 提取文档内容
                    retrieved_docs = []
                    if isinstance(results, list):
                        for r in results[:5]:
                            if hasattr(r, 'content'):
                                retrieved_docs.append(r.content)
                            elif hasattr(r, 'chunk_id'):
                                # 从语料库获取内容
                                chunk_id = r.chunk_id
                                if chunk_id in corpus:
                                    doc_content = corpus[chunk_id].get('text', corpus[chunk_id].get('content', ''))
                                    retrieved_docs.append(doc_content)
                    
                    if retrieved_docs:
                        ai_queries.append(qtext)
                        ai_docs_list.append(retrieved_docs)
                
                # 执行评估
                if ai_queries:
                    print("开始 AI 评估...")
                    ai_results = rag_evaluator.evaluate_batch(ai_queries, ai_docs_list)
                    
                    # 输出 AI 评估结果
                    print(f"\nAI 评估结果:")
                    print(f"{'='*60}")
                    
                    for i, r in enumerate(ai_results[:5]):  # 只显示前5个
                        print(f"\n样本 {i+1}:")
                        print(f"  问题: {r.query[:60]}...")
                        print(f"  综合得分: {r.overall_score:.4f}")
                        print(f"  相关性: {r.relevance_score:.4f}")
                        print(f"  准确性: {r.accuracy_score:.4f}")
                        print(f"  完整性: {r.completeness_score:.4f}")
                        print(f"  流畅性: {r.fluency_score:.4f}")
                        print(f"  有用性: {r.helpfulness_score:.4f}")
                    
                    # 统计信息
                    ai_stats = rag_evaluator.get_statistics()
                    print(f"\n{'='*60}")
                    print(f"AI 评估统计（{len(ai_results)} 个样本）:")
                    print(f"{'='*60}")
                    print(f"平均相关性: {ai_stats['avg_relevance']:.4f}")
                    print(f"平均准确性: {ai_stats['avg_accuracy']:.4f}")
                    print(f"平均完整性: {ai_stats['avg_completeness']:.4f}")
                    print(f"平均流畅性: {ai_stats['avg_fluency']:.4f}")
                    print(f"平均有用性: {ai_stats['avg_helpfulness']:.4f}")
                    print(f"平均综合得分: {ai_stats['avg_overall']:.4f}")
                    print(f"平均评估时间: {ai_stats['avg_evaluation_time']:.2f} 秒")
                    
                    # 保存 AI 评估结果
                    ai_output_path = OUT_ACC.replace('.csv', '_ai_evaluation.csv')
                    rag_evaluator.save_results(ai_output_path)
                    print(f"\nAI 评估结果已保存到: {ai_output_path}")
                
            except Exception as e:
                print(f"AI 评估失败: {e}")
                import traceback
                traceback.print_exc()
        
        print(f"\n{'='*60}")
        print("测试完成")
        print(f"{'='*60}")
        sys.stdout = open(os.devnull, 'w')  # 恢复重定向

if __name__ == '__main__':
    import json
    main()
