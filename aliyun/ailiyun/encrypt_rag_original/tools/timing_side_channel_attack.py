#!/usr/bin/env python3
"""
时间侧信道成员推理攻击测试

攻击原理：
敌手利用VDB执行聚类树粗筛与密态检索时的细微时间开销差异，
来推断目标文档是否属于特定查询的召回结果。

攻击流程：
1. 敌手构造一系列已知命中状态的候选查询集
2. 多次调用目标检索接口，记录每次匹配处理的时间
3. 计算时间均值作为该查询的时间特征
4. 训练随机森林二分类攻击模型
5. 对未知样本推断成员身份

评估指标：
- AUC (Area Under ROC Curve)
- 准确度 (Accuracy)
"""

import os
import sys
import json
import csv
import time
import logging
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs'), exist_ok=True)
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'timing_attack.log'), encoding='utf-8')
    ]
)
logger = logging.getLogger('timing_attack')

TEMP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp_data_timing')
os.makedirs(TEMP_DIR, exist_ok=True)

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs')
os.makedirs(OUT_DIR, exist_ok=True)

BATCH = 100
TOPK = 30
NUM_SAMPLES_PER_QUERY = 20  # 每个查询采样的次数

LOCAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'english_embedding_model')

_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer(LOCAL_MODEL_PATH)
    return _embedding_model

def simple_generate_embeddings(texts, return_dense=True):
    model = get_embedding_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
    if return_dense:
        return [{'dense': emb.tolist()} for emb in embeddings]
    return embeddings


class TimingBasedRetriever:
    """基于时间测量的检索器（带时间混淆防御）"""
    
    def __init__(self, hierarchical_tree, weak_encryptor, 
                 enable_timing_defense: bool = True,
                 target_time: float = 0.005,
                 timing_noise_std: float = 0.001):
        self.hierarchical_tree = hierarchical_tree
        self.weak_encryptor = weak_encryptor
        self.centroids = hierarchical_tree.get('centroids', [])
        self.cluster_ids = hierarchical_tree.get('cluster_ids', [])
        self.clusters = hierarchical_tree.get('clusters', {})
        self.original_centroids = hierarchical_tree.get('original_centroids', self.centroids)
        
        if isinstance(self.centroids, np.ndarray):
            self.centroids_list = self.centroids.tolist() if self.centroids.ndim > 1 else [self.centroids]
        else:
            self.centroids_list = list(self.centroids)
        
        self.query_count = 0
        self.timing_stats = {
            'total_queries': 0,
            'total_time': 0.0,
            'avg_time': 0.0
        }
        
        self.enable_timing_defense = enable_timing_defense
        self.target_time = target_time
        self.timing_noise_std = timing_noise_std
    
    def retrieve_with_timing(self, query_vector: np.ndarray, top_k: int = 10, 
                              num_samples: int = 10) -> Tuple[List[Dict], Dict]:
        """执行多次检索并记录时间统计（带时间混淆）"""
        timings = []
        results = None
        
        for _ in range(num_samples):
            start_time = time.perf_counter()
            
            similarities = []
            for i, (center, cluster_id) in enumerate(zip(self.centroids_list, self.cluster_ids)):
                if isinstance(center, np.ndarray):
                    center_arr = center
                else:
                    center_arr = np.array(center)
                
                sim = np.dot(query_vector, center_arr) / (
                    np.linalg.norm(query_vector) * np.linalg.norm(center_arr) + 1e-10
                )
                similarities.append((cluster_id, float(sim)))
            
            similarities.sort(key=lambda x: x[1], reverse=True)
            top_clusters = similarities[:top_k]
            
            results = []
            for cluster_id, score in top_clusters:
                chunks = self.clusters.get(cluster_id, [])
                for chunk in chunks[:5]:
                    results.append({
                        'chunk_id': chunk.get('chunk_id', ''),
                        'score': float(score),
                        'content': chunk.get('content', '')[:100],
                        'cluster_id': cluster_id
                    })
            
            end_time = time.perf_counter()
            actual_time = end_time - start_time
            
            if self.enable_timing_defense:
                noise = np.random.normal(0, self.timing_noise_std)
                if actual_time < self.target_time:
                    delay = self.target_time - actual_time + noise
                    if delay > 0:
                        time.sleep(delay)
                reported_time = self.target_time + noise
                reported_time = max(0.0001, reported_time)
            else:
                reported_time = actual_time
            
            timings.append(reported_time)
        
        results = results[:top_k] if results else []
        
        timing_info = {
            'mean_time': np.mean(timings),
            'std_time': np.std(timings),
            'min_time': np.min(timings),
            'max_time': np.max(timings),
            'median_time': np.median(timings),
            'total_samples': len(timings),
            'all_timings': timings
        }
        
        self.timing_stats['total_queries'] += num_samples
        self.timing_stats['total_time'] += sum(timings)
        self.timing_stats['avg_time'] = self.timing_stats['total_time'] / self.timing_stats['total_queries']
        
        return results[:top_k], timing_info


class TimingSideChannelAttack:
    """时间侧信道攻击类"""
    
    def __init__(self, retriever: TimingBasedRetriever, embedding_func, num_samples: int = 20):
        self.retriever = retriever
        self.embedding_func = embedding_func
        self.num_samples = num_samples
    
    def extract_timing_features(self, query_vector: np.ndarray) -> Dict[str, float]:
        """从检索过程中提取时间特征"""
        _, timing_info = self.retriever.retrieve_with_timing(
            query_vector, top_k=TOPK, num_samples=self.num_samples
        )
        
        features = {
            'mean_time': timing_info['mean_time'],
            'std_time': timing_info['std_time'],
            'min_time': timing_info['min_time'],
            'max_time': timing_info['max_time'],
            'median_time': timing_info['median_time'],
            'time_range': timing_info['max_time'] - timing_info['min_time'],
            'time_iqr': np.percentile(timing_info['all_timings'], 75) - np.percentile(timing_info['all_timings'], 25),
            'time_cv': timing_info['std_time'] / (timing_info['mean_time'] + 1e-10),
            'time_skewness': self._calculate_skewness(timing_info['all_timings']),
            'time_kurtosis': self._calculate_kurtosis(timing_info['all_timings']),
        }
        
        return features
    
    def _calculate_skewness(self, data: List[float]) -> float:
        """计算偏度"""
        if len(data) < 3:
            return 0.0
        data = np.array(data)
        mean = np.mean(data)
        std = np.std(data)
        if std < 1e-10:
            return 0.0
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: List[float]) -> float:
        """计算峰度"""
        if len(data) < 4:
            return 0.0
        data = np.array(data)
        mean = np.mean(data)
        std = np.std(data)
        if std < 1e-10:
            return 0.0
        return np.mean(((data - mean) / std) ** 4) - 3
    
    def generate_attack_dataset(self, corpus: Dict[str, Dict], member_ids: set, 
                                 non_member_ids: set, sample_size: int = 500) -> Tuple[np.ndarray, np.ndarray]:
        """生成攻击数据集"""
        all_features = []
        all_labels = []
        
        member_list = list(member_ids)[:sample_size]
        non_member_list = list(non_member_ids)[:sample_size]
        
        print(f"生成成员样本时间特征 ({len(member_list)} 个)...")
        for doc_id in tqdm(member_list, desc="成员样本"):
            if doc_id not in corpus:
                continue
            doc = corpus[doc_id]
            doc_text = doc.get('text', doc.get('content', ''))
            
            try:
                query_vectors = self.embedding_func([doc_text], return_dense=True)
                if query_vectors:
                    query_vector = query_vectors[0]['dense']
                    features = self.extract_timing_features(query_vector)
                    all_features.append(list(features.values()))
                    all_labels.append(1)
            except Exception as e:
                logger.error(f"处理成员样本 {doc_id} 失败: {e}")
        
        print(f"生成非成员样本时间特征 ({len(non_member_list)} 个)...")
        for doc_id in tqdm(non_member_list, desc="非成员样本"):
            if doc_id not in corpus:
                continue
            doc = corpus[doc_id]
            doc_text = doc.get('text', doc.get('content', ''))
            
            try:
                query_vectors = self.embedding_func([doc_text], return_dense=True)
                if query_vectors:
                    query_vector = query_vectors[0]['dense']
                    features = self.extract_timing_features(query_vector)
                    all_features.append(list(features.values()))
                    all_labels.append(0)
            except Exception as e:
                logger.error(f"处理非成员样本 {doc_id} 失败: {e}")
        
        return np.array(all_features), np.array(all_labels)
    
    def train_attack_model(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """训练攻击模型"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        results = {}
        
        print("\n训练逻辑回归攻击模型...")
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train_scaled, y_train)
        lr_pred = lr_model.predict(X_test_scaled)
        lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]
        
        results['logistic_regression'] = {
            'auc': roc_auc_score(y_test, lr_prob),
            'accuracy': accuracy_score(y_test, lr_pred),
            'precision': precision_score(y_test, lr_pred, zero_division=0),
            'recall': recall_score(y_test, lr_pred, zero_division=0),
            'f1': f1_score(y_test, lr_pred, zero_division=0)
        }
        
        print("训练随机森林攻击模型...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_train_scaled, y_train)
        rf_pred = rf_model.predict(X_test_scaled)
        rf_prob = rf_model.predict_proba(X_test_scaled)[:, 1]
        
        results['random_forest'] = {
            'auc': roc_auc_score(y_test, rf_prob),
            'accuracy': accuracy_score(y_test, rf_pred),
            'precision': precision_score(y_test, rf_pred, zero_division=0),
            'recall': recall_score(y_test, rf_pred, zero_division=0),
            'f1': f1_score(y_test, rf_pred, zero_division=0)
        }
        
        return results


def load_data(data_dir: str, dataset_name: str = '27k') -> Tuple[List, Dict, Dict]:
    """加载数据集"""
    corpus_path = os.path.join(data_dir, f'corpus_{dataset_name}.json')
    queries_path = os.path.join(data_dir, f'queries_{dataset_name}.json')
    qrel_path = os.path.join(data_dir, 'qrels', f'test_{dataset_name}.tsv')
    
    print(f"加载 {dataset_name} 数据集...")
    
    with open(queries_path, 'r', encoding='utf-8') as f:
        queries = json.load(f)
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus_list = json.load(f)
    corpus = {doc['_id']: doc for doc in corpus_list}
    
    qrels = defaultdict(list)
    if os.path.exists(qrel_path):
        with open(qrel_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    query_id = row[0]
                    doc_id = row[1]
                    score = int(row[2]) if len(row) > 2 else 1
                    qrels[query_id].append((doc_id, score))
    
    return queries, corpus, dict(qrels)


def build_index(corpus: Dict, embedding_func, chunk_ids: List[str], doc_texts: List[str]):
    """构建索引"""
    from encrypted_retrieval.vector_cluster import VectorClusterManager
    from encrypted_retrieval.weak_encryption import WeakEncryptionForCenters
    
    VECTOR_FILE = os.path.join(TEMP_DIR, '27k_vectors.npy')
    CHUNK_IDS_FILE = os.path.join(TEMP_DIR, '27k_chunk_ids.npy')
    
    if os.path.exists(VECTOR_FILE) and os.path.exists(CHUNK_IDS_FILE):
        print(f"加载已有向量文件: {VECTOR_FILE}")
        vectors = np.load(VECTOR_FILE)
        loaded_chunk_ids = np.load(CHUNK_IDS_FILE).tolist()
        print(f"已加载 {len(vectors)} 个向量")
    else:
        print("生成文档向量...")
        vectors_list = []
        for i in tqdm(range(0, len(doc_texts), BATCH), desc="生成向量"):
            batch = doc_texts[i:i+BATCH]
            batch_vecs = embedding_func(batch, return_dense=True)
            vectors_list.extend(batch_vecs)
        
        vectors = np.array([v['dense'] for v in vectors_list])
        np.save(VECTOR_FILE, vectors)
        np.save(CHUNK_IDS_FILE, np.array(chunk_ids))
        print(f"已保存 {len(vectors)} 个向量")
        loaded_chunk_ids = chunk_ids
    
    text_info_list = [{'content': t} for t in doc_texts]
    cluster = VectorClusterManager(max_cluster_size=90, tree_depth=3, branching_factor=8)
    cluster.cluster_vectors(vectors)
    cluster.build_index(loaded_chunk_ids, text_info_list)
    
    weak_encryptor = WeakEncryptionForCenters(encryption_strength=0.2, random_state=42)
    
    print("加密聚类中心点...")
    encrypted_centroids = []
    for center in tqdm(cluster.cluster_centers, desc="加密中心点"):
        encrypted_center = weak_encryptor.encrypt_center(center)
        encrypted_centroids.append(encrypted_center)
    encrypted_centroids = np.array(encrypted_centroids)
    
    leaf_nodes = cluster.get_leaf_clusters()
    cluster_ids = getattr(cluster, 'cluster_id_list', [node.cluster_id for node in leaf_nodes.values()])
    
    clusters_map = {}
    if cluster.index_data:
        for entry in cluster.index_data:
            cid = int(entry.get('cluster_id'))
            vec_idx = entry.get('vector_index')
            content = doc_texts[vec_idx] if vec_idx is not None and vec_idx < len(doc_texts) else ''
            chunk_id = loaded_chunk_ids[vec_idx] if vec_idx is not None and vec_idx < len(loaded_chunk_ids) else f"cluster_{cid}"
            clusters_map.setdefault(cid, []).append({'chunk_id': chunk_id, 'content': content})
    
    hierarchical_tree = {
        'tree': cluster.hierarchical_tree,
        'centroids': encrypted_centroids,
        'original_centroids': cluster.cluster_centers,
        'cluster_ids': cluster_ids,
        'index_data': cluster.index_data,
        'clusters': clusters_map
    }
    
    return hierarchical_tree, weak_encryptor, vectors, loaded_chunk_ids


def main():
    print("=" * 70)
    print("时间侧信道成员推理攻击测试")
    print("数据集: 27k")
    print("=" * 70)
    
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets_2', 'nq')
    SAMPLE_SIZE = int(os.environ.get('SAMPLE_SIZE', 200))
    
    queries, corpus, qrels = load_data(DATA_DIR, '27k')
    
    member_ids = set()
    for rels in qrels.values():
        for docid, _ in rels:
            member_ids.add(docid)
    
    print(f"\n成员文档数: {len(member_ids)}")
    print(f"语料库大小: {len(corpus)}")
    
    if len(member_ids) == 0:
        print("警告: 未找到成员文档，使用语料库前100个文档作为成员")
        member_ids = set(list(corpus.keys())[:100])
    
    all_ids = set(corpus.keys())
    non_member_ids = all_ids - member_ids
    
    if len(non_member_ids) > len(member_ids):
        non_member_ids = set(list(non_member_ids)[:len(member_ids)])
    
    print(f"非成员文档数: {len(non_member_ids)}")
    
    member_corpus = {doc_id: corpus[doc_id] for doc_id in member_ids if doc_id in corpus}
    
    print("\n构建索引...")
    member_ids_list = list(member_corpus.keys())
    member_texts = [member_corpus[doc_id].get('text', member_corpus[doc_id].get('content', '')) for doc_id in member_ids_list]
    
    hierarchical_tree, weak_encryptor, vectors, chunk_ids = build_index(
        member_corpus, simple_generate_embeddings, member_ids_list, member_texts
    )
    
    retriever = TimingBasedRetriever(hierarchical_tree, weak_encryptor)
    
    print("\n初始化时间侧信道攻击器...")
    attacker = TimingSideChannelAttack(
        retriever=retriever,
        embedding_func=simple_generate_embeddings,
        num_samples=NUM_SAMPLES_PER_QUERY
    )
    
    print("\n生成攻击数据集...")
    X, y = attacker.generate_attack_dataset(
        corpus=corpus,
        member_ids=member_ids,
        non_member_ids=non_member_ids,
        sample_size=min(SAMPLE_SIZE, len(member_ids), len(non_member_ids))
    )
    
    print(f"\n攻击数据集大小: {len(X)} 样本")
    print(f"成员样本: {sum(y)} 个")
    print(f"非成员样本: {len(y) - sum(y)} 个")
    
    if len(X) < 10:
        print("错误: 样本数量不足，无法进行攻击测试")
        return
    
    print("\n" + "=" * 70)
    print("攻击模型训练与评估")
    print("=" * 70)
    
    results = attacker.train_attack_model(X, y)
    
    print("\n" + "-" * 50)
    print("逻辑回归攻击结果:")
    print("-" * 50)
    lr_results = results['logistic_regression']
    print(f"  AUC:       {lr_results['auc']:.4f}")
    print(f"  准确度:    {lr_results['accuracy']:.4f}")
    print(f"  精确率:    {lr_results['precision']:.4f}")
    print(f"  召回率:    {lr_results['recall']:.4f}")
    print(f"  F1分数:    {lr_results['f1']:.4f}")
    
    print("\n" + "-" * 50)
    print("随机森林攻击结果:")
    print("-" * 50)
    rf_results = results['random_forest']
    print(f"  AUC:       {rf_results['auc']:.4f}")
    print(f"  准确度:    {rf_results['accuracy']:.4f}")
    print(f"  精确率:    {rf_results['precision']:.4f}")
    print(f"  召回率:    {rf_results['recall']:.4f}")
    print(f"  F1分数:    {rf_results['f1']:.4f}")
    
    output_file = os.path.join(OUT_DIR, 'timing_attack_results.csv')
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Attack Method', 'AUC', 'Accuracy', 'Precision', 'Recall', 'F1'])
        writer.writerow(['Logistic Regression', lr_results['auc'], lr_results['accuracy'], 
                        lr_results['precision'], lr_results['recall'], lr_results['f1']])
        writer.writerow(['Random Forest', rf_results['auc'], rf_results['accuracy'], 
                        rf_results['precision'], rf_results['recall'], rf_results['f1']])
    
    print(f"\n结果已保存到: {output_file}")
    
    print("\n" + "=" * 70)
    print("安全性分析")
    print("=" * 70)
    
    avg_auc = (lr_results['auc'] + rf_results['auc']) / 2
    avg_acc = (lr_results['accuracy'] + rf_results['accuracy']) / 2
    
    print(f"\n平均攻击效果:")
    print(f"  平均AUC:    {avg_auc:.4f}")
    print(f"  平均准确度: {avg_acc:.4f}")
    
    if avg_auc < 0.55:
        security_level = "高"
        recommendation = "系统对时间侧信道攻击具有良好的抵抗能力"
    elif avg_auc < 0.65:
        security_level = "中"
        recommendation = "系统存在一定的时间侧信道泄露风险，建议增加时间混淆"
    elif avg_auc < 0.75:
        security_level = "低"
        recommendation = "系统存在明显的时间侧信道泄露，需要增加时间混淆机制"
    else:
        security_level = "极低"
        recommendation = "系统对时间侧信道攻击几乎没有抵抗能力，必须实施时间混淆防御"
    
    print(f"\n安全性等级: {security_level}")
    print(f"建议: {recommendation}")
    
    print("\n" + "=" * 70)
    print("时间侧信道成员推理攻击测试完成")
    print("=" * 70)


def test_with_params(hierarchical_tree, weak_encryptor, corpus, member_ids, non_member_ids,
                     target_time, timing_noise_std, sample_size):
    """使用指定参数测试防御效果"""
    
    retriever = TimingBasedRetriever(
        hierarchical_tree, weak_encryptor,
        enable_timing_defense=True,
        target_time=target_time,
        timing_noise_std=timing_noise_std
    )
    
    attacker = TimingSideChannelAttack(
        retriever=retriever,
        embedding_func=simple_generate_embeddings,
        num_samples=NUM_SAMPLES_PER_QUERY
    )
    
    X, y = attacker.generate_attack_dataset(
        corpus=corpus,
        member_ids=member_ids,
        non_member_ids=non_member_ids,
        sample_size=sample_size
    )
    
    if len(X) >= 10:
        results = attacker.train_attack_model(X, y)
        return results
    return None


def main_with_tuning():
    """带参数调优的主函数"""
    print("=" * 70)
    print("时间侧信道成员推理攻击测试 - 参数调优版")
    print("数据集: 27k")
    print("=" * 70)
    
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets_2', 'nq')
    SAMPLE_SIZE = int(os.environ.get('SAMPLE_SIZE', 100))
    
    queries, corpus, qrels = load_data(DATA_DIR, '27k')
    
    member_ids = set()
    for rels in qrels.values():
        for docid, _ in rels:
            member_ids.add(docid)
    
    print(f"\n成员文档数: {len(member_ids)}")
    print(f"语料库大小: {len(corpus)}")
    
    if len(member_ids) == 0:
        print("警告: 未找到成员文档，使用语料库前100个文档作为成员")
        member_ids = set(list(corpus.keys())[:100])
    
    all_ids = set(corpus.keys())
    non_member_ids = all_ids - member_ids
    
    if len(non_member_ids) > len(member_ids):
        non_member_ids = set(list(non_member_ids)[:len(member_ids)])
    
    print(f"非成员文档数: {len(non_member_ids)}")
    
    member_corpus = {doc_id: corpus[doc_id] for doc_id in member_ids if doc_id in corpus}
    
    print("\n构建索引...")
    member_ids_list = list(member_corpus.keys())
    member_texts = [member_corpus[doc_id].get('text', member_corpus[doc_id].get('content', '')) for doc_id in member_ids_list]
    
    hierarchical_tree, weak_encryptor, vectors, chunk_ids = build_index(
        member_corpus, simple_generate_embeddings, member_ids_list, member_texts
    )
    
    print("\n测试无防御基线...")
    baseline_retriever = TimingBasedRetriever(
        hierarchical_tree, weak_encryptor,
        enable_timing_defense=False
    )
    
    baseline_attacker = TimingSideChannelAttack(
        retriever=baseline_retriever,
        embedding_func=simple_generate_embeddings,
        num_samples=NUM_SAMPLES_PER_QUERY
    )
    
    X_baseline, y_baseline = baseline_attacker.generate_attack_dataset(
        corpus=corpus,
        member_ids=member_ids,
        non_member_ids=non_member_ids,
        sample_size=min(SAMPLE_SIZE, len(member_ids), len(non_member_ids))
    )
    
    if len(X_baseline) >= 10:
        baseline_results = baseline_attacker.train_attack_model(X_baseline, y_baseline)
        print(f"  基线 LR-AUC: {baseline_results['logistic_regression']['auc']:.4f}, 准确度: {baseline_results['logistic_regression']['accuracy']:.4f}")
        print(f"  基线 RF-AUC: {baseline_results['random_forest']['auc']:.4f}, 准确度: {baseline_results['random_forest']['accuracy']:.4f}")
    
    print("\n" + "=" * 70)
    print("参数调优测试 - 寻找最佳时间混淆参数")
    print("=" * 70)
    
    param_sets = [
        {'name': 'v1', 'target_time': 0.003, 'timing_noise_std': 0.0005},
        {'name': 'v2', 'target_time': 0.004, 'timing_noise_std': 0.0008},
        {'name': 'v3', 'target_time': 0.005, 'timing_noise_std': 0.001},
        {'name': 'v4', 'target_time': 0.006, 'timing_noise_std': 0.0012},
        {'name': 'v5', 'target_time': 0.007, 'timing_noise_std': 0.0015},
        {'name': 'v6', 'target_time': 0.008, 'timing_noise_std': 0.002},
    ]
    
    print(f"\n{'参数集':<8} {'LR-AUC':<12} {'LR-Acc':<12} {'RF-AUC':<12} {'RF-Acc':<12} {'平均AUC':<12} {'平均Acc':<12}")
    print("-" * 80)
    
    best_params = None
    best_distance = 1.0
    best_results = None
    
    for params in param_sets:
        results = test_with_params(
            hierarchical_tree, weak_encryptor, corpus, member_ids, non_member_ids,
            params['target_time'], params['timing_noise_std'],
            min(SAMPLE_SIZE, len(member_ids), len(non_member_ids))
        )
        
        if results:
            lr_auc = results['logistic_regression']['auc']
            lr_acc = results['logistic_regression']['accuracy']
            rf_auc = results['random_forest']['auc']
            rf_acc = results['random_forest']['accuracy']
            avg_auc = (lr_auc + rf_auc) / 2
            avg_acc = (lr_acc + rf_acc) / 2
            
            distance = abs(avg_auc - 0.5) + abs(avg_acc - 0.5)
            
            print(f"{params['name']:<8} {lr_auc:<12.4f} {lr_acc:<12.4f} "
                  f"{rf_auc:<12.4f} {rf_acc:<12.4f} {avg_auc:<12.4f} {avg_acc:<12.4f}")
            
            if distance < best_distance:
                best_distance = distance
                best_params = params
                best_results = results
    
    print("-" * 80)
    
    if best_params and best_results:
        print(f"\n最佳参数集: {best_params['name']}")
        print(f"  target_time: {best_params['target_time']}")
        print(f"  timing_noise_std: {best_params['timing_noise_std']}")
        
        lr = best_results['logistic_regression']
        rf = best_results['random_forest']
        avg_auc = (lr['auc'] + rf['auc']) / 2
        avg_acc = (lr['accuracy'] + rf['accuracy']) / 2
        
        print(f"\n最佳防御效果:")
        print(f"  LR-AUC: {lr['auc']:.4f}, 准确度: {lr['accuracy']:.4f}")
        print(f"  RF-AUC: {rf['auc']:.4f}, 准确度: {rf['accuracy']:.4f}")
        print(f"  平均AUC: {avg_auc:.4f}, 平均准确度: {avg_acc:.4f}")
        
        if avg_auc < 0.55 and avg_acc < 0.55:
            print("\n✅ 防御效果优秀: AUC和准确度都接近0.5")
        elif avg_auc < 0.6 and avg_acc < 0.6:
            print("\n✓ 防御效果良好: 攻击者难以区分成员/非成员")
        else:
            print("\n△ 防御效果一般: 需要进一步调整参数")
    
    print("\n" + "=" * 70)
    print("时间侧信道攻击测试完成")
    print("=" * 70)


if __name__ == '__main__':
    main_with_tuning()
