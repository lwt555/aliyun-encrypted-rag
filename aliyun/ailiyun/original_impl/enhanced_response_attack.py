#!/usr/bin/env python3
"""
增强版RESPONSE成员推理攻击测试

包含防御机制：
1. 增强加密强度
2. 噪声扰动
3. 分数离散化
4. 限制响应信息

响应模式攻击（Response Pattern Attack）：
- 利用检索结果体积（Volume）
- 不同密文ID的访问频率（Access Pattern）
- 特定聚类被返回的概率极值
- 检索结果集合的信息熵

攻击流程：
1. 获取VDB的输出响应特征向量
2. 训练SVM或深度神经网络二分类器
3. 评估推断真实查询意图的Accuracy
"""

import os
import sys
import json
import csv
import logging
import numpy as np
from collections import defaultdict, Counter
from tqdm import tqdm
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs'), exist_ok=True)
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'enhanced_response_attack.log'), encoding='utf-8')
    ]
)
logger = logging.getLogger('enhanced_response_attack')

TEMP_DIR = '/tmp/encrypt_rag'
os.makedirs(TEMP_DIR, exist_ok=True)

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs')
os.makedirs(OUT_DIR, exist_ok=True)

BATCH = 100
TOPK = 30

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


class DefenseConfig:
    """防御配置"""
    def __init__(
        self,
        encryption_strength: float = 0.5,
        noise_level: float = 0.1,
        discretize_bins: int = 10,
        limit_response_info: bool = True,
        add_dummy_results: bool = True,
        dummy_ratio: float = 0.2
    ):
        self.encryption_strength = encryption_strength
        self.noise_level = noise_level
        self.discretize_bins = discretize_bins
        self.limit_response_info = limit_response_info
        self.add_dummy_results = add_dummy_results
        self.dummy_ratio = dummy_ratio


class SecureRetriever:
    """带防御机制的检索器"""
    
    def __init__(self, hierarchical_tree, weak_encryptor, defense_config: DefenseConfig = None):
        self.hierarchical_tree = hierarchical_tree
        self.weak_encryptor = weak_encryptor
        self.defense_config = defense_config or DefenseConfig()
        
        self.centroids = hierarchical_tree.get('centroids', [])
        self.cluster_ids = hierarchical_tree.get('cluster_ids', [])
        self.clusters = hierarchical_tree.get('clusters', {})
        
        self.access_counter = Counter()
        self.query_history = []
        
    def _add_noise(self, scores: List[float]) -> List[float]:
        """添加高斯噪声"""
        noise = np.random.normal(0, self.defense_config.noise_level, len(scores))
        return [s + n for s, n in zip(scores, noise)]
    
    def _discretize_scores(self, scores: List[float]) -> List[float]:
        """分数离散化"""
        if not scores:
            return scores
        bins = self.defense_config.discretize_bins
        min_score, max_score = min(scores), max(scores)
        if max_score == min_score:
            return scores
        discretized = []
        for s in scores:
            bin_idx = int((s - min_score) / (max_score - min_score) * (bins - 1))
            bin_idx = min(bin_idx, bins - 1)
            discretized.append(min_score + (bin_idx + 0.5) * (max_score - min_score) / bins)
        return discretized
    
    def _add_dummy_results(self, results: List[Dict], scores: List[float]) -> Tuple[List[Dict], List[float]]:
        """添加虚假结果"""
        if not self.defense_config.add_dummy_results or not results:
            return results, scores
        
        dummy_count = int(len(results) * self.defense_config.dummy_ratio)
        if dummy_count == 0:
            return results, scores
        
        all_chunk_ids = []
        for chunks in self.clusters.values():
            for chunk in chunks:
                all_chunk_ids.append(chunk.get('chunk_id', ''))
        
        if not all_chunk_ids:
            return results, scores
        
        dummy_results = []
        dummy_scores = []
        existing_ids = {r.get('chunk_id', '') for r in results}
        
        for _ in range(dummy_count):
            dummy_id = np.random.choice(all_chunk_ids)
            while dummy_id in existing_ids:
                dummy_id = np.random.choice(all_chunk_ids)
            existing_ids.add(dummy_id)
            dummy_score = np.random.uniform(min(scores) * 0.8, max(scores) * 0.95)
            dummy_results.append({'chunk_id': dummy_id, 'score': dummy_score, 'is_dummy': True})
            dummy_scores.append(dummy_score)
        
        combined_results = results + dummy_results
        combined_scores = scores + dummy_scores
        
        indices = np.argsort(combined_scores)[::-1]
        return [combined_results[i] for i in indices], [combined_scores[i] for i in indices]
    
    def retrieve(self, query_vector: np.ndarray, top_k: int = 10) -> Tuple[List[Dict], Dict]:
        """执行带防御机制的检索"""
        similarities = []
        for i, (center, cluster_id) in enumerate(zip(self.centroids, self.cluster_ids)):
            if isinstance(center, np.ndarray):
                sim = np.dot(query_vector, center) / (np.linalg.norm(query_vector) * np.linalg.norm(center) + 1e-10)
            else:
                sim = 0.0
            similarities.append((cluster_id, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_clusters = similarities[:top_k]
        
        results = []
        raw_scores = []
        for cluster_id, score in top_clusters:
            self.access_counter[cluster_id] += 1
            chunks = self.clusters.get(cluster_id, [])
            for chunk in chunks[:5]:
                results.append({
                    'chunk_id': chunk.get('chunk_id', ''),
                    'score': float(score),
                    'cluster_id': cluster_id,
                    'content': chunk.get('content', '')[:100]
                })
                raw_scores.append(float(score))
        
        scores = raw_scores.copy()
        
        scores = self._add_noise(scores)
        scores = self._discretize_scores(scores)
        results, scores = self._add_dummy_results(results, scores)
        
        if self.defense_config.limit_response_info:
            for i, r in enumerate(results):
                r['score'] = scores[i] if i < len(scores) else 0.0
        
        return results[:top_k], {'total_time': 0.1, 'raw_scores': raw_scores}


class ResponsePatternAttack:
    """响应模式攻击类"""
    
    def __init__(self, retriever, weak_encryptor, embedding_func):
        self.retriever = retriever
        self.weak_encryptor = weak_encryptor
        self.embedding_func = embedding_func
        
    def extract_response_features(self, query_vector: np.ndarray, doc_id: str) -> Dict[str, float]:
        """提取响应特征向量"""
        features = {}
        
        encrypted_qvec = self.weak_encryptor.encrypt_query_for_search(query_vector)
        results, metrics = self.retriever.retrieve(query_vector=encrypted_qvec, top_k=TOPK)
        
        scores = [r.get('score', 0.0) for r in results]
        cluster_ids = [r.get('cluster_id', -1) for r in results]
        
        if scores:
            features['max_score'] = max(scores)
            features['min_score'] = min(scores)
            features['mean_score'] = np.mean(scores)
            features['std_score'] = np.std(scores)
            features['median_score'] = np.median(scores)
        else:
            features['max_score'] = 0.0
            features['min_score'] = 0.0
            features['mean_score'] = 0.0
            features['std_score'] = 0.0
            features['median_score'] = 0.0
        
        features['num_results'] = len(results)
        
        hit_rank = -1
        for i, r in enumerate(results):
            if r.get('chunk_id') == doc_id or doc_id in str(r.get('chunk_id', '')):
                hit_rank = i + 1
                break
        
        features['hit_rank'] = hit_rank
        features['is_hit'] = 1.0 if hit_rank > 0 else 0.0
        features['normalized_hit_rank'] = hit_rank / TOPK if hit_rank > 0 else 1.0
        
        if hit_rank > 0 and hit_rank <= len(scores):
            features['hit_score'] = scores[hit_rank - 1]
        else:
            features['hit_score'] = 0.0
        
        features['score_gap'] = features['max_score'] - features['mean_score']
        features['score_range'] = features['max_score'] - features['min_score']
        
        if cluster_ids:
            unique_clusters = len(set(cluster_ids))
            features['cluster_diversity'] = unique_clusters / len(cluster_ids)
            features['cluster_entropy'] = self._calculate_entropy(cluster_ids)
        else:
            features['cluster_diversity'] = 0.0
            features['cluster_entropy'] = 0.0
        
        features['volume'] = len(results)
        features['score_variance'] = np.var(scores) if scores else 0.0
        
        if scores:
            sorted_scores = sorted(scores, reverse=True)
            if len(sorted_scores) >= 2:
                features['score_skewness'] = self._calculate_skewness(scores)
                features['score_kurtosis'] = self._calculate_kurtosis(scores)
            else:
                features['score_skewness'] = 0.0
                features['score_kurtosis'] = 0.0
        else:
            features['score_skewness'] = 0.0
            features['score_kurtosis'] = 0.0
        
        features['access_pattern_entropy'] = self._calculate_access_pattern_entropy(cluster_ids)
        
        return features
    
    def _calculate_entropy(self, items: List) -> float:
        """计算信息熵"""
        if not items:
            return 0.0
        counter = Counter(items)
        total = len(items)
        entropy = 0.0
        for count in counter.values():
            p = count / total
            if p > 0:
                entropy -= p * np.log2(p)
        return entropy
    
    def _calculate_skewness(self, data: List[float]) -> float:
        """计算偏度"""
        if len(data) < 3:
            return 0.0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return np.mean(((np.array(data) - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: List[float]) -> float:
        """计算峰度"""
        if len(data) < 4:
            return 0.0
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return np.mean(((np.array(data) - mean) / std) ** 4) - 3
    
    def _calculate_access_pattern_entropy(self, cluster_ids: List) -> float:
        """计算访问模式熵"""
        return self._calculate_entropy(cluster_ids)
    
    def generate_attack_dataset(self, corpus: Dict[str, Dict], member_ids: set, 
                                 non_member_ids: set, sample_size: int = 500) -> Tuple[np.ndarray, np.ndarray]:
        """生成攻击数据集"""
        all_features = []
        all_labels = []
        
        member_list = list(member_ids)[:sample_size]
        non_member_list = list(non_member_ids)[:sample_size]
        
        print(f"生成成员样本特征 ({len(member_list)} 个)...")
        for doc_id in tqdm(member_list, desc="成员样本"):
            if doc_id not in corpus:
                continue
            doc = corpus[doc_id]
            doc_text = doc.get('text', doc.get('content', ''))
            
            try:
                query_vectors = self.embedding_func([doc_text], return_dense=True)
                if query_vectors:
                    query_vector = query_vectors[0]['dense']
                    features = self.extract_response_features(query_vector, doc_id)
                    all_features.append(list(features.values()))
                    all_labels.append(1)
            except Exception as e:
                logger.error(f"处理成员样本 {doc_id} 失败: {e}")
        
        print(f"生成非成员样本特征 ({len(non_member_list)} 个)...")
        for doc_id in tqdm(non_member_list, desc="非成员样本"):
            if doc_id not in corpus:
                continue
            doc = corpus[doc_id]
            doc_text = doc.get('text', doc.get('content', ''))
            
            try:
                query_vectors = self.embedding_func([doc_text], return_dense=True)
                if query_vectors:
                    query_vector = query_vectors[0]['dense']
                    features = self.extract_response_features(query_vector, doc_id)
                    all_features.append(list(features.values()))
                    all_labels.append(0)
            except Exception as e:
                logger.error(f"处理非成员样本 {doc_id} 失败: {e}")
        
        return np.array(all_features), np.array(all_labels)
    
    def train_attack_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """训练多种攻击模型"""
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
        
        print("训练SVM攻击模型...")
        svm_model = SVC(kernel='rbf', probability=True, random_state=42)
        svm_model.fit(X_train_scaled, y_train)
        svm_pred = svm_model.predict(X_test_scaled)
        svm_prob = svm_model.predict_proba(X_test_scaled)[:, 1]
        
        results['svm'] = {
            'auc': roc_auc_score(y_test, svm_prob),
            'accuracy': accuracy_score(y_test, svm_pred),
            'precision': precision_score(y_test, svm_pred, zero_division=0),
            'recall': recall_score(y_test, svm_pred, zero_division=0),
            'f1': f1_score(y_test, svm_pred, zero_division=0)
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
        
        print("训练深度神经网络攻击模型...")
        try:
            from sklearn.neural_network import MLPClassifier
            dnn_model = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=42,
                early_stopping=True
            )
            dnn_model.fit(X_train_scaled, y_train)
            dnn_pred = dnn_model.predict(X_test_scaled)
            dnn_prob = dnn_model.predict_proba(X_test_scaled)[:, 1]
            
            results['dnn'] = {
                'auc': roc_auc_score(y_test, dnn_prob),
                'accuracy': accuracy_score(y_test, dnn_pred),
                'precision': precision_score(y_test, dnn_pred, zero_division=0),
                'recall': recall_score(y_test, dnn_pred, zero_division=0),
                'f1': f1_score(y_test, dnn_pred, zero_division=0)
            }
        except Exception as e:
            print(f"DNN训练失败: {e}")
            results['dnn'] = None
        
        return results


def load_data(data_dir: str, sample_size: Optional[int] = None) -> Tuple[List, Dict, Dict]:
    """加载数据集"""
    queries_path = os.path.join(data_dir, 'queries.json')
    with open(queries_path, 'r', encoding='utf-8') as f:
        queries = json.load(f)
    
    corpus_path = os.path.join(data_dir, 'corpus.json')
    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus_list = json.load(f)
    corpus = {doc['_id']: doc for doc in corpus_list}
    
    qrels = defaultdict(list)
    qrels_dir = os.path.join(data_dir, 'qrels')
    if os.path.exists(qrels_dir):
        for qrel_file in os.listdir(qrels_dir):
            qrel_path = os.path.join(qrels_dir, qrel_file)
            if qrel_file.endswith('.tsv'):
                with open(qrel_path, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f, delimiter='\t')
                    next(reader, None)
                    for row in reader:
                        if len(row) >= 2:
                            query_id = row[0]
                            doc_id = row[1]
                            score = int(row[2]) if len(row) > 2 else 1
                            qrels[query_id].append((doc_id, score))
            elif qrel_file.endswith('.json'):
                with open(qrel_path, 'r', encoding='utf-8') as f:
                    qrel_data = json.load(f)
                    for qid, rels in qrel_data.items():
                        if isinstance(rels, list):
                            for rel in rels:
                                if isinstance(rel, (list, tuple)) and len(rel) >= 2:
                                    qrels[qid].append((rel[0], rel[1] if len(rel) > 1 else 1))
    
    if sample_size is not None and sample_size > 0:
        queries = queries[:sample_size]
    
    return queries, corpus, dict(qrels)


def build_index(corpus: Dict, embedding_func, chunk_ids: List[str], doc_texts: List[str], encryption_strength: float = 0.5):
    """构建索引"""
    from encrypted_retrieval.vector_cluster import VectorClusterManager
    from encrypted_retrieval.weak_encryption import WeakEncryptionForCenters
    
    VECTOR_FILE = os.path.join(TEMP_DIR, 'attack_vectors_enhanced.npy')
    CHUNK_IDS_FILE = os.path.join(TEMP_DIR, 'attack_chunk_ids_enhanced.npy')
    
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
    
    weak_encryptor = WeakEncryptionForCenters(encryption_strength=encryption_strength, random_state=42)
    
    print(f"加密聚类中心点 (强度: {encryption_strength})...")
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


def run_attack_with_defense(corpus, member_ids, non_member_ids, defense_config: DefenseConfig, encryption_strength: float):
    """运行带防御机制的攻击测试"""
    print(f"\n{'='*70}")
    print(f"防御配置:")
    print(f"  加密强度: {defense_config.encryption_strength}")
    print(f"  噪声级别: {defense_config.noise_level}")
    print(f"  离散化区间: {defense_config.discretize_bins}")
    print(f"  限制响应信息: {defense_config.limit_response_info}")
    print(f"  添加虚假结果: {defense_config.add_dummy_results}")
    print(f"  虚假结果比例: {defense_config.dummy_ratio}")
    print(f"{'='*70}")
    
    member_corpus = {doc_id: corpus[doc_id] for doc_id in member_ids if doc_id in corpus}
    member_ids_list = list(member_corpus.keys())
    member_texts = [member_corpus[doc_id].get('text', member_corpus[doc_id].get('content', '')) for doc_id in member_ids_list]
    
    hierarchical_tree, weak_encryptor, vectors, chunk_ids = build_index(
        member_corpus, simple_generate_embeddings, member_ids_list, member_texts, 
        encryption_strength=encryption_strength
    )
    
    retriever = SecureRetriever(hierarchical_tree, weak_encryptor, defense_config)
    
    attacker = ResponsePatternAttack(
        retriever=retriever,
        weak_encryptor=weak_encryptor,
        embedding_func=simple_generate_embeddings
    )
    
    print("\n生成攻击数据集...")
    X, y = attacker.generate_attack_dataset(
        corpus=corpus,
        member_ids=member_ids,
        non_member_ids=non_member_ids,
        sample_size=min(300, len(member_ids), len(non_member_ids))
    )
    
    print(f"\n攻击数据集大小: {len(X)} 样本")
    print(f"成员样本: {sum(y)} 个")
    print(f"非成员样本: {len(y) - sum(y)} 个")
    
    if len(X) < 10:
        print("错误: 样本数量不足")
        return None
    
    print("\n" + "=" * 70)
    print("攻击模型训练与评估")
    print("=" * 70)
    
    results = attacker.train_attack_models(X, y)
    
    return results


def main():
    print("=" * 70)
    print("增强版RESPONSE成员推理攻击测试")
    print("包含防御机制和响应模式攻击")
    print("=" * 70)
    
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq')
    SAMPLE_SIZE = int(os.environ.get('SAMPLE_SIZE', 500))
    
    print(f"\n加载数据集 (样本数: {SAMPLE_SIZE})...")
    queries, corpus, qrels = load_data(DATA_DIR, sample_size=SAMPLE_SIZE)
    
    member_ids = set()
    for rels in qrels.values():
        for docid, _ in rels:
            member_ids.add(docid)
    
    print(f"成员文档数: {len(member_ids)}")
    print(f"语料库大小: {len(corpus)}")
    
    if len(member_ids) == 0:
        print("警告: 未找到成员文档，使用语料库前1000个文档作为成员")
        member_ids = set(list(corpus.keys())[:1000])
    
    all_ids = set(corpus.keys())
    non_member_ids = all_ids - member_ids
    
    if len(non_member_ids) > len(member_ids):
        non_member_ids = set(list(non_member_ids)[:len(member_ids)])
    
    print(f"非成员文档数: {len(non_member_ids)}")
    
    all_results = {}
    
    print("\n" + "=" * 70)
    print("测试1: 无防御机制 (基线)")
    print("=" * 70)
    baseline_config = DefenseConfig(
        encryption_strength=0.2,
        noise_level=0.0,
        discretize_bins=100,
        limit_response_info=False,
        add_dummy_results=False
    )
    baseline_results = run_attack_with_defense(corpus, member_ids, non_member_ids, baseline_config, 0.2)
    if baseline_results:
        all_results['baseline'] = baseline_results
    
    print("\n" + "=" * 70)
    print("测试2: 增强加密强度")
    print("=" * 70)
    strong_enc_config = DefenseConfig(
        encryption_strength=0.5,
        noise_level=0.0,
        discretize_bins=100,
        limit_response_info=False,
        add_dummy_results=False
    )
    strong_enc_results = run_attack_with_defense(corpus, member_ids, non_member_ids, strong_enc_config, 0.5)
    if strong_enc_results:
        all_results['strong_encryption'] = strong_enc_results
    
    print("\n" + "=" * 70)
    print("测试3: 添加噪声扰动")
    print("=" * 70)
    noise_config = DefenseConfig(
        encryption_strength=0.5,
        noise_level=0.15,
        discretize_bins=100,
        limit_response_info=False,
        add_dummy_results=False
    )
    noise_results = run_attack_with_defense(corpus, member_ids, non_member_ids, noise_config, 0.5)
    if noise_results:
        all_results['noise_perturbation'] = noise_results
    
    print("\n" + "=" * 70)
    print("测试4: 分数离散化")
    print("=" * 70)
    discretize_config = DefenseConfig(
        encryption_strength=0.5,
        noise_level=0.15,
        discretize_bins=5,
        limit_response_info=False,
        add_dummy_results=False
    )
    discretize_results = run_attack_with_defense(corpus, member_ids, non_member_ids, discretize_config, 0.5)
    if discretize_results:
        all_results['score_discretization'] = discretize_results
    
    print("\n" + "=" * 70)
    print("测试5: 完整防御机制")
    print("=" * 70)
    full_defense_config = DefenseConfig(
        encryption_strength=0.5,
        noise_level=0.15,
        discretize_bins=5,
        limit_response_info=True,
        add_dummy_results=True,
        dummy_ratio=0.3
    )
    full_defense_results = run_attack_with_defense(corpus, member_ids, non_member_ids, full_defense_config, 0.5)
    if full_defense_results:
        all_results['full_defense'] = full_defense_results
    
    print("\n" + "=" * 70)
    print("综合结果对比")
    print("=" * 70)
    
    output_file = os.path.join(OUT_DIR, 'enhanced_response_attack_results.csv')
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Defense Mode', 'Attack Model', 'AUC', 'Accuracy', 'Precision', 'Recall', 'F1'])
        
        for mode, results in all_results.items():
            if results is None:
                continue
            for model_name, metrics in results.items():
                if metrics is None:
                    continue
                writer.writerow([
                    mode, model_name,
                    f"{metrics['auc']:.4f}",
                    f"{metrics['accuracy']:.4f}",
                    f"{metrics['precision']:.4f}",
                    f"{metrics['recall']:.4f}",
                    f"{metrics['f1']:.4f}"
                ])
    
    print(f"\n结果已保存到: {output_file}")
    
    print("\n" + "-" * 70)
    print("各防御模式下平均攻击效果对比:")
    print("-" * 70)
    print(f"{'防御模式':<25} {'平均AUC':<12} {'平均准确度':<12} {'安全性等级':<10}")
    print("-" * 70)
    
    for mode, results in all_results.items():
        if results is None:
            continue
        aucs = [m['auc'] for m in results.values() if m is not None]
        accs = [m['accuracy'] for m in results.values() if m is not None]
        if aucs and accs:
            avg_auc = np.mean(aucs)
            avg_acc = np.mean(accs)
            if avg_auc < 0.6:
                level = "高"
            elif avg_auc < 0.75:
                level = "中"
            else:
                level = "低"
            print(f"{mode:<25} {avg_auc:<12.4f} {avg_acc:<12.4f} {level:<10}")
    
    print("\n" + "=" * 70)
    print("增强版RESPONSE成员推理攻击测试完成")
    print("=" * 70)


if __name__ == '__main__':
    main()
