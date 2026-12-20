#!/usr/bin/env python3
"""
RESPONSE成员推理攻击测试

基于检索响应的成员推理攻击（Membership Inference Attack via Response）
攻击者利用检索系统的响应（相似度分数、排名等）来判断某个文档是否在索引中。

攻击原理：
1. 成员样本（在索引中的文档）通常会产生更高的相似度分数
2. 非成员样本（不在索引中的文档）通常会产生较低的相似度分数
3. 通过分析响应特征，可以推断文档是否为成员

评估指标：
- AUC (Area Under ROC Curve)
- 准确度 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1分数
"""

import os
import sys
import json
import csv
import logging
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, roc_curve
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs'), exist_ok=True)
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'response_attack.log'), encoding='utf-8')
    ]
)
logger = logging.getLogger('response_attack')

TEMP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp_data')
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


class SimpleRetriever:
    """简化版检索器，用于攻击测试"""
    
    def __init__(self, hierarchical_tree, weak_encryptor):
        self.hierarchical_tree = hierarchical_tree
        self.weak_encryptor = weak_encryptor
        self.centroids = hierarchical_tree.get('centroids', [])
        self.cluster_ids = hierarchical_tree.get('cluster_ids', [])
        self.clusters = hierarchical_tree.get('clusters', {})
        
    def retrieve(self, query_vector: np.ndarray, top_k: int = 10) -> Tuple[List[Dict], Dict]:
        """执行检索"""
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
        for cluster_id, score in top_clusters:
            chunks = self.clusters.get(cluster_id, [])
            for chunk in chunks[:5]:
                results.append({
                    'chunk_id': chunk.get('chunk_id', ''),
                    'score': float(score),
                    'content': chunk.get('content', '')[:100]
                })
        
        return results[:top_k], {'total_time': 0.1}


class ResponseMembershipAttack:
    """RESPONSE成员推理攻击类"""
    
    def __init__(self, retriever, weak_encryptor, embedding_func):
        self.retriever = retriever
        self.weak_encryptor = weak_encryptor
        self.embedding_func = embedding_func
        
    def extract_response_features(self, query_vector: np.ndarray, doc_id: str) -> Dict[str, float]:
        """从检索响应中提取特征"""
        features = {}
        
        encrypted_qvec = self.weak_encryptor.encrypt_query_for_search(query_vector)
        results, _ = self.retriever.retrieve(query_vector=encrypted_qvec, top_k=TOPK)
        
        scores = [r.get('score', 0.0) for r in results]
        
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
        
        return features
    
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
    
    def train_attack_model(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """训练攻击模型"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        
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
    
    def score_based_attack(self, X: np.ndarray, y: np.ndarray, score_idx: int = 0) -> Dict[str, float]:
        """基于分数的简单阈值攻击"""
        scores = X[:, score_idx]
        
        best_threshold = 0.5
        best_accuracy = 0
        
        for threshold in np.linspace(scores.min(), scores.max(), 100):
            predictions = (scores >= threshold).astype(int)
            acc = accuracy_score(y, predictions)
            if acc > best_accuracy:
                best_accuracy = acc
                best_threshold = threshold
        
        predictions = (scores >= best_threshold).astype(int)
        
        return {
            'threshold': best_threshold,
            'auc': roc_auc_score(y, scores),
            'accuracy': accuracy_score(y, predictions),
            'precision': precision_score(y, predictions, zero_division=0),
            'recall': recall_score(y, predictions, zero_division=0),
            'f1': f1_score(y, predictions, zero_division=0)
        }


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


def build_index(corpus: Dict, embedding_func, chunk_ids: List[str], doc_texts: List[str]):
    """构建索引"""
    from encrypted_retrieval.vector_cluster import VectorClusterManager
    from encrypted_retrieval.weak_encryption import WeakEncryptionForCenters
    
    VECTOR_FILE = os.path.join(TEMP_DIR, 'attack_vectors.npy')
    CHUNK_IDS_FILE = os.path.join(TEMP_DIR, 'attack_chunk_ids.npy')
    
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
    print("RESPONSE成员推理攻击测试")
    print("=" * 70)
    
    LOCAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'english_embedding_model')
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    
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
    
    member_corpus = {doc_id: corpus[doc_id] for doc_id in member_ids if doc_id in corpus}
    
    print("\n构建索引...")
    member_ids_list = list(member_corpus.keys())
    member_texts = [member_corpus[doc_id].get('text', member_corpus[doc_id].get('content', '')) for doc_id in member_ids_list]
    
    hierarchical_tree, weak_encryptor, vectors, chunk_ids = build_index(
        member_corpus, simple_generate_embeddings, member_ids_list, member_texts
    )
    
    retriever = SimpleRetriever(hierarchical_tree, weak_encryptor)
    
    print("\n初始化攻击器...")
    attacker = ResponseMembershipAttack(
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
    
    print("\n" + "-" * 50)
    print("基于分数阈值的简单攻击:")
    print("-" * 50)
    score_attack = attacker.score_based_attack(X, y, score_idx=0)
    print(f"  最佳阈值:  {score_attack['threshold']:.4f}")
    print(f"  AUC:       {score_attack['auc']:.4f}")
    print(f"  准确度:    {score_attack['accuracy']:.4f}")
    print(f"  精确率:    {score_attack['precision']:.4f}")
    print(f"  召回率:    {score_attack['recall']:.4f}")
    print(f"  F1分数:    {score_attack['f1']:.4f}")
    
    output_file = os.path.join(OUT_DIR, 'response_attack_results.csv')
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Attack Method', 'AUC', 'Accuracy', 'Precision', 'Recall', 'F1'])
        writer.writerow(['Logistic Regression', lr_results['auc'], lr_results['accuracy'], 
                        lr_results['precision'], lr_results['recall'], lr_results['f1']])
        writer.writerow(['Random Forest', rf_results['auc'], rf_results['accuracy'], 
                        rf_results['precision'], rf_results['recall'], rf_results['f1']])
        writer.writerow(['Score Threshold', score_attack['auc'], score_attack['accuracy'], 
                        score_attack['precision'], score_attack['recall'], score_attack['f1']])
    
    print(f"\n结果已保存到: {output_file}")
    
    print("\n" + "=" * 70)
    print("安全性分析")
    print("=" * 70)
    
    avg_auc = (lr_results['auc'] + rf_results['auc'] + score_attack['auc']) / 3
    avg_acc = (lr_results['accuracy'] + rf_results['accuracy'] + score_attack['accuracy']) / 3
    
    print(f"\n平均攻击效果:")
    print(f"  平均AUC:    {avg_auc:.4f}")
    print(f"  平均准确度: {avg_acc:.4f}")
    
    if avg_auc < 0.6:
        security_level = "高"
        recommendation = "加密方案对成员推理攻击具有良好的抵抗能力"
    elif avg_auc < 0.75:
        security_level = "中"
        recommendation = "加密方案存在一定的信息泄露风险，建议增强加密强度"
    else:
        security_level = "低"
        recommendation = "加密方案对成员推理攻击的抵抗能力较弱，需要改进加密方案"
    
    print(f"\n安全性等级: {security_level}")
    print(f"建议: {recommendation}")
    
    print("\n" + "=" * 70)
    print("RESPONSE成员推理攻击测试完成")
    print("=" * 70)


if __name__ == '__main__':
    main()
