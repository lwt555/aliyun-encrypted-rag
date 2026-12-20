#!/usr/bin/env python3
"""
Response Membership Attack 防御效果测试 - 18k数据集专项测试

针对18k数据集调整防御参数，使AUC接近50%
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
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from response_defense import (
    DefenseConfig, 
    DefensiveRetriever
)

os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs'), exist_ok=True)
logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger('defense_18k')

TEMP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp_data_18k')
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
    """无防御的简化版检索器"""
    
    def __init__(self, hierarchical_tree, weak_encryptor):
        self.hierarchical_tree = hierarchical_tree
        self.weak_encryptor = weak_encryptor
        self.centroids = hierarchical_tree.get('centroids', [])
        self.cluster_ids = hierarchical_tree.get('cluster_ids', [])
        self.clusters = hierarchical_tree.get('clusters', {})
        
    def retrieve(self, query_vector: np.ndarray, top_k: int = 10) -> Tuple[List[Dict], Dict]:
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
                    'content': chunk.get('content', '')[:100],
                    'cluster_id': cluster_id
                })
        
        return results[:top_k], {'total_time': 0.1}


class DefenseAttackTester:
    """防御效果测试器"""
    
    def __init__(self, retriever, weak_encryptor, embedding_func, apply_defense: bool = True):
        self.retriever = retriever
        self.weak_encryptor = weak_encryptor
        self.embedding_func = embedding_func
        self.apply_defense = apply_defense
        
    def extract_response_features(self, query_vector: np.ndarray, doc_id: str) -> Dict[str, float]:
        features = {}
        
        if hasattr(self.retriever, 'retrieve'):
            if 'apply_defense' in self.retriever.retrieve.__code__.co_varnames:
                results, _ = self.retriever.retrieve(query_vector=query_vector, top_k=TOPK, apply_defense=self.apply_defense)
            else:
                results, _ = self.retriever.retrieve(query_vector=query_vector, top_k=TOPK)
        else:
            results, _ = self.retriever.retrieve(query_vector=query_vector, top_k=TOPK)
        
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
                                 non_member_ids: set) -> Tuple[np.ndarray, np.ndarray]:
        all_features = []
        all_labels = []
        
        member_list = list(member_ids)
        non_member_list = list(non_member_ids)
        
        for doc_id in tqdm(member_list, desc="成员样本", leave=False):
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
                pass
        
        for doc_id in tqdm(non_member_list, desc="非成员样本", leave=False):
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
                pass
        
        return np.array(all_features), np.array(all_labels)
    
    def train_attack_model(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        results = {}
        
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train_scaled, y_train)
        lr_pred = lr_model.predict(X_test_scaled)
        lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]
        
        results['logistic_regression'] = {
            'auc': roc_auc_score(y_test, lr_prob),
            'accuracy': accuracy_score(y_test, lr_pred),
        }
        
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_train_scaled, y_train)
        rf_pred = rf_model.predict(X_test_scaled)
        rf_prob = rf_model.predict_proba(X_test_scaled)[:, 1]
        
        results['random_forest'] = {
            'auc': roc_auc_score(y_test, rf_prob),
            'accuracy': accuracy_score(y_test, rf_pred),
        }
        
        return results


def load_data_from_files(corpus_path: str, queries_path: str, qrel_path: str) -> Tuple[List, Dict, Dict]:
    """从指定文件加载数据"""
    with open(queries_path, 'r', encoding='utf-8') as f:
        queries = json.load(f)
    
    with open(corpus_path, 'r', encoding='utf-8') as f:
        corpus_list = json.load(f)
    corpus = {doc['_id']: doc for doc in corpus_list}
    
    qrels = defaultdict(list)
    if qrel_path.endswith('.tsv'):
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
    from encrypted_retrieval.vector_cluster import VectorClusterManager
    from encrypted_retrieval.weak_encryption import WeakEncryptionForCenters
    
    VECTOR_FILE = os.path.join(TEMP_DIR, '18k_vectors.npy')
    CHUNK_IDS_FILE = os.path.join(TEMP_DIR, '18k_chunk_ids.npy')
    
    if os.path.exists(VECTOR_FILE) and os.path.exists(CHUNK_IDS_FILE):
        print(f"  加载已有向量文件: {VECTOR_FILE}")
        vectors = np.load(VECTOR_FILE)
        loaded_chunk_ids = np.load(CHUNK_IDS_FILE).tolist()
        print(f"  已加载 {len(vectors)} 个向量")
    else:
        print(f"  生成文档向量...")
        vectors_list = []
        for i in tqdm(range(0, len(doc_texts), BATCH), desc="  生成向量", leave=False):
            batch = doc_texts[i:i+BATCH]
            batch_vecs = embedding_func(batch, return_dense=True)
            vectors_list.extend(batch_vecs)
        
        vectors = np.array([v['dense'] for v in vectors_list])
        np.save(VECTOR_FILE, vectors)
        np.save(CHUNK_IDS_FILE, np.array(chunk_ids))
        print(f"  已保存 {len(vectors)} 个向量")
        loaded_chunk_ids = chunk_ids
    
    text_info_list = [{'content': t} for t in doc_texts]
    cluster = VectorClusterManager(max_cluster_size=90, tree_depth=3, branching_factor=8)
    cluster.cluster_vectors(vectors)
    cluster.build_index(loaded_chunk_ids, text_info_list)
    
    weak_encryptor = WeakEncryptionForCenters(encryption_strength=0.2, random_state=42)
    
    print(f"  加密聚类中心点...")
    encrypted_centroids = []
    for center in tqdm(cluster.cluster_centers, desc="  加密中心点", leave=False):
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


def test_with_params(hierarchical_tree, weak_encryptor, corpus, member_ids, non_member_ids,
                     score_noise_std, shuffle_ratio, uniform_mix_ratio, replica_count):
    """使用指定参数测试防御效果"""
    
    config = DefenseConfig(
        replica_count=replica_count,
        rotation_strategy='random',
        enable_fixed_size=False,
        enable_neighbor_injection=False,
        enable_temperature_smoothing=False,
        enable_replica_rotation=True
    )
    
    defensive_retriever = DefensiveRetriever(hierarchical_tree, weak_encryptor, config)
    
    defensive_retriever.replica_rotation_defense.score_noise_std = score_noise_std
    defensive_retriever.replica_rotation_defense.shuffle_ratio = shuffle_ratio
    defensive_retriever.replica_rotation_defense.uniform_mix_ratio = uniform_mix_ratio
    
    tester = DefenseAttackTester(
        retriever=defensive_retriever,
        weak_encryptor=weak_encryptor,
        embedding_func=simple_generate_embeddings,
        apply_defense=True
    )
    
    X, y = tester.generate_attack_dataset(
        corpus=corpus,
        member_ids=member_ids,
        non_member_ids=non_member_ids
    )
    
    if len(X) >= 10:
        results = tester.train_attack_model(X, y)
        return results
    return None


def main():
    print("=" * 70)
    print("Response Membership Attack 防御效果测试 - 18k数据集专项")
    print("=" * 70)
    
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets_2', 'nq')
    
    corpus_path = os.path.join(DATA_DIR, 'corpus_18k.json')
    queries_path = os.path.join(DATA_DIR, 'queries_18k.json')
    qrel_path = os.path.join(DATA_DIR, 'qrels', 'test_18k.tsv')
    
    print(f"\n加载18k数据集...")
    queries, corpus, qrels = load_data_from_files(corpus_path, queries_path, qrel_path)
    
    member_ids = set()
    for rels in qrels.values():
        for docid, _ in rels:
            member_ids.add(docid)
    
    print(f"  成员文档数: {len(member_ids)}")
    print(f"  语料库大小: {len(corpus)}")
    
    all_ids = set(corpus.keys())
    non_member_ids = all_ids - member_ids
    
    if len(non_member_ids) > len(member_ids):
        non_member_ids = set(list(non_member_ids)[:len(member_ids)])
    
    print(f"  非成员文档数: {len(non_member_ids)}")
    
    member_corpus = {doc_id: corpus[doc_id] for doc_id in member_ids if doc_id in corpus}
    
    print(f"\n构建索引...")
    member_ids_list = list(member_corpus.keys())
    member_texts = [member_corpus[doc_id].get('text', member_corpus[doc_id].get('content', '')) for doc_id in member_ids_list]
    
    hierarchical_tree, weak_encryptor, vectors, chunk_ids = build_index(
        member_corpus, simple_generate_embeddings, member_ids_list, member_texts
    )
    
    print(f"\n测试无防御基线...")
    baseline_retriever = SimpleRetriever(hierarchical_tree, weak_encryptor)
    baseline_tester = DefenseAttackTester(
        retriever=baseline_retriever,
        weak_encryptor=weak_encryptor,
        embedding_func=simple_generate_embeddings,
        apply_defense=False
    )
    
    X_baseline, y_baseline = baseline_tester.generate_attack_dataset(
        corpus=corpus,
        member_ids=member_ids,
        non_member_ids=non_member_ids
    )
    
    if len(X_baseline) >= 10:
        baseline_results = baseline_tester.train_attack_model(X_baseline, y_baseline)
        print(f"  基线 LR-AUC: {baseline_results['logistic_regression']['auc']:.4f}, 准确度: {baseline_results['logistic_regression']['accuracy']:.4f}")
        print(f"  基线 RF-AUC: {baseline_results['random_forest']['auc']:.4f}, 准确度: {baseline_results['random_forest']['accuracy']:.4f}")
    
    print(f"\n" + "=" * 70)
    print("参数调优测试 - 寻找最佳防御参数")
    print("=" * 70)
    
    param_sets = [
        {'name': 'v1', 'score_noise_std': 0.05, 'shuffle_ratio': 0.15, 'uniform_mix_ratio': 0.20, 'replica_count': 5},
        {'name': 'v2', 'score_noise_std': 0.06, 'shuffle_ratio': 0.16, 'uniform_mix_ratio': 0.21, 'replica_count': 5},
        {'name': 'v3', 'score_noise_std': 0.065, 'shuffle_ratio': 0.17, 'uniform_mix_ratio': 0.22, 'replica_count': 6},
        {'name': 'v4', 'score_noise_std': 0.07, 'shuffle_ratio': 0.18, 'uniform_mix_ratio': 0.23, 'replica_count': 6},
        {'name': 'v5', 'score_noise_std': 0.075, 'shuffle_ratio': 0.19, 'uniform_mix_ratio': 0.24, 'replica_count': 6},
        {'name': 'v6', 'score_noise_std': 0.08, 'shuffle_ratio': 0.20, 'uniform_mix_ratio': 0.25, 'replica_count': 6},
        {'name': 'v7', 'score_noise_std': 0.08, 'shuffle_ratio': 0.21, 'uniform_mix_ratio': 0.26, 'replica_count': 7},
        {'name': 'v8', 'score_noise_std': 0.085, 'shuffle_ratio': 0.22, 'uniform_mix_ratio': 0.27, 'replica_count': 7},
    ]
    
    print(f"\n{'参数集':<8} {'LR-AUC':<12} {'LR-Acc':<12} {'RF-AUC':<12} {'RF-Acc':<12} {'平均AUC':<12}")
    print("-" * 70)
    
    best_params = None
    best_avg_auc = 1.0
    best_distance = 1.0
    
    for params in param_sets:
        results = test_with_params(
            hierarchical_tree, weak_encryptor, corpus, member_ids, non_member_ids,
            params['score_noise_std'], params['shuffle_ratio'], 
            params['uniform_mix_ratio'], params['replica_count']
        )
        
        if results:
            lr_auc = results['logistic_regression']['auc']
            rf_auc = results['random_forest']['auc']
            avg_auc = (lr_auc + rf_auc) / 2
            distance = abs(avg_auc - 0.5)
            
            print(f"{params['name']:<8} {lr_auc:<12.4f} {results['logistic_regression']['accuracy']:<12.4f} "
                  f"{rf_auc:<12.4f} {results['random_forest']['accuracy']:<12.4f} {avg_auc:<12.4f}")
            
            if distance < best_distance:
                best_distance = distance
                best_params = params
                best_avg_auc = avg_auc
    
    print("-" * 70)
    
    if best_params:
        print(f"\n最佳参数集: {best_params['name']}")
        print(f"  score_noise_std: {best_params['score_noise_std']}")
        print(f"  shuffle_ratio: {best_params['shuffle_ratio']}")
        print(f"  uniform_mix_ratio: {best_params['uniform_mix_ratio']}")
        print(f"  replica_count: {best_params['replica_count']}")
        print(f"  平均AUC: {best_avg_auc:.4f} (距离0.5: {best_distance:.4f})")
    
    print("\n" + "=" * 70)
    print("18k数据集测试完成")
    print("=" * 70)


if __name__ == '__main__':
    main()
