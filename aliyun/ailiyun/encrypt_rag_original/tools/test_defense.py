#!/usr/bin/env python3
"""
Response Membership Attack 防御效果测试

对比有无防御时的攻击效果，验证四种防御策略的有效性：
1. 固定响应大小
2. 邻近簇随机混入
3. 簇概率温度平滑
4. 热点簇副本轮换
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
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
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
    DefensiveRetriever, 
    create_defensive_retriever
)

os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs'), exist_ok=True)
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'defense_test.log'), encoding='utf-8')
    ]
)
logger = logging.getLogger('defense_test')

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
                                 non_member_ids: set, sample_size: int = 500) -> Tuple[np.ndarray, np.ndarray]:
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
            'precision': precision_score(y_test, lr_pred, zero_division=0),
            'recall': recall_score(y_test, lr_pred, zero_division=0),
            'f1': f1_score(y_test, lr_pred, zero_division=0)
        }
        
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


def load_data(data_dir: str, sample_size: Optional[int] = None) -> Tuple[List, Dict, Dict]:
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


def run_single_defense_test(retriever, weak_encryptor, corpus, member_ids, non_member_ids, 
                            defense_name: str, sample_size: int) -> Dict:
    """运行单个防御测试"""
    print(f"\n{'='*60}")
    print(f"测试防御策略: {defense_name}")
    print(f"{'='*60}")
    
    tester = DefenseAttackTester(
        retriever=retriever,
        weak_encryptor=weak_encryptor,
        embedding_func=simple_generate_embeddings,
        apply_defense=True
    )
    
    X, y = tester.generate_attack_dataset(
        corpus=corpus,
        member_ids=member_ids,
        non_member_ids=non_member_ids,
        sample_size=sample_size
    )
    
    print(f"\n攻击数据集大小: {len(X)} 样本")
    print(f"成员样本: {sum(y)} 个")
    print(f"非成员样本: {len(y) - sum(y)} 个")
    
    if len(X) < 10:
        print("错误: 样本数量不足")
        return {}
    
    results = tester.train_attack_model(X, y)
    
    return results


def main():
    print("=" * 70)
    print("Response Membership Attack 防御效果测试")
    print("=" * 70)
    
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq')
    SAMPLE_SIZE = int(os.environ.get('SAMPLE_SIZE', 300))
    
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
    
    all_results = {}
    
    print("\n" + "=" * 70)
    print("测试 1: 无防御基线")
    print("=" * 70)
    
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
        non_member_ids=non_member_ids,
        sample_size=min(200, len(member_ids), len(non_member_ids))
    )
    
    if len(X_baseline) >= 10:
        baseline_results = baseline_tester.train_attack_model(X_baseline, y_baseline)
        all_results['baseline'] = baseline_results
        
        print("\n无防御基线结果:")
        print("-" * 50)
        for model_name, metrics in baseline_results.items():
            print(f"\n{model_name}:")
            print(f"  AUC:       {metrics['auc']:.4f}")
            print(f"  准确度:    {metrics['accuracy']:.4f}")
            print(f"  F1分数:    {metrics['f1']:.4f}")
    
    defense_configs = [
        {
            'name': '增强副本轮换(推荐)',
            'config': DefenseConfig(
                replica_count=8,
                rotation_strategy='random',
                enable_fixed_size=False,
                enable_neighbor_injection=False,
                enable_temperature_smoothing=False,
                enable_replica_rotation=True
            )
        }
    ]
    
    for defense in defense_configs:
        print(f"\n{'='*70}")
        print(f"测试防御策略: {defense['name']}")
        print(f"{'='*70}")
        
        defensive_retriever = DefensiveRetriever(
            hierarchical_tree, 
            weak_encryptor, 
            defense['config']
        )
        
        tester = DefenseAttackTester(
            retriever=defensive_retriever,
            weak_encryptor=weak_encryptor,
            embedding_func=simple_generate_embeddings,
            apply_defense=True
        )
        
        X, y = tester.generate_attack_dataset(
            corpus=corpus,
            member_ids=member_ids,
            non_member_ids=non_member_ids,
            sample_size=min(200, len(member_ids), len(non_member_ids))
        )
        
        if len(X) >= 10:
            results = tester.train_attack_model(X, y)
            all_results[defense['name']] = results
            
            print(f"\n{defense['name']} 防御结果:")
            print("-" * 50)
            for model_name, metrics in results.items():
                print(f"\n{model_name}:")
                print(f"  AUC:       {metrics['auc']:.4f}")
                print(f"  准确度:    {metrics['accuracy']:.4f}")
                print(f"  F1分数:    {metrics['f1']:.4f}")
    
    print("\n" + "=" * 70)
    print("防御效果对比总结")
    print("=" * 70)
    
    output_file = os.path.join(OUT_DIR, 'defense_comparison_results.csv')
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Defense Strategy', 'Attack Model', 'AUC', 'Accuracy', 'Precision', 'Recall', 'F1'])
        
        for defense_name, results in all_results.items():
            for model_name, metrics in results.items():
                writer.writerow([
                    defense_name, 
                    model_name, 
                    f"{metrics['auc']:.4f}",
                    f"{metrics['accuracy']:.4f}",
                    f"{metrics['precision']:.4f}",
                    f"{metrics['recall']:.4f}",
                    f"{metrics['f1']:.4f}"
                ])
    
    print(f"\n结果已保存到: {output_file}")
    
    print("\n" + "-" * 60)
    print("AUC 对比 (越低防御效果越好):")
    print("-" * 60)
    print(f"{'防御策略':<20} {'LR-AUC':<12} {'RF-AUC':<12} {'平均AUC':<12}")
    print("-" * 60)
    
    for defense_name, results in all_results.items():
        lr_auc = results.get('logistic_regression', {}).get('auc', 0)
        rf_auc = results.get('random_forest', {}).get('auc', 0)
        avg_auc = (lr_auc + rf_auc) / 2
        print(f"{defense_name:<20} {lr_auc:<12.4f} {rf_auc:<12.4f} {avg_auc:<12.4f}")
    
    if 'baseline' in all_results and '综合防御' in all_results:
        baseline_auc = (all_results['baseline'].get('logistic_regression', {}).get('auc', 0) + 
                       all_results['baseline'].get('random_forest', {}).get('auc', 0)) / 2
        defense_auc = (all_results['综合防御'].get('logistic_regression', {}).get('auc', 0) + 
                      all_results['综合防御'].get('random_forest', {}).get('auc', 0)) / 2
        
        print("\n" + "-" * 60)
        print("防御效果评估:")
        print("-" * 60)
        print(f"基线攻击 AUC: {baseline_auc:.4f}")
        print(f"综合防御 AUC: {defense_auc:.4f}")
        print(f"AUC 降低: {baseline_auc - defense_auc:.4f} ({(baseline_auc - defense_auc) / baseline_auc * 100:.1f}%)")
        
        if defense_auc < 0.6:
            print("\n✅ 防御效果: 优秀 - 攻击者难以区分成员/非成员")
        elif defense_auc < 0.7:
            print("\n✓ 防御效果: 良好 - 显著降低了攻击效果")
        elif defense_auc < 0.8:
            print("\n△ 防御效果: 一般 - 有一定防御作用")
        else:
            print("\n✗ 防御效果: 较弱 - 需要增强防御参数")
    
    print("\n" + "=" * 70)
    print("防御测试完成")
    print("=" * 70)


if __name__ == '__main__':
    main()
