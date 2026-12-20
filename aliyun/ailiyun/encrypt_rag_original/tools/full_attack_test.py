#!/usr/bin/env python3
"""
RESPONSE成员推理攻击测试 - 完整版

包含防御机制：
1. 增强加密强度
2. 噪声扰动
3. 分数离散化
4. 限制响应信息
"""

import os
import sys
import json
import csv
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
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

TEMP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'temp_data')
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs'), exist_ok=True)

TOPK = 30
LOCAL_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'english_embedding_model')

print("加载嵌入模型...")
from sentence_transformers import SentenceTransformer
_model = SentenceTransformer(LOCAL_MODEL_PATH)
print("✅ 模型加载完成")

def get_embeddings(texts):
    return _model.encode(texts, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)

def load_data():
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', 'nq')
    
    with open(os.path.join(DATA_DIR, 'corpus.json'), 'r', encoding='utf-8') as f:
        corpus = {doc['_id']: doc for doc in json.load(f)}
    
    qrels = defaultdict(list)
    qrels_path = os.path.join(DATA_DIR, 'qrels', 'test.tsv')
    if os.path.exists(qrels_path):
        with open(qrels_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    qrels[row[0]].append((row[1], 1))
    
    member_ids = set(d for rels in qrels.values() for d, _ in rels)
    if not member_ids:
        member_ids = set(list(corpus.keys())[:100])
    
    non_member_ids = set(list(corpus.keys())) - member_ids
    non_member_ids = set(list(non_member_ids)[:len(member_ids)])
    
    return corpus, member_ids, non_member_ids

def build_simple_index(vectors, ids, enc_strength):
    from encrypted_retrieval.vector_cluster import VectorClusterManager
    from encrypted_retrieval.weak_encryption import WeakEncryptionForCenters
    
    cluster = VectorClusterManager(max_cluster_size=50, tree_depth=2, branching_factor=5)
    cluster.cluster_vectors(vectors)
    cluster.build_index(ids, [{'content': ''} for _ in ids])
    
    weak_enc = WeakEncryptionForCenters(encryption_strength=enc_strength, random_state=42)
    encrypted_centroids = np.array([weak_enc.encrypt_center(c) for c in cluster.cluster_centers])
    
    leaf_nodes = cluster.get_leaf_clusters()
    cluster_ids = [node.cluster_id for node in leaf_nodes.values()]
    
    clusters_map = {}
    for entry in (cluster.index_data or []):
        cid = int(entry.get('cluster_id'))
        vec_idx = entry.get('vector_index')
        clusters_map.setdefault(cid, []).append({'chunk_id': ids[vec_idx] if vec_idx < len(ids) else f"c{cid}"})
    
    return {'centroids': encrypted_centroids, 'cluster_ids': cluster_ids, 'clusters': clusters_map}, weak_enc

class SecureRetriever:
    def __init__(self, tree, weak_enc, noise_level=0.0, discretize_bins=100, add_dummy=False):
        self.centroids = tree['centroids']
        self.cluster_ids = tree['cluster_ids']
        self.clusters = tree['clusters']
        self.weak_enc = weak_enc
        self.noise_level = noise_level
        self.discretize_bins = discretize_bins
        self.add_dummy = add_dummy
    
    def retrieve(self, query_vec, top_k=TOPK):
        sims = []
        for c, cid in zip(self.centroids, self.cluster_ids):
            if isinstance(c, np.ndarray):
                sim = np.dot(query_vec, c) / (np.linalg.norm(query_vec) * np.linalg.norm(c) + 1e-10)
            else:
                sim = 0.0
            sims.append((cid, sim))
        
        sims.sort(key=lambda x: x[1], reverse=True)
        top_clusters = sims[:top_k]
        
        results, scores = [], []
        for cid, score in top_clusters:
            for chunk in self.clusters.get(cid, [])[:2]:
                results.append({'chunk_id': chunk['chunk_id'], 'score': float(score), 'cluster_id': cid})
                scores.append(float(score))
        
        if self.noise_level > 0 and scores:
            noise = np.random.normal(0, self.noise_level, len(scores))
            scores = [max(0, s + n) for s, n in zip(scores, noise)]
        
        if self.discretize_bins < 100 and scores:
            min_s, max_s = min(scores), max(scores)
            if max_s > min_s:
                scores = [min_s + int((s - min_s) / (max_s - min_s) * (self.discretize_bins - 1)) * (max_s - min_s) / self.discretize_bins for s in scores]
        
        if self.add_dummy and results:
            all_ids = [c['chunk_id'] for chunks in self.clusters.values() for c in chunks]
            for _ in range(min(3, len(results) // 3)):
                dummy_id = np.random.choice(all_ids) if all_ids else f"dummy_{_}"
                dummy_score = np.random.uniform(min(scores) * 0.8, max(scores) * 0.95) if scores else 0.5
                results.append({'chunk_id': dummy_id, 'score': dummy_score})
                scores.append(dummy_score)
        
        for i, r in enumerate(results):
            r['score'] = scores[i] if i < len(scores) else 0.0
        
        return results[:top_k]

def extract_features(retriever, weak_enc, query_vec, doc_id):
    enc_qvec = weak_enc.encrypt_query_for_search(query_vec)
    results = retriever.retrieve(enc_qvec)
    
    scores = [r.get('score', 0.0) for r in results]
    cluster_ids = [r.get('cluster_id', -1) for r in results]
    
    features = {}
    if scores:
        features['max_score'] = max(scores)
        features['min_score'] = min(scores)
        features['mean_score'] = np.mean(scores)
        features['std_score'] = np.std(scores)
    else:
        features.update({'max_score': 0.0, 'min_score': 0.0, 'mean_score': 0.0, 'std_score': 0.0})
    
    features['num_results'] = len(results)
    
    hit_rank = -1
    for i, r in enumerate(results):
        if r.get('chunk_id') == doc_id or doc_id in str(r.get('chunk_id', '')):
            hit_rank = i + 1
            break
    
    features['hit_rank'] = hit_rank
    features['is_hit'] = 1.0 if hit_rank > 0 else 0.0
    features['score_range'] = features['max_score'] - features['min_score']
    
    if cluster_ids:
        counts = Counter(cluster_ids)
        total = len(cluster_ids)
        features['cluster_entropy'] = -sum((c/total) * np.log2(c/total + 1e-10) for c in counts.values())
    else:
        features['cluster_entropy'] = 0.0
    
    features['volume'] = len(results)
    features['score_variance'] = np.var(scores) if scores else 0.0
    
    return features

def run_single_test(corpus, member_ids, non_member_ids, test_name, enc_strength, noise, bins, dummy, sample_size=50):
    print(f"\n{'='*60}")
    print(f"测试: {test_name}")
    print(f"配置: 加密强度={enc_strength}, 噪声={noise}, 离散化={bins}, 虚假结果={dummy}")
    print("=" * 60)
    
    member_corpus = {k: corpus[k] for k in member_ids if k in corpus}
    ids_list = list(member_corpus.keys())[:sample_size]
    texts = [member_corpus[k].get('text', member_corpus[k].get('content', '')) for k in ids_list]
    
    print(f"生成向量 ({len(texts)} 个文档)...")
    vectors = get_embeddings(texts)
    
    print("构建索引...")
    tree, weak_enc = build_simple_index(vectors, ids_list, enc_strength)
    
    retriever = SecureRetriever(tree, weak_enc, noise, bins, dummy)
    
    print("提取特征...")
    all_features, all_labels = [], []
    
    member_sample = list(member_ids)[:sample_size]
    non_member_sample = list(non_member_ids)[:sample_size]
    
    print(f"处理成员样本 ({len(member_sample)} 个)...")
    for doc_id in tqdm(member_sample, desc="成员"):
        if doc_id not in corpus: continue
        text = corpus[doc_id].get('text', corpus[doc_id].get('content', ''))
        vec = get_embeddings([text])[0]
        feat = extract_features(retriever, weak_enc, vec, doc_id)
        all_features.append(list(feat.values()))
        all_labels.append(1)
    
    print(f"处理非成员样本 ({len(non_member_sample)} 个)...")
    for doc_id in tqdm(non_member_sample, desc="非成员"):
        if doc_id not in corpus: continue
        text = corpus[doc_id].get('text', corpus[doc_id].get('content', ''))
        vec = get_embeddings([text])[0]
        feat = extract_features(retriever, weak_enc, vec, doc_id)
        all_features.append(list(feat.values()))
        all_labels.append(0)
    
    X, y = np.array(all_features), np.array(all_labels)
    
    if len(X) < 10:
        print("样本不足!")
        return None
    
    print(f"数据集大小: {len(X)} 样本")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    print("\n训练攻击模型...")
    
    print("  逻辑回归...")
    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(X_train_s, y_train)
    lr_pred = lr.predict(X_test_s)
    lr_prob = lr.predict_proba(X_test_s)[:, 1]
    lr_auc = roc_auc_score(y_test, lr_prob)
    lr_acc = accuracy_score(y_test, lr_pred)
    print(f"    >>> AUC: {lr_auc:.4f}, 准确度: {lr_acc:.4f}")
    
    print("  SVM...")
    svm = SVC(kernel='rbf', probability=True, random_state=42)
    svm.fit(X_train_s, y_train)
    svm_pred = svm.predict(X_test_s)
    svm_prob = svm.predict_proba(X_test_s)[:, 1]
    svm_auc = roc_auc_score(y_test, svm_prob)
    svm_acc = accuracy_score(y_test, svm_pred)
    print(f"    >>> AUC: {svm_auc:.4f}, 准确度: {svm_acc:.4f}")
    
    print("  随机森林...")
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X_train_s, y_train)
    rf_pred = rf.predict(X_test_s)
    rf_prob = rf.predict_proba(X_test_s)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_prob)
    rf_acc = accuracy_score(y_test, rf_pred)
    print(f"    >>> AUC: {rf_auc:.4f}, 准确度: {rf_acc:.4f}")
    
    print("  深度神经网络...")
    try:
        dnn = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=300, random_state=42)
        dnn.fit(X_train_s, y_train)
        dnn_pred = dnn.predict(X_test_s)
        dnn_prob = dnn.predict_proba(X_test_s)[:, 1]
        dnn_auc = roc_auc_score(y_test, dnn_prob)
        dnn_acc = accuracy_score(y_test, dnn_pred)
        print(f"    >>> AUC: {dnn_auc:.4f}, 准确度: {dnn_acc:.4f}")
    except Exception as e:
        print(f"    DNN训练失败: {e}")
        dnn_auc, dnn_acc = 0.5, 0.5
    
    avg_auc = (lr_auc + svm_auc + rf_auc + dnn_auc) / 4
    avg_acc = (lr_acc + svm_acc + rf_acc + dnn_acc) / 4
    
    print(f"\n>>> 平均结果: AUC = {avg_auc:.4f}, 准确度 = {avg_acc:.4f}")
    
    return {
        'lr': {'auc': lr_auc, 'acc': lr_acc},
        'svm': {'auc': svm_auc, 'acc': svm_acc},
        'rf': {'auc': rf_auc, 'acc': rf_acc},
        'dnn': {'auc': dnn_auc, 'acc': dnn_acc},
        'avg': {'auc': avg_auc, 'acc': avg_acc}
    }

def main():
    print("=" * 70)
    print("RESPONSE成员推理攻击测试 - 完整版")
    print("包含防御机制和响应模式攻击")
    print("=" * 70)
    
    print("\n加载数据...")
    corpus, member_ids, non_member_ids = load_data()
    print(f"成员文档: {len(member_ids)}, 非成员文档: {len(non_member_ids)}, 语料库: {len(corpus)}")
    
    results = {}
    
    configs = [
        ("1.基线(无防御)", 0.2, 0.0, 100, False),
        ("2.增强加密", 0.5, 0.0, 100, False),
        ("3.噪声扰动", 0.5, 0.15, 100, False),
        ("4.分数离散化", 0.5, 0.15, 5, False),
        ("5.完整防御", 0.5, 0.15, 5, True),
    ]
    
    for name, enc, noise, bins, dummy in configs:
        result = run_single_test(corpus, member_ids, non_member_ids, name, enc, noise, bins, dummy, sample_size=50)
        if result:
            results[name] = result
    
    print("\n" + "=" * 70)
    print("综合结果对比")
    print("=" * 70)
    print(f"{'防御模式':<20} {'平均AUC':<12} {'平均准确度':<12} {'安全性':<8}")
    print("-" * 60)
    
    for name, res in results.items():
        avg_auc = res['avg']['auc']
        avg_acc = res['avg']['acc']
        level = "高" if avg_auc < 0.6 else ("中" if avg_auc < 0.75 else "低")
        print(f"{name:<20} {avg_auc:<12.4f} {avg_acc:<12.4f} {level:<8}")
    
    output_file = os.path.join(os.path.dirname(__file__), '..', 'test_reports', 'test_logs', 'full_attack_results.csv')
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Mode', 'LR_AUC', 'LR_Acc', 'SVM_AUC', 'SVM_Acc', 'RF_AUC', 'RF_Acc', 'DNN_AUC', 'DNN_Acc', 'Avg_AUC', 'Avg_Acc', 'Security'])
        for name, res in results.items():
            writer.writerow([
                name,
                f"{res['lr']['auc']:.4f}", f"{res['lr']['acc']:.4f}",
                f"{res['svm']['auc']:.4f}", f"{res['svm']['acc']:.4f}",
                f"{res['rf']['auc']:.4f}", f"{res['rf']['acc']:.4f}",
                f"{res['dnn']['auc']:.4f}", f"{res['dnn']['acc']:.4f}",
                f"{res['avg']['auc']:.4f}", f"{res['avg']['acc']:.4f}",
                "高" if res['avg']['auc'] < 0.6 else ("中" if res['avg']['auc'] < 0.75 else "低")
            ])
    
    print(f"\n结果已保存: {output_file}")
    print("\n测试完成!")

if __name__ == '__main__':
    main()
