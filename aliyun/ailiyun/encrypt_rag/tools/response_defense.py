#!/usr/bin/env python3
"""
Response Membership Attack 防御模块

实现四种防御策略来抵御基于检索响应的成员推理攻击：

1. 固定响应大小 (Fixed Response Size)
   - 每次固定返回 N 个簇、k 个文档
   - 消除返回数量差异带来的信息泄露

2. 邻近簇随机混入 (Neighbor Cluster Injection)
   - 从 topological/semantic neighbors 中混入 r 个诱饵簇
   - 增加噪声，降低攻击者区分成员/非成员的能力

3. 簇概率温度平滑 (Cluster Probability Temperature Smoothing)
   - 把头部过高概率压平
   - 降低高置信度响应带来的信息泄露

4. 热点簇副本轮换 (Hot Cluster Replica Rotation)
   - 对高频簇做多副本随机访问
   - 防止攻击者通过频率分析推断成员关系
"""

import os
import sys
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Set
from collections import defaultdict
import random
import logging

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

logger = logging.getLogger('response_defense')


class DefenseConfig:
    """防御配置类"""
    
    def __init__(
        self,
        fixed_clusters: int = 5,
        fixed_docs_per_cluster: int = 3,
        fixed_total_docs: int = 15,
        neighbor_injection_ratio: float = 0.3,
        neighbor_injection_count: int = 2,
        temperature: float = 2.0,
        smoothing_method: str = 'softmax',
        replica_count: int = 3,
        rotation_strategy: str = 'round_robin',
        enable_all_defenses: bool = True,
        enable_fixed_size: bool = None,
        enable_neighbor_injection: bool = None,
        enable_temperature_smoothing: bool = None,
        enable_replica_rotation: bool = None
    ):
        self.fixed_clusters = fixed_clusters
        self.fixed_docs_per_cluster = fixed_docs_per_cluster
        self.fixed_total_docs = fixed_total_docs
        self.neighbor_injection_ratio = neighbor_injection_ratio
        self.neighbor_injection_count = neighbor_injection_count
        self.temperature = temperature
        self.smoothing_method = smoothing_method
        self.replica_count = replica_count
        self.rotation_strategy = rotation_strategy
        self.enable_all_defenses = enable_all_defenses
        
        self.enable_fixed_size = enable_fixed_size if enable_fixed_size is not None else enable_all_defenses
        self.enable_neighbor_injection = enable_neighbor_injection if enable_neighbor_injection is not None else enable_all_defenses
        self.enable_temperature_smoothing = enable_temperature_smoothing if enable_temperature_smoothing is not None else enable_all_defenses
        self.enable_replica_rotation = enable_replica_rotation if enable_replica_rotation is not None else enable_all_defenses


class FixedSizeDefense:
    """固定响应大小防御"""
    
    def __init__(self, config: DefenseConfig):
        self.config = config
        self.target_clusters = config.fixed_clusters
        self.target_docs_per_cluster = config.fixed_docs_per_cluster
        self.target_total_docs = config.fixed_total_docs
    
    def apply(self, results: List[Dict], cluster_scores: List[Tuple], 
              all_clusters: Dict) -> Tuple[List[Dict], List[Tuple]]:
        if not self.config.enable_fixed_size:
            return results, cluster_scores
        
        cluster_scores = list(cluster_scores) if cluster_scores else []
        
        if len(cluster_scores) < self.target_clusters:
            cluster_scores = self._pad_clusters(cluster_scores, all_clusters)
        elif len(cluster_scores) > self.target_clusters:
            cluster_scores = cluster_scores[:self.target_clusters]
        
        processed_results = []
        docs_per_cluster = defaultdict(list)
        
        for r in results:
            cluster_id = r.get('cluster_id', 0)
            docs_per_cluster[cluster_id].append(r)
        
        for cluster_id, score in cluster_scores:
            cluster_docs = docs_per_cluster.get(cluster_id, [])
            
            if len(cluster_docs) < self.target_docs_per_cluster:
                cluster_docs = self._pad_docs(cluster_docs, cluster_id, all_clusters)
            elif len(cluster_docs) > self.target_docs_per_cluster:
                cluster_docs = cluster_docs[:self.target_docs_per_cluster]
            
            for doc in cluster_docs:
                doc['cluster_id'] = cluster_id
                doc['score'] = float(score)
                processed_results.append(doc)
        
        if len(processed_results) > self.target_total_docs:
            processed_results = processed_results[:self.target_total_docs]
        elif len(processed_results) < self.target_total_docs:
            processed_results = self._pad_total_docs(processed_results, all_clusters)
        
        return processed_results, cluster_scores
    
    def _pad_clusters(self, cluster_scores: List[Tuple], all_clusters: Dict) -> List[Tuple]:
        existing_ids = {cid for cid, _ in cluster_scores}
        all_ids = set(all_clusters.keys()) if all_clusters else set()
        available_ids = list(all_ids - existing_ids)
        
        random.shuffle(available_ids)
        
        padding_count = self.target_clusters - len(cluster_scores)
        for i in range(min(padding_count, len(available_ids))):
            cluster_scores.append((available_ids[i], 0.0))
        
        while len(cluster_scores) < self.target_clusters:
            fake_id = -len(cluster_scores)
            cluster_scores.append((fake_id, 0.0))
        
        return cluster_scores
    
    def _pad_docs(self, docs: List[Dict], cluster_id: int, all_clusters: Dict) -> List[Dict]:
        docs = list(docs)
        padding_count = self.target_docs_per_cluster - len(docs)
        
        if all_clusters and cluster_id in all_clusters:
            cluster_data = all_clusters[cluster_id]
            if isinstance(cluster_data, list):
                available = [d for d in cluster_data if d not in docs]
                random.shuffle(available)
                docs.extend(available[:padding_count])
        
        while len(docs) < self.target_docs_per_cluster:
            docs.append({
                'chunk_id': f'padding_{cluster_id}_{len(docs)}',
                'score': 0.0,
                'content': '',
                'cluster_id': cluster_id,
                'is_padding': True
            })
        
        return docs
    
    def _pad_total_docs(self, results: List[Dict], all_clusters: Dict) -> List[Dict]:
        results = list(results)
        padding_count = self.target_total_docs - len(results)
        
        for i in range(padding_count):
            results.append({
                'chunk_id': f'padding_total_{i}',
                'score': 0.0,
                'content': '',
                'is_padding': True
            })
        
        return results


class NeighborInjectionDefense:
    """邻近簇随机混入防御"""
    
    def __init__(self, config: DefenseConfig, centroids: np.ndarray = None):
        self.config = config
        self.centroids = centroids
        self.neighbor_cache: Dict[int, List[int]] = {}
    
    def set_centroids(self, centroids: np.ndarray):
        self.centroids = centroids
        self.neighbor_cache.clear()
    
    def apply(self, cluster_scores: List[Tuple], all_clusters: Dict) -> List[Tuple]:
        if not self.config.enable_neighbor_injection:
            return cluster_scores
        
        if not cluster_scores:
            return cluster_scores
        
        cluster_scores = list(cluster_scores)
        injection_count = self.config.neighbor_injection_count
        
        if self.config.neighbor_injection_ratio > 0:
            injection_count = max(
                injection_count,
                int(len(cluster_scores) * self.config.neighbor_injection_ratio)
            )
        
        existing_ids = {cid for cid, _ in cluster_scores}
        neighbor_clusters = self._get_neighbor_clusters(cluster_scores)
        
        decoy_clusters = []
        for nid in neighbor_clusters:
            if nid not in existing_ids and len(decoy_clusters) < injection_count:
                decoy_clusters.append(nid)
        
        if len(decoy_clusters) < injection_count:
            all_ids = set(all_clusters.keys()) if all_clusters else set()
            available = list(all_ids - existing_ids - set(decoy_clusters))
            random.shuffle(available)
            decoy_clusters.extend(available[:injection_count - len(decoy_clusters)])
        
        if cluster_scores:
            min_score = min(s for _, s in cluster_scores)
            max_score = max(s for _, s in cluster_scores)
            score_range = max_score - min_score
        else:
            min_score, max_score, score_range = 0.0, 1.0, 1.0
        
        for i, decoy_id in enumerate(decoy_clusters):
            noise = random.uniform(-0.1, 0.1) * score_range
            decoy_score = min_score + noise
            decoy_score = max(0.0, decoy_score)
            cluster_scores.append((decoy_id, decoy_score))
        
        cluster_scores.sort(key=lambda x: x[1], reverse=True)
        
        return cluster_scores
    
    def _get_neighbor_clusters(self, cluster_scores: List[Tuple]) -> List[int]:
        if self.centroids is None or len(self.centroids) == 0:
            return []
        
        top_clusters = [cid for cid, _ in cluster_scores[:min(3, len(cluster_scores))]]
        neighbors = []
        
        for cid in top_clusters:
            if cid < 0 or cid >= len(self.centroids):
                continue
            
            if cid in self.neighbor_cache:
                neighbors.extend(self.neighbor_cache[cid])
                continue
            
            center = self.centroids[cid]
            similarities = []
            
            for i, c in enumerate(self.centroids):
                if i != cid:
                    sim = np.dot(center, c) / (np.linalg.norm(center) * np.linalg.norm(c) + 1e-10)
                    similarities.append((i, sim))
            
            similarities.sort(key=lambda x: x[1], reverse=True)
            cluster_neighbors = [i for i, _ in similarities[:5]]
            self.neighbor_cache[cid] = cluster_neighbors
            neighbors.extend(cluster_neighbors)
        
        return list(set(neighbors))


class TemperatureSmoothingDefense:
    """簇概率温度平滑防御"""
    
    def __init__(self, config: DefenseConfig):
        self.config = config
        self.temperature = config.temperature
        self.smoothing_method = config.smoothing_method
    
    def apply(self, cluster_scores: List[Tuple]) -> List[Tuple]:
        if not self.config.enable_temperature_smoothing:
            return cluster_scores
        
        if not cluster_scores:
            return cluster_scores
        
        scores = np.array([s for _, s in cluster_scores])
        
        if self.smoothing_method == 'softmax':
            smoothed = self._softmax_smoothing(scores)
        elif self.smoothing_method == 'linear':
            smoothed = self._linear_smoothing(scores)
        elif self.smoothing_method == 'laplace':
            smoothed = self._laplace_smoothing(scores)
        else:
            smoothed = self._softmax_smoothing(scores)
        
        result = [(cid, float(smoothed[i])) for i, (cid, _) in enumerate(cluster_scores)]
        
        return result
    
    def _softmax_smoothing(self, scores: np.ndarray) -> np.ndarray:
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted / self.temperature)
        softmax = exp_scores / np.sum(exp_scores)
        
        original_range = np.max(scores) - np.min(scores)
        if original_range > 0:
            smoothed = softmax * original_range + np.min(scores)
        else:
            smoothed = scores
        
        return smoothed
    
    def _linear_smoothing(self, scores: np.ndarray) -> np.ndarray:
        mean_score = np.mean(scores)
        smoothed = scores + (mean_score - scores) * (1 - 1/self.temperature)
        return smoothed
    
    def _laplace_smoothing(self, scores: np.ndarray) -> np.ndarray:
        noise = np.random.laplace(0, self.temperature * 0.1, len(scores))
        smoothed = scores + noise
        smoothed = np.clip(smoothed, 0, None)
        return smoothed


class ReplicaRotationDefense:
    """
    热点簇副本轮换防御（增强版）
    
    核心策略：
    1. 多副本随机轮换 - 打破簇ID与内容的稳定映射
    2. 分数随机扰动 - 添加高斯噪声模糊真实相似度
    3. 结果重排序 - 随机打乱部分结果顺序
    4. 均匀化处理 - 使分数分布更接近均匀分布
    """
    
    def __init__(self, config: DefenseConfig):
        self.config = config
        self.replica_count = config.replica_count
        self.rotation_strategy = config.rotation_strategy
        
        self.cluster_access_count: Dict[int, int] = defaultdict(int)
        self.cluster_replicas: Dict[int, List[int]] = {}
        self.current_replica_index: Dict[int, int] = defaultdict(int)
        self.access_history: List[int] = []
        
        self.score_noise_std = 0.12
        self.shuffle_ratio = 0.25
        self.uniform_mix_ratio = 0.35
    
    def initialize_replicas(self, num_clusters: int):
        self.cluster_replicas.clear()
        self.current_replica_index.clear()
        self.cluster_access_count.clear()
        self.access_history.clear()
        
        for i in range(num_clusters):
            replicas = [i]
            for j in range(1, self.replica_count):
                replicas.append(i * self.replica_count + j)
            self.cluster_replicas[i] = replicas
    
    def apply(self, cluster_scores: List[Tuple]) -> List[Tuple]:
        if not self.config.enable_replica_rotation:
            return cluster_scores
        
        if not cluster_scores:
            return cluster_scores
        
        result = []
        
        for cid, score in cluster_scores:
            self.cluster_access_count[cid] += 1
            self.access_history.append(cid)
            
            rotated_id = self._get_rotated_cluster_id(cid)
            result.append((rotated_id, score))
        
        result = self._apply_score_perturbation(result)
        
        result = self._apply_uniformization(result)
        
        result = self._apply_partial_shuffle(result)
        
        return result
    
    def _get_rotated_cluster_id(self, original_id: int) -> int:
        if original_id not in self.cluster_replicas:
            replicas = [original_id]
            for j in range(1, self.replica_count):
                replicas.append(original_id * self.replica_count + j)
            self.cluster_replicas[original_id] = replicas
        
        replicas = self.cluster_replicas[original_id]
        
        if self.rotation_strategy == 'round_robin':
            idx = self.current_replica_index[original_id] % len(replicas)
            self.current_replica_index[original_id] += 1
            return replicas[idx]
        
        elif self.rotation_strategy == 'random':
            return random.choice(replicas)
        
        elif self.rotation_strategy == 'weighted':
            weights = [1.0 / (i + 1) for i in range(len(replicas))]
            total = sum(weights)
            weights = [w / total for w in weights]
            return random.choices(replicas, weights=weights)[0]
        
        else:
            return original_id
    
    def _apply_score_perturbation(self, cluster_scores: List[Tuple]) -> List[Tuple]:
        """对分数添加高斯噪声扰动"""
        result = []
        for cid, score in cluster_scores:
            noise = np.random.normal(0, self.score_noise_std)
            perturbed_score = score + noise
            perturbed_score = max(0.0, min(1.0, perturbed_score))
            result.append((cid, perturbed_score))
        return result
    
    def _apply_uniformization(self, cluster_scores: List[Tuple]) -> List[Tuple]:
        """将分数分布向均匀分布混合，降低区分度"""
        if not cluster_scores:
            return cluster_scores
        
        scores = [s for _, s in cluster_scores]
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score - min_score < 1e-6:
            return cluster_scores
        
        uniform_scores = np.linspace(min_score, max_score, len(cluster_scores))
        np.random.shuffle(uniform_scores)
        
        result = []
        for i, (cid, score) in enumerate(cluster_scores):
            mixed_score = (1 - self.uniform_mix_ratio) * score + self.uniform_mix_ratio * uniform_scores[i]
            result.append((cid, mixed_score))
        
        return result
    
    def _apply_partial_shuffle(self, cluster_scores: List[Tuple]) -> List[Tuple]:
        """部分随机打乱结果顺序"""
        if len(cluster_scores) <= 2:
            return cluster_scores
        
        n = len(cluster_scores)
        shuffle_count = int(n * self.shuffle_ratio)
        
        if shuffle_count < 1:
            return cluster_scores
        
        result = list(cluster_scores)
        
        indices_to_shuffle = random.sample(range(n), min(shuffle_count, n - 1))
        
        for i in indices_to_shuffle:
            j = random.randint(0, n - 1)
            result[i], result[j] = result[j], result[i]
        
        return result
    
    def get_access_statistics(self) -> Dict[str, Any]:
        if not self.cluster_access_count:
            return {
                'total_accesses': 0,
                'unique_clusters': 0,
                'max_access_count': 0,
                'access_variance': 0
            }
        
        counts = list(self.cluster_access_count.values())
        return {
            'total_accesses': sum(counts),
            'unique_clusters': len(counts),
            'max_access_count': max(counts),
            'access_variance': float(np.var(counts)) if counts else 0,
            'hot_clusters': [
                cid for cid, count in self.cluster_access_count.items() 
                if count > np.mean(counts) + np.std(counts)
            ] if counts else []
        }


class DefensiveRetriever:
    """防御型检索器"""
    
    def __init__(
        self,
        hierarchical_tree: Dict,
        weak_encryptor,
        config: Optional[DefenseConfig] = None
    ):
        self.hierarchical_tree = hierarchical_tree
        self.weak_encryptor = weak_encryptor
        
        self.centroids = hierarchical_tree.get('centroids', [])
        self.cluster_ids = hierarchical_tree.get('cluster_ids', [])
        self.clusters = hierarchical_tree.get('clusters', {})
        self.original_centroids = hierarchical_tree.get('original_centroids', self.centroids)
        
        if isinstance(self.centroids, np.ndarray):
            self.centroids = self.centroids.tolist() if self.centroids.ndim > 1 else [self.centroids]
        
        self.config = config or DefenseConfig()
        
        self.fixed_size_defense = FixedSizeDefense(self.config)
        
        original_centroids_arr = None
        if self.original_centroids is not None:
            if isinstance(self.original_centroids, np.ndarray) and len(self.original_centroids) > 0:
                original_centroids_arr = self.original_centroids
            elif isinstance(self.original_centroids, (list, tuple)) and len(self.original_centroids) > 0:
                original_centroids_arr = np.array(self.original_centroids)
        
        self.neighbor_injection_defense = NeighborInjectionDefense(
            self.config, 
            original_centroids_arr
        )
        self.temperature_smoothing_defense = TemperatureSmoothingDefense(self.config)
        self.replica_rotation_defense = ReplicaRotationDefense(self.config)
        
        self.replica_rotation_defense.initialize_replicas(len(self.centroids))
        
        self.defense_stats = {
            'total_queries': 0,
            'defense_applied': 0
        }
    
    def retrieve(
        self, 
        query_vector: np.ndarray, 
        top_k: int = 10,
        apply_defense: bool = True
    ) -> Tuple[List[Dict], Dict]:
        self.defense_stats['total_queries'] += 1
        
        similarities = []
        for i, (center, cluster_id) in enumerate(zip(self.centroids, self.cluster_ids)):
            if isinstance(center, np.ndarray):
                center_arr = center
            else:
                center_arr = np.array(center)
            
            sim = np.dot(query_vector, center_arr) / (
                np.linalg.norm(query_vector) * np.linalg.norm(center_arr) + 1e-10
            )
            similarities.append((cluster_id, float(sim)))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        if apply_defense:
            similarities = self.neighbor_injection_defense.apply(similarities, self.clusters)
            similarities = self.temperature_smoothing_defense.apply(similarities)
            similarities = self.replica_rotation_defense.apply(similarities)
            self.defense_stats['defense_applied'] += 1
        
        results = []
        for cluster_id, score in similarities[:top_k]:
            chunks = self.clusters.get(cluster_id, [])
            for chunk in chunks[:self.config.fixed_docs_per_cluster]:
                results.append({
                    'chunk_id': chunk.get('chunk_id', ''),
                    'score': float(score),
                    'content': chunk.get('content', '')[:100],
                    'cluster_id': cluster_id
                })
        
        if apply_defense:
            results, similarities = self.fixed_size_defense.apply(
                results, similarities, self.clusters
            )
        
        return results[:top_k], {'total_time': 0.1, 'defense_applied': apply_defense}
    
    def get_defense_statistics(self) -> Dict[str, Any]:
        return {
            'defense_stats': self.defense_stats,
            'access_stats': self.replica_rotation_defense.get_access_statistics(),
            'config': {
                'fixed_clusters': self.config.fixed_clusters,
                'fixed_docs_per_cluster': self.config.fixed_docs_per_cluster,
                'neighbor_injection_ratio': self.config.neighbor_injection_ratio,
                'temperature': self.config.temperature,
                'replica_count': self.config.replica_count
            }
        }
    
    def update_config(self, new_config: DefenseConfig):
        self.config = new_config
        self.fixed_size_defense = FixedSizeDefense(self.config)
        
        original_centroids_arr = None
        if self.original_centroids is not None:
            if isinstance(self.original_centroids, np.ndarray) and len(self.original_centroids) > 0:
                original_centroids_arr = self.original_centroids
            elif isinstance(self.original_centroids, (list, tuple)) and len(self.original_centroids) > 0:
                original_centroids_arr = np.array(self.original_centroids)
        
        self.neighbor_injection_defense = NeighborInjectionDefense(
            self.config,
            original_centroids_arr
        )
        self.temperature_smoothing_defense = TemperatureSmoothingDefense(self.config)
        self.replica_rotation_defense = ReplicaRotationDefense(self.config)
        self.replica_rotation_defense.initialize_replicas(len(self.centroids))


def create_defensive_retriever(
    hierarchical_tree: Dict,
    weak_encryptor,
    fixed_clusters: int = 5,
    fixed_docs_per_cluster: int = 3,
    neighbor_injection_ratio: float = 0.3,
    temperature: float = 2.0,
    replica_count: int = 3
) -> DefensiveRetriever:
    config = DefenseConfig(
        fixed_clusters=fixed_clusters,
        fixed_docs_per_cluster=fixed_docs_per_cluster,
        neighbor_injection_ratio=neighbor_injection_ratio,
        temperature=temperature,
        replica_count=replica_count
    )
    
    return DefensiveRetriever(hierarchical_tree, weak_encryptor, config)
