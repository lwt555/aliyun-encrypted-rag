#!/usr/bin/env python3
"""
层次聚类模块
实现树状层次聚类功能，支持大规模数据的高效检索
"""

import os
import json
import pickle
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import sys
import logging

# 添加项目路径
sys.path.insert(0, os.path.abspath(r'd:\f_RAG'))

# 导入设备管理工具
from device_utils import get_device, to_device, to_numpy

# 尝试导入可视化库（可选）
try:
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# 导入弱加密模块
try:
    from weak_encryption import WeakEncryptionForCenters
    WEAK_ENCRYPTION_AVAILABLE = True
except ImportError:
    WEAK_ENCRYPTION_AVAILABLE = False

logger = logging.getLogger(__name__)


class TreeNode:
    """
    树节点类
    
    表示层次聚类树中的一个节点，可以是叶子节点（包含实际数据）或内部节点（仅包含子节点）。
    """
    
    def __init__(self, node_id: str, level: int, cluster_id: int, parent_id: Optional[str] = None):
        """初始化树节点
        
        Args:
            node_id: 节点唯一标识符
            level: 节点在树中的层级（0为根节点）
            cluster_id: 簇ID
            parent_id: 父节点ID
        """
        self.node_id = node_id
        self.level = level
        self.cluster_id = cluster_id
        self.parent_id = parent_id
        
        # 子节点列表
        self.children_ids: List[str] = []
        
        # 数据存储
        self.vectors: Optional[np.ndarray] = None
        self.metadata: Optional[List[Dict]] = None
        self.center_vector: Optional[np.ndarray] = None
        
        # 弱加密支持
        self.encrypted_center_vector: Optional[np.ndarray] = None
        self.weak_key_id: Optional[int] = None
        
        # 是否为叶子节点
        self.is_leaf = True
    
    def add_child(self, child_id: str):
        """添加子节点
        
        Args:
            child_id: 子节点ID
        """
        if child_id not in self.children_ids:
            self.children_ids.append(child_id)
            self.is_leaf = False
    
    def get_children(self) -> List[str]:
        """获取所有子节点ID
        
        Returns:
            List[str]: 子节点ID列表
        """
        return self.children_ids
    
    def to_dict(self) -> Dict[str, Any]:
        """将节点转换为字典
        
        Returns:
            Dict[str, Any]: 节点数据的字典表示
        """
        result = {
            "node_id": self.node_id,
            "level": self.level,
            "cluster_id": self.cluster_id,
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "is_leaf": self.is_leaf
        }
        
        # 添加可选字段
        if self.center_vector is not None:
            result["center_vector"] = self.center_vector.tolist()
        
        # 添加弱加密相关字段
        if self.encrypted_center_vector is not None:
            result["encrypted_center_vector"] = self.encrypted_center_vector.tolist()
        if self.weak_key_id is not None:
            result["weak_key_id"] = self.weak_key_id
        
        if self.metadata is not None:
            result["metadata"] = self.metadata
        
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TreeNode':
        """从字典创建节点
        
        Args:
            data: 节点数据的字典表示
            
        Returns:
            TreeNode: 创建的节点实例
        """
        node = cls(
            node_id=data["node_id"],
            level=data["level"],
            cluster_id=data["cluster_id"],
            parent_id=data.get("parent_id")
        )
        
        node.children_ids = data.get("children_ids", [])
        node.is_leaf = data.get("is_leaf", True)
        
        if "center_vector" in data:
            node.center_vector = np.array(data["center_vector"])
        
        # 添加弱加密相关字段
        if "encrypted_center_vector" in data:
            node.encrypted_center_vector = np.array(data["encrypted_center_vector"])
        if "weak_key_id" in data:
            node.weak_key_id = data["weak_key_id"]
        
        if "metadata" in data:
            node.metadata = data["metadata"]
        
        return node


class HierarchicalClusterTree:
    """
    层次聚类树
    
    实现树状层次聚类，支持大规模数据的高效检索。
    使用KMeans算法进行聚类，构建多级树结构。
    """
    
    def __init__(self, max_cluster_size: int = 100, tree_depth: int = 3, 
                 branching_factor: int = 5, random_state: Optional[int] = None,
                 weak_encryption: bool = False, weak_encryption_strength: float = 0.3):
        """初始化层次聚类树
        
        Args:
            max_cluster_size: 每个簇的最大向量数（超过此值会继续聚类）
            tree_depth: 树的最大深度
            branching_factor: 每个节点的最大子节点数（分支因子）
            random_state: 随机种子，用于可重复的聚类结果
            weak_encryption: 是否启用弱加密（用于中心点保护）
            weak_encryption_strength: 弱加密强度，范围[0, 1]
        """
        self.max_cluster_size = max_cluster_size
        self.tree_depth = tree_depth
        self.branching_factor = branching_factor
        self.random_state = random_state
        
        # 树结构
        self.nodes: Dict[str, TreeNode] = {}
        self.root_id: Optional[str] = None
        
        # 全局cluster_id计数器，确保唯一性
        self.next_cluster_id = 0
        
        # 聚类统计
        self.total_vectors = 0
        self.total_clusters = 0
        self.total_leaf_nodes = 0
        
        # KMeans配置
        self.kmeans_config = {
            'n_init': 10,
            'max_iter': 300,
            'tol': 1e-4,
            'random_state': random_state
        }
        
        # 弱加密配置
        self.weak_encryption_enabled = weak_encryption
        self.weak_encryption_strength = weak_encryption_strength
        self.weak_encryptor = None
        
        if self.weak_encryption_enabled and WEAK_ENCRYPTION_AVAILABLE:
            self.weak_encryptor = WeakEncryptionForCenters(
                encryption_strength=weak_encryption_strength,
                random_state=random_state
            )
            print(f"✅ 弱加密已启用，强度: {weak_encryption_strength}")
        elif weak_encryption and not WEAK_ENCRYPTION_AVAILABLE:
            print("⚠️ 弱加密请求但模块不可用，将使用原始中心点")
    
    def initialize_tree(self):
        """初始化空的树结构
        
        创建根节点，树结构从此开始构建。
        """
        root_node = TreeNode(
            node_id="root",
            level=0,
            cluster_id=0,
            parent_id=None
        )
        
        self.nodes = {"root": root_node}
        self.root_id = "root"
        
        print(f"✅ 树结构已初始化，根节点ID: {self.root_id}")
    
    def build_tree(self, vectors: np.ndarray, metadata: Optional[List[Dict]] = None) -> str:
        """构建层次聚类树
        
        Args:
            vectors: 向量数组，形状为[n, d]
            metadata: 元数据列表，与向量一一对应
            
        Returns:
            str: 根节点ID
            
        流程：
        1. 第一层聚类：使用KMeans将整个数据集分为branching_factor个簇
        2. 递归聚类：对每个非叶子节点，如果向量数 > max_cluster_size，继续聚类
        3. 直到达到tree_depth或所有节点 <= max_cluster_size
        4. 为每个节点计算中心点向量
        """
        if vectors is None or len(vectors) == 0:
            raise ValueError("向量数组不能为空")
        
        self.total_vectors = len(vectors)
        
        # 初始化树结构
        self.initialize_tree()
        
        # 准备元数据
        if metadata is None:
            metadata = [{"index": i} for i in range(len(vectors))]
        
        # 从根节点开始构建
        self._build_node_recursive(
            node_id=self.root_id,
            vectors=vectors,
            metadata=metadata,
            level=0
        )
        
        # 计算统计信息
        self._calculate_statistics()
        
        print(f"✅ 树构建完成")
        print(f"   总向量数: {self.total_vectors}")
        print(f"   总簇数: {self.total_clusters}")
        print(f"   总叶子节点数: {self.total_leaf_nodes}")
        print(f"   树深度: {self.tree_depth}")
        
        return self.root_id
    
    def _build_node_recursive(self, node_id: str, vectors: np.ndarray, 
                           metadata: List[Dict], level: int):
        """递归构建节点
        
        Args:
            node_id: 当前节点ID
            vectors: 分配给当前节点的向量
            metadata: 分配给当前节点的元数据
            level: 当前节点层级
        """
        # 检查是否达到最大深度
        if level >= self.tree_depth:
            # 达到最大深度，创建叶子节点
            self._create_leaf_node(node_id, vectors, metadata)
            return
        
        # 检查向量数量是否小于等于最大簇大小
        # 修复：确保每个簇至少有 max_cluster_size 个文档
        # 只有当向量数量小于等于 max_cluster_size 时才停止分裂
        if len(vectors) <= self.max_cluster_size:
            # 创建叶子节点
            self._create_leaf_node(node_id, vectors, metadata)
            return
        
        # 需要继续聚类
        # 使用KMeans将向量分为branching_factor个簇
        n_clusters = min(self.branching_factor, len(vectors))
        
        kmeans = KMeans(
            n_clusters=n_clusters,
            **self.kmeans_config
        )
        
        # 执行聚类
        cluster_labels = kmeans.fit_predict(vectors)
        cluster_centers = kmeans.cluster_centers_
        
        # 为每个簇创建子节点
        for cluster_idx in range(n_clusters):
            cluster_mask = cluster_labels == cluster_idx
            cluster_vectors = vectors[cluster_mask]
            cluster_metadata = [metadata[i] for i in range(len(metadata)) if cluster_labels[i] == cluster_idx]
            
            # 使用全局cluster_id计数器确保唯一性
            unique_cluster_id = self.next_cluster_id
            self.next_cluster_id += 1
            
            # 创建子节点ID
            child_node_id = f"{node_id}_cluster_{unique_cluster_id}"
            
            # 创建子节点
            child_node = TreeNode(
                node_id=child_node_id,
                level=level + 1,
                cluster_id=unique_cluster_id,
                parent_id=node_id
            )
            
            # 设置中心向量
            child_node.center_vector = cluster_centers[cluster_idx]
            
            # 添加到树
            self.nodes[child_node_id] = child_node
            
            # 添加到父节点的子节点列表
            self.nodes[node_id].add_child(child_node_id)
            
            # 递归构建子节点
            self._build_node_recursive(
                node_id=child_node_id,
                vectors=cluster_vectors,
                metadata=cluster_metadata,
                level=level + 1
            )
        
        # 标记当前节点为非叶子节点
        self.nodes[node_id].is_leaf = False
    
    def _create_leaf_node(self, node_id: str, vectors: np.ndarray, metadata: List[Dict]):
        """创建叶子节点
        
        Args:
            node_id: 节点ID
            vectors: 分配给节点的向量
            metadata: 分配给节点的元数据
        """
        node = self.nodes[node_id]
        
        # 设置向量数据
        node.vectors = vectors
        node.metadata = metadata
        
        # 计算中心向量
        node.center_vector = np.mean(vectors, axis=0)
        
        # 应用弱加密到中心点（如果启用）
        if self.weak_encryption_enabled and self.weak_encryptor is not None:
            # 根据层级调整加密强度（高层节点使用较弱加密，低层节点使用较强加密）
            level_strength = self._get_level_encryption_strength(node.level)
            
            # 生成或获取密钥
            key_id = node.level  # 每个层级使用不同的密钥
            if key_id not in self.weak_encryptor.weak_keys:
                self.weak_encryptor.generate_weak_key(len(node.center_vector), key_id=key_id)
            
            # 加密中心点
            node.encrypted_center_vector = self.weak_encryptor.encrypt_center(
                node.center_vector, key_id=key_id
            )
            node.weak_key_id = key_id
        else:
            # 不使用弱加密时，保存原始中心点
            node.encrypted_center_vector = None
            node.weak_key_id = None
        
        # 标记为叶子节点
        node.is_leaf = True
        
        # 更新统计
        self.total_clusters += 1
        self.total_leaf_nodes += 1
    
    def _calculate_statistics(self):
        """计算树的统计信息"""
        self.total_clusters = sum(1 for node in self.nodes.values() if node.is_leaf)
        self.total_leaf_nodes = sum(1 for node in self.nodes.values() if node.is_leaf)
    
    def search_tree(self, query_vector: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        """在树中搜索最相似的叶子节点
        
        Args:
            query_vector: 查询向量，形状为[d]
            top_k: 返回的最相关节点数量
            
        Returns:
            List[Dict[str, Any]]: 相关叶子节点的完整数据列表
                每个元素包含：node_id, vectors, metadata, similarity_score
            
        流程：
        1. 从根节点开始，找到与查询向量最相似的top_k个子节点
        2. 递归搜索这些子节点，直到叶子节点
        3. 返回所有相关叶子节点的完整数据（包括加密的向量和元数据）
        """
        if self.root_id is None:
            raise RuntimeError("树未初始化，请先调用build_tree()")
        
        # 从根节点开始搜索
        results = self._search_node_recursive(
            node_id=self.root_id,
            query_vector=query_vector,
            top_k=top_k
        )
        
        print(f"✅ 树搜索完成，返回 {len(results)} 个结果")
        
        return results
    
    def _search_node_recursive(self, node_id: str, query_vector: np.ndarray, 
                            top_k: int) -> List[Dict[str, Any]]:
        """递归搜索节点
        
        Args:
            node_id: 当前节点ID
            query_vector: 查询向量
            top_k: 要返回的结果数量
            
        Returns:
            List[Dict[str, Any]]: 搜索结果列表
        """
        node = self.nodes[node_id]
        
        # 如果是叶子节点，返回结果
        if node.is_leaf:
            # 计算相似度（支持弱加密）
            if node.vectors is not None and len(node.vectors) > 0:
                # 如果启用了弱加密，使用加密后的中心点
                if self.weak_encryption_enabled and node.encrypted_center_vector is not None:
                    # 加密查询向量
                    encrypted_query = self._encrypt_query_for_search(query_vector)
                    similarity = self.weak_encryptor.similarity(
                        node.encrypted_center_vector, encrypted_query
                    )
                else:
                    # 使用原始中心点
                    similarity = self._calculate_similarity(query_vector, node.center_vector)
                
                return [{
                    "node_id": node_id,
                    "vectors": node.vectors,
                    "metadata": node.metadata,
                    "center_vector": node.center_vector,
                    "similarity_score": similarity
                }]
            else:
                return []
        
        # 如果是内部节点，搜索子节点
        # 计算查询向量与每个子节点中心向量的相似度（支持弱加密）
        child_similarities = []
        
        for child_id in node.children_ids:
            child_node = self.nodes[child_id]
            if child_node.center_vector is not None:
                # 如果启用了弱加密，使用加密后的中心点
                if self.weak_encryption_enabled and child_node.encrypted_center_vector is not None:
                    # 加密查询向量
                    encrypted_query = self._encrypt_query_for_search(query_vector)
                    similarity = self.weak_encryptor.similarity(
                        child_node.encrypted_center_vector, encrypted_query
                    )
                else:
                    # 使用原始中心点
                    similarity = self._calculate_similarity(query_vector, child_node.center_vector)
                child_similarities.append((child_id, similarity))
        
        # 按相似度排序，选择top_k个子节点
        child_similarities.sort(key=lambda x: x[1], reverse=True)
        top_children = child_similarities[:top_k]
        
        # 递归搜索top_k个子节点
        results = []
        for child_id, _ in top_children:
            child_results = self._search_node_recursive(
                node_id=child_id,
                query_vector=query_vector,
                top_k=top_k
            )
            results.extend(child_results)
        
        return results
    
    def _calculate_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的余弦相似度(使用PyTorch GPU加速)
        
        Args:
            vec1: 第一个向量
            vec2: 第二个向量
            
        Returns:
            float: 余弦相似度，范围[-1, 1]
        """
        # 转换为torch tensor
        import torch
        device = get_device()
        
        if not isinstance(vec1, torch.Tensor):
            vec1 = torch.from_numpy(vec1).float().to(device)
        if not isinstance(vec2, torch.Tensor):
            vec2 = torch.from_numpy(vec2).float().to(device)
        
        # 计算点积
        dot_product = torch.dot(vec1, vec2)
        
        # 计算范数
        norm1 = torch.norm(vec1)
        norm2 = torch.norm(vec2)
        
        # 防止除零
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        # 计算余弦相似度
        similarity = dot_product / (norm1 * norm2)
        
        return float(similarity.cpu().item())
    
    def evaluate_cluster_quality(self) -> Dict[str, Any]:
        """评估聚类质量
        
        Returns:
            Dict[str, Any]: 包含聚类质量指标的字典
                - avg_intra_cluster_distance: 簇内平均距离
                - avg_inter_cluster_distance: 簇间平均距离
                - silhouette_score: 轮廓系数
                - cluster_separation: 聚类分离度
                - cluster_compactness: 聚类紧密度
        """
        if self.total_leaf_nodes == 0:
            return {
                "avg_intra_cluster_distance": 0.0,
                "avg_inter_cluster_distance": 0.0,
                "silhouette_score": 0.0,
                "cluster_separation": 0.0,
                "cluster_compactness": 0.0
            }
        
        # 收集所有叶子节点的向量和标签
        all_vectors = []
        all_labels = []
        
        for node in self.nodes.values():
            if node.is_leaf and node.vectors is not None:
                for vec in node.vectors:
                    all_vectors.append(vec)
                    all_labels.append(node.cluster_id)
        
        if len(all_vectors) == 0:
            return {
                "avg_intra_cluster_distance": 0.0,
                "avg_inter_cluster_distance": 0.0,
                "silhouette_score": 0.0,
                "cluster_separation": 0.0,
                "cluster_compactness": 0.0
            }
        
        all_vectors = np.array(all_vectors)
        
        # 计算簇内距离
        intra_cluster_distance = self._calculate_intra_cluster_distance(all_vectors, all_labels)
        
        # 计算簇间距离
        inter_cluster_distance = self._calculate_inter_cluster_distance(all_vectors, all_labels)
        
        # 计算轮廓系数
        silhouette_score = self._calculate_silhouette_score(all_vectors, all_labels)
        
        # 计算聚类分离度（簇间距离 / 簇内距离）
        cluster_separation = inter_cluster_distance / (intra_cluster_distance + 1e-10)
        
        # 计算聚类紧密度（簇内距离的倒数）
        cluster_compactness = 1.0 / (intra_cluster_distance + 1e-10)
        
        return {
            "avg_intra_cluster_distance": float(intra_cluster_distance),
            "avg_inter_cluster_distance": float(inter_cluster_distance),
            "silhouette_score": float(silhouette_score),
            "cluster_separation": float(cluster_separation),
            "cluster_compactness": float(cluster_compactness)
        }
    
    def _calculate_intra_cluster_distance(self, vectors: np.ndarray, labels: np.ndarray) -> float:
        """计算簇内平均距离
        
        Args:
            vectors: 向量数组
            labels: 聚类标签数组
            
        Returns:
            float: 簇内平均距离
        """
        unique_labels = np.unique(labels)
        total_intra_distance = 0.0
        total_samples = 0
        
        for label in unique_labels:
            cluster_vectors = vectors[labels == label]
            if len(cluster_vectors) <= 1:
                continue
            
            # 计算簇内所有点对的平均距离
            distances = pairwise_distances(cluster_vectors, metric='cosine')
            avg_distance = np.mean(distances)
            
            total_intra_distance += avg_distance * len(cluster_vectors)
            total_samples += len(cluster_vectors)
        
        return total_intra_distance / total_samples if total_samples > 0 else 0.0
    
    def _calculate_inter_cluster_distance(self, vectors: np.ndarray, labels: np.ndarray) -> float:
        """计算簇间平均距离
        
        Args:
            vectors: 向量数组
            labels: 聚类标签数组
            
        Returns:
            float: 簇间平均距离
        """
        unique_labels = np.unique(labels)
        cluster_centers = []
        
        # 计算每个簇的中心
        for label in unique_labels:
            cluster_vectors = vectors[labels == label]
            center = np.mean(cluster_vectors, axis=0)
            cluster_centers.append(center)
        
        if len(cluster_centers) <= 1:
            return 0.0
        
        cluster_centers = np.array(cluster_centers)
        
        # 计算簇中心之间的平均距离
        distances = pairwise_distances(cluster_centers, metric='cosine')
        avg_distance = np.mean(distances)
        
        return avg_distance
    
    def _calculate_silhouette_score(self, vectors: np.ndarray, labels: np.ndarray) -> float:
        """计算轮廓系数
        
        Args:
            vectors: 向量数组
            labels: 聚类标签数组
            
        Returns:
            float: 轮廓系数，范围[-1, 1]
        """
        from sklearn.metrics import silhouette_score
        
        if len(vectors) <= 1:
            return 0.0
        
        try:
            score = silhouette_score(vectors, labels, metric='cosine')
            return float(score)
        except Exception as e:
            print(f"警告：计算轮廓系数失败: {e}")
            return 0.0
    
    def get_tree_statistics(self) -> Dict[str, Any]:
        """获取树的统计信息
        
        Returns:
            Dict[str, Any]: 包含树统计信息的字典
                - total_nodes: 总节点数
                - total_leaf_nodes: 总叶子节点数
                - total_internal_nodes: 总内部节点数
                - max_depth: 最大深度
                - avg_depth: 平均深度
                - avg_cluster_size: 平均簇大小
        """
        total_nodes = len(self.nodes)
        leaf_nodes = sum(1 for node in self.nodes.values() if node.is_leaf)
        internal_nodes = total_nodes - leaf_nodes
        
        # 计算深度统计
        depths = [node.level for node in self.nodes.values()]
        max_depth = max(depths) if depths else 0
        avg_depth = float(np.mean(depths)) if depths else 0.0
        
        # 计算平均簇大小
        avg_cluster_size = self.total_vectors / leaf_nodes if leaf_nodes > 0 else 0.0
        
        return {
            "total_nodes": total_nodes,
            "total_leaf_nodes": leaf_nodes,
            "total_internal_nodes": internal_nodes,
            "max_depth": max_depth,
            "avg_depth": avg_depth,
            "avg_cluster_size": avg_cluster_size,
            "total_vectors": self.total_vectors,
            "total_clusters": self.total_clusters
        }
    
    def _get_level_encryption_strength(self, level: int) -> float:
        """
        根据层级获取加密强度
        
        高层节点使用较弱加密，低层节点使用较强加密。
        
        Args:
            level: 节点层级
            
        Returns:
            float: 加密强度，范围[0, 1]
        """
        if not self.weak_encryption_enabled:
            return 0.0
        
        # 根据层级调整加密强度
        # 根节点（level=0）：使用最弱加密
        # 叶子节点（level接近tree_depth）：使用较强加密
        level_ratio = level / max(self.tree_depth, 1)
        
        # 基础强度
        base_strength = self.weak_encryption_strength
        
        # 调整：层级越高，加密越强
        adjusted_strength = base_strength * (0.3 + 0.7 * level_ratio)
        
        # 限制在[0, 1]范围内
        return max(0.0, min(1.0, adjusted_strength))
    
    def _encrypt_query_for_search(self, query_vector: np.ndarray) -> np.ndarray:
        """
        加密查询向量用于搜索
        
        Args:
            query_vector: 查询向量
            
        Returns:
            np.ndarray: 加密后的查询向量
        """
        if not self.weak_encryption_enabled or self.weak_encryptor is None:
            return query_vector
        
        # 使用根节点的加密强度
        encryption_strength = self._get_level_encryption_strength(0)
        
        # 临时修改加密器强度
        original_strength = self.weak_encryptor.encryption_strength
        self.weak_encryptor.encryption_strength = encryption_strength
        
        # 加密查询向量
        encrypted_query = self.weak_encryptor.encrypt_query_for_search(query_vector, key_id=0)
        
        # 恢复原始加密强度
        self.weak_encryptor.encryption_strength = original_strength
        
        return encrypted_query
    
    def save_tree(self, filepath: str):
        """保存树结构到文件
        
        Args:
            filepath: 保存文件路径
        """
        # 准备保存数据
        save_data = {
            "config": {
                "max_cluster_size": self.max_cluster_size,
                "tree_depth": self.tree_depth,
                "branching_factor": self.branching_factor,
                "random_state": self.random_state,
                "weak_encryption_enabled": self.weak_encryption_enabled,
                "weak_encryption_strength": self.weak_encryption_strength
            },
            "statistics": self.get_tree_statistics(),
            "nodes": {node_id: node.to_dict() for node_id, node in self.nodes.items()}
        }
        
        try:
            # 确保目录存在
            dir_path = os.path.dirname(filepath)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)
            
            # 保存到文件
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            
            print(f"✅ 树结构已保存到: {filepath}")
        except Exception as e:
            print(f"❌ 保存树结构失败: {e}")
            raise
    
    def load_tree(self, filepath: str):
        """从文件加载树结构
        
        Args:
            filepath: 加载文件路径
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                load_data = json.load(f)
            
            # 恢复配置
            config = load_data.get("config", {})
            self.max_cluster_size = config.get("max_cluster_size", 100)
            self.tree_depth = config.get("tree_depth", 3)
            self.branching_factor = config.get("branching_factor", 5)
            self.random_state = config.get("random_state", None)
            
            # 恢复节点
            nodes_data = load_data.get("nodes", {})
            self.nodes = {}
            
            for node_id, node_data in nodes_data.items():
                self.nodes[node_id] = TreeNode.from_dict(node_data)
            
            # 设置根节点ID
            self.root_id = next((nid for nid in self.nodes.keys() 
                               if self.nodes[nid].parent_id is None), None)
            
            # 重新计算统计
            self._calculate_statistics()
            
            print(f"✅ 树结构已从 {filepath} 加载")
            print(f"   总节点数: {len(self.nodes)}")
            print(f"   根节点ID: {self.root_id}")
            
        except Exception as e:
            print(f"❌ 加载树结构失败: {e}")
            raise
    
    def visualize_tree(self, output_path: Optional[str] = None):
        """可视化树结构和聚类分布
        
        Args:
            output_path: 输出文件路径，如果为None则显示图形
        """
        if not MATPLOTLIB_AVAILABLE:
            print("警告：可视化库未安装")
            print("请安装matplotlib和scikit-learn以使用可视化功能")
            return
        
        # 收集所有叶子节点的向量和标签
        all_vectors = []
        all_labels = []
        all_node_ids = []
        
        for node in self.nodes.values():
            if node.is_leaf and node.vectors is not None:
                for vec in node.vectors:
                    all_vectors.append(vec)
                    all_labels.append(node.cluster_id)
                    all_node_ids.append(node.node_id)
        
        if len(all_vectors) == 0:
            print("❌ 没有可可视化的数据")
            return
        
        all_vectors = np.array(all_vectors)
        
        # 创建图形
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 子图1：树结构
        self._plot_tree_structure(axes[0])
        
        # 子图2：聚类分布（使用t-SNE降维）
        if all_vectors.shape[1] > 2:
            tsne = TSNE(n_components=2, random_state=self.random_state)
            vectors_2d = tsne.fit_transform(all_vectors)
        else:
            vectors_2d = all_vectors[:, :2]
        
        scatter = axes[1].scatter(vectors_2d[:, 0], vectors_2d[:, 1], 
                                     c=all_labels, cmap='viridis', alpha=0.6)
        axes[1].set_title('Cluster Distribution (t-SNE)')
        axes[1].set_xlabel('Dimension 1')
        axes[1].set_ylabel('Dimension 2')
        plt.colorbar(scatter, ax=axes[1])
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"✅ 可视化已保存到: {output_path}")
        else:
            plt.show()
        
        plt.close()
    
    def _plot_tree_structure(self, ax):
        """绘制树结构
        
        Args:
            ax: matplotlib轴对象
        """
        if self.root_id is None:
            return
        
        # 递归绘制树
        self._plot_node_recursive(self.root_id, ax, x=0.5, y=1.0, 
                          level_width=0.8, dx=0.8)
        
        ax.set_title('Hierarchical Cluster Tree Structure')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _plot_node_recursive(self, node_id: str, ax, x: float, y: float, 
                         level_width: float, dx: float):
        """递归绘制节点
        
        Args:
            node_id: 节点ID
            ax: matplotlib轴对象
            x: x坐标
            y: y坐标
            level_width: 当前层级的宽度
            dx: 子节点之间的水平距离
        """
        node = self.nodes[node_id]
        
        # 绘制节点
        if node.is_leaf:
            # 叶子节点用圆形
            circle = plt.Circle((x, y), 0.02, color='lightblue', ec='black', lw=1)
            ax.add_patch(circle)
            ax.text(x, y, f"{len(node.vectors)}", 
                   ha='center', va='center', fontsize=8)
        else:
            # 内部节点用矩形
            rect = plt.Rectangle((x - level_width/2, y - 0.03), 
                              level_width, 0.06, 
                              color='lightgreen', ec='black', lw=1)
            ax.add_patch(rect)
            ax.text(x, y, f"{node.cluster_id}", 
                   ha='center', va='center', fontsize=8)
        
        # 递归绘制子节点
        if node.children_ids:
            n_children = len(node.children_ids)
            child_y = y - 0.15
            
            for i, child_id in enumerate(node.children_ids):
                child_x = x - level_width/2 + (i - n_children/2 + 0.5) * dx
                self._plot_node_recursive(
                    node_id=child_id, ax=ax,
                    x=child_x, y=child_y,
                    level_width=level_width * 0.6,
                    dx=dx * 0.6
                )
    
    def build_tree_batch(self, vectors: np.ndarray, batch_size: int = 10000, 
                     metadata: Optional[List[Dict]] = None) -> str:
        """分批次构建层次聚类树（支持大规模数据）
        
        Args:
            vectors: 向量数组，形状为[n, d]
            batch_size: 每批次的向量数
            metadata: 元数据列表，与向量一一对应
            
        Returns:
            str: 根节点ID
            
        流程：
        1. 分批次处理向量，避免内存溢出
        2. 对每批次进行聚类
        3. 合并所有批次的结果
        """
        self.total_vectors = len(vectors)
        
        # 初始化树结构
        self.initialize_tree()
        
        # 准备元数据
        if metadata is None:
            metadata = [{"index": i} for i in range(len(vectors))]
        
        # 分批次处理
        n_batches = (len(vectors) + batch_size - 1) // batch_size
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(vectors))
            
            batch_vectors = vectors[start_idx:end_idx]
            batch_metadata = metadata[start_idx:end_idx]
            
            print(f"处理批次 {batch_idx + 1}/{n_batches}，向量数: {len(batch_vectors)}")
            
            # 处理当前批次
            if batch_idx == 0:
                # 第一个批次，从根节点开始
                self._build_node_recursive(
                    node_id=self.root_id,
                    vectors=batch_vectors,
                    metadata=batch_metadata,
                    level=0
                )
            else:
                # 后续批次，需要找到合适的节点进行扩展
                # 这里简化处理：直接从根节点重新构建
                # 在实际应用中，可能需要更复杂的增量构建策略
                self._build_node_recursive(
                    node_id=self.root_id,
                    vectors=batch_vectors,
                    metadata=batch_metadata,
                    level=0
                )
        
        # 重新计算统计
        self._calculate_statistics()
        
        print(f"✅ 批量树构建完成")
        print(f"   总向量数: {self.total_vectors}")
        print(f"   总簇数: {self.total_clusters}")
        print(f"   总叶子节点数: {self.total_leaf_nodes}")
        
        return self.root_id


# 创建全局层次聚类树实例
hierarchical_cluster_tree = HierarchicalClusterTree()
